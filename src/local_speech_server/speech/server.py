"""Standalone local Speech Server (STT + TTS over loopback HTTP).

Holds one STT model (faster-whisper / optional external TinyASR) and one TTS
engine pool (Piper / Kartoffel TinyVoca Nano) in memory and serves multiple
clients over loopback HTTP.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import anyio

from local_speech_server.core.audio_store import (
    DEFAULT_AUDIO_CACHE_MAX_ENTRIES,
    DEFAULT_AUDIO_CACHE_MAX_ITEM_BYTES,
    AudioLruCache,
    CachedAudio,
)
from local_speech_server.dialogue import parse_new_session_command, plan_reply_language
from local_speech_server.languages import normalize_language
from local_speech_server.paths import default_voices_dir, host_header_allowed, is_loopback_host
from local_speech_server.speech.speaker import Speaker, VoiceMissingError
from local_speech_server.speech.streaming import TtsPcmStream
from local_speech_server.speech.text import (
    MAX_TTS_TEXT_CHARS,
    detect_text_language,
    split_text_for_streaming_tts,
    strip_markdown_for_speech,
)
from local_speech_server.speech.tinyasr import is_tinyasr_model
from local_speech_server.speech.whisper import WHISPER_MODELS, Transcriber
from local_speech_server.tts.engines import (
    engine_info,
    engine_languages,
    engine_supports_streaming,
    missing_engine_modules,
    normalize_engine_id,
    parse_engine_id,
    tts_engine_ids,
)
from local_speech_server.tts.runtime import TtsDependencyMissingError
from local_speech_server.voices import (
    DEFAULT_VOICES,
    discover_voice_files,
    download_voices,
    known_voices,
    voice_is_downloaded,
    voice_stem,
)

VOICE_TEST_SAMPLES: dict[str, str] = {
    "en": "Hello! This is a quick local voice test.",
    "de": "Hallo! Das ist ein kurzer lokaler Sprachtest.",
    "ru": "Привет! Это короткий локальный тест голоса.",
}

_MAX_AUDIO_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB defensive upload cap
_MAX_JSON_BODY_BYTES = 1024 * 1024  # 1 MiB defensive JSON cap for TTS/planning endpoints
_MAX_REQUEST_BODY_BYTES = (_MAX_AUDIO_UPLOAD_BYTES * 4 // 3) + 2 * 1024 * 1024


class _RequestBodyTooLarge(BaseException):
    """Bypass Starlette's ``except Exception`` error middleware so the outer
    ASGI wrapper can return a clean 413 instead of a 500 + re-raise."""

    pass


_BUILTIN_WHISPER_MODELS = frozenset(info.name for info in WHISPER_MODELS)


def _canonical_stt_model(model_name: str, *, initial_model: str | None) -> str | None:
    """Return the canonical allowed model name, or ``None`` when disallowed."""
    cleaned = model_name.strip()
    if not cleaned:
        return ""
    if is_tinyasr_model(cleaned):
        return "tinyasr"
    if initial_model and cleaned.lower() == str(initial_model).strip().lower():
        return str(initial_model).strip()
    lower = cleaned.lower()
    if lower in _BUILTIN_WHISPER_MODELS:
        return lower
    return None


def _parse_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off", ""):
            return False
    return bool(value)


def _safe_upload_filename(raw: Any, default: str) -> str:
    name = Path(str(raw or "").replace("\\", "/")).name
    if not name or name in (".", "..") or "\x00" in name:
        return default
    return name


def build_speech_app(
    *,
    stt_model: str = "tinyasr",
    stt_device: str = "auto",
    stt_compute_type: str | None = None,
    tts_engine: str = "piper",
    voices_dir: Path | None = None,
    auto_download_voices: bool = True,
    transcriber: Any | None = None,
    speaker: Any | None = None,
) -> Any:
    """Create the Starlette ASGI app serving local STT and TTS endpoints."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route

    class _PcmStreamingResponse(StreamingResponse):
        """Cancel the producer even if the body iterator is never entered."""

        def __init__(self, *args: Any, pcm_stream: TtsPcmStream, **kwargs: Any) -> None:
            self._pcm_stream = pcm_stream
            super().__init__(*args, **kwargs)

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                self._pcm_stream.cancel()

    resolved_voices = Path(voices_dir) if voices_dir is not None else default_voices_dir()
    stt = transcriber or Transcriber(
        model_name=stt_model,
        device=stt_device,
        compute_type=stt_compute_type,
    )
    tts = speaker or Speaker(
        resolved_voices,
        engine=normalize_engine_id(tts_engine),
        transcriber=stt,
        auto_download=auto_download_voices,
    )
    stt_lock = threading.Lock()
    tts_lock = threading.Lock()
    audio_cache = AudioLruCache(max_entries=DEFAULT_AUDIO_CACHE_MAX_ENTRIES)
    started = time.monotonic()
    initial_stt_model = getattr(stt, "model_name", stt_model)
    max_json_body = (_MAX_AUDIO_UPLOAD_BYTES * 4 // 3) + 1024 * 1024

    def _content_length_exceeds(request: Request, limit: int) -> bool:
        raw = request.headers.get("content-length")
        if not raw:
            return False
        try:
            return int(raw) > limit
        except ValueError:
            return False

    async def _read_limited_body(request: Request, limit: int) -> bytes | None:
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            total += len(chunk)
            if total > limit:
                return None
            chunks.append(chunk)
        return b"".join(chunks)

    def _audio_too_large() -> JSONResponse:
        return JSONResponse({"error": "Audio recording exceeds 50 MiB limit"}, status_code=413)

    def _is_json_content_type(request: Request) -> bool:
        content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        return content_type == "application/json" or (
            content_type.startswith("application/") and content_type.endswith("+json")
        )

    async def _read_json_object(
        request: Request,
        *,
        max_bytes: int = _MAX_JSON_BODY_BYTES,
        too_large_message: str = "Request body too large",
    ) -> tuple[dict[str, Any] | None, JSONResponse | None]:
        if not _is_json_content_type(request):
            return None, JSONResponse(
                {"error": "Content-Type must be application/json"}, status_code=415
            )
        if _content_length_exceeds(request, max_bytes):
            return None, JSONResponse({"error": too_large_message}, status_code=413)
        raw = await _read_limited_body(request, max_bytes)
        if raw is None:
            return None, JSONResponse({"error": too_large_message}, status_code=413)
        try:
            payload = json.loads(raw)
        except Exception:
            return None, JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        if not isinstance(payload, dict):
            return None, JSONResponse({"error": "Expected JSON object"}, status_code=400)
        return payload, None

    def _wav_metadata(wav_bytes: bytes) -> tuple[int, int, int]:
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
                return wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        except Exception:
            return 22050, 1, 2

    def _resolve_tts_voice_key(lang: str, engine: str, voice: Any) -> str:
        if voice and str(voice).strip() and str(voice).strip().lower() != "auto":
            return str(voice).strip().lower()
        selected_fn = getattr(tts, "selected_filename", None)
        if callable(selected_fn):
            try:
                return str(selected_fn(lang, engine=engine) or "").strip().lower()
            except TypeError:
                return str(selected_fn(lang) or "").strip().lower()
        return ""

    def _synthesize_wav(
        text: str, *, lang: str, engine: str, voice: Any = None
    ) -> tuple[bytes, float]:
        with tempfile.TemporaryDirectory(prefix="lss-tts-") as tmp:
            out_path = Path(tmp) / "out.wav"
            voice_text = str(voice or "").strip()
            explicit_voice = None if not voice_text or voice_text.lower() == "auto" else voice_text
            with tts_lock:
                if explicit_voice is None:
                    dur = float(tts.synthesize(text, lang, out_path, engine=engine))
                else:
                    dur = float(
                        tts.synthesize(text, lang, out_path, voice=explicit_voice, engine=engine)
                    )
            return out_path.read_bytes(), dur

    def _wav_response(
        wav_bytes: bytes,
        *,
        duration: float,
        lang: str,
        engine: str,
        cache_status: str = "miss",
        streaming: bool = False,
    ) -> Response:
        sr, ch, sw = _wav_metadata(wav_bytes)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Audio-Duration": f"{duration:.4f}",
                "X-Audio-Sample-Rate": str(sr),
                "X-Audio-Channels": str(ch),
                "X-Audio-Sample-Width": str(sw),
                "X-Detected-Language": lang,
                "X-Tts-Engine": engine,
                "X-Audio-Cache": cache_status,
                "X-Audio-Streaming": "true" if streaming else "false",
                "Cache-Control": "no-store",
            },
        )

    async def healthz(_request: Request) -> Response:
        return JSONResponse({"status": "ok", "uptime_s": round(time.monotonic() - started, 2)})

    async def readyz(_request: Request) -> Response:
        engine = normalize_engine_id(getattr(tts, "engine", tts_engine))
        return JSONResponse(
            {
                "status": "ready",
                "stt": {
                    "model": getattr(stt, "model_name", stt_model),
                    "loaded": bool(getattr(stt, "is_loaded", False)),
                    "loading": bool(getattr(stt, "is_loading", False)),
                    "device": getattr(stt, "effective_device", None),
                    "load_warning": getattr(stt, "load_warning", None),
                },
                "tts": {
                    "engine": engine,
                    "label": engine_info(engine).label,
                    "languages": list(engine_languages(engine)),
                    "supports_streaming": engine_supports_streaming(engine),
                    "supports_streaming_by_engine": {
                        eid: engine_supports_streaming(eid) for eid in tts_engine_ids()
                    },
                    "missing_modules": list(missing_engine_modules(engine)),
                    "missing_modules_by_engine": {
                        eid: list(missing_engine_modules(eid)) for eid in tts_engine_ids()
                    },
                    "extra_name": engine_info(engine).extra_name,
                    "voices_dir": str(resolved_voices),
                    "downloaded_voices": [
                        voice_stem(path.name)
                        for path in discover_voice_files(resolved_voices)
                        if voice_is_downloaded(resolved_voices, path.name)
                    ],
                    "piper_voices": known_voices(),
                },
            }
        )

    async def transcribe(request: Request) -> Response:
        content_type = (request.headers.get("content-type") or "").lower()
        model = ""
        language: str | None = None
        filename = "recording.wav"
        voice_choice = "auto"
        speak_flag = True

        if "multipart/form-data" in content_type:
            if _content_length_exceeds(request, _MAX_AUDIO_UPLOAD_BYTES + 1024 * 1024):
                return _audio_too_large()
            try:
                form = await request.form()
            except _RequestBodyTooLarge:
                raise
            except Exception:
                return JSONResponse({"error": "Invalid multipart form"}, status_code=400)
            upload = form.get("audio")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"error": "Missing 'audio' file field"}, status_code=400)
            audio_bytes = await upload.read(_MAX_AUDIO_UPLOAD_BYTES + 1)
            if getattr(upload, "filename", None):
                filename = _safe_upload_filename(upload.filename, filename)
            model = str(form.get("model") or "").strip()
            raw_lang = str(form.get("language") or "").strip()
            language = None if raw_lang in ("", "auto") else raw_lang
            if form.get("voice"):
                voice_choice = str(form.get("voice"))
            if form.get("speak") is not None:
                speak_flag = str(form.get("speak")).lower() in ("1", "true", "yes", "on")
        else:
            payload, err = await _read_json_object(
                request,
                max_bytes=max_json_body,
                too_large_message="Audio recording exceeds 50 MiB limit",
            )
            if err is not None:
                return err
            assert payload is not None
            model = str(payload.get("model") or "").strip()
            raw_lang = str(payload.get("language") or "").strip()
            language = None if raw_lang in ("", "auto") else raw_lang
            filename = _safe_upload_filename(payload.get("filename"), "recording.wav")
            voice_choice = str(payload.get("voice") or "auto")
            if "speak" in payload:
                speak_flag = _parse_bool(payload["speak"])
            audio_b64 = payload.get("audio_b64")
            if not isinstance(audio_b64, str) or not audio_b64:
                return JSONResponse({"error": "audio_b64 is required"}, status_code=400)
            try:
                audio_bytes = base64.b64decode(audio_b64)
            except Exception as exc:
                return JSONResponse({"error": f"invalid base64 audio: {exc}"}, status_code=400)

        if not audio_bytes:
            return JSONResponse({"error": "Empty audio recording"}, status_code=400)
        if len(audio_bytes) > _MAX_AUDIO_UPLOAD_BYTES:
            return _audio_too_large()
        if model:
            canonical_model = _canonical_stt_model(model, initial_model=initial_stt_model)
            if canonical_model is None:
                return JSONResponse({"error": f"Unsupported STT model: {model}"}, status_code=400)
            model = canonical_model

        def _run_stt():
            with tempfile.TemporaryDirectory(prefix="lss-stt-") as tmp:
                audio_path = Path(tmp) / filename
                audio_path.write_bytes(audio_bytes)
                with stt_lock:
                    if model and hasattr(stt, "set_model"):
                        stt.set_model(model)
                    return stt.transcribe(str(audio_path), language=language)

        try:
            result = await anyio.to_thread.run_sync(_run_stt)
        except ValueError as exc:
            return JSONResponse({"error": f"Invalid audio recording: {exc}"}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": f"Transcription failed: {exc}"}, status_code=500)

        text = (getattr(result, "text", "") or "").strip()
        detected_lang = getattr(result, "language", None) or None
        probability = getattr(result, "probability", None)
        notes: list[str] = []
        if getattr(stt, "load_warning", None):
            notes.append(str(stt.load_warning))

        cmd_rest = parse_new_session_command(text) if text else None
        new_session = cmd_rest is not None
        effective_text = cmd_rest if new_session else text
        active_engine = normalize_engine_id(getattr(tts, "engine", tts_engine))
        if effective_text:
            prompt_text, tts_lang, plan_notes = plan_reply_language(
                effective_text,
                detected_lang=detected_lang,
                voice_choice=voice_choice,
                speak=speak_flag,
                engine=active_engine,
            )
            notes.extend(plan_notes)
        else:
            prompt_text = ""
            tts_lang = None

        return JSONResponse(
            {
                "text": text,
                "display_text": effective_text,
                "prompt_text": prompt_text,
                "language": detected_lang,
                "probability": probability,
                "new_session": new_session,
                "new_session_remainder": cmd_rest or "",
                "tts_lang": tts_lang,
                "notes": notes,
            }
        )

    async def synthesize(request: Request) -> Response:
        payload, err = await _read_json_object(request)
        if err is not None:
            return err
        assert payload is not None

        raw_text = str(payload.get("text") or "").strip()
        if not raw_text:
            return JSONResponse({"error": "text is required"}, status_code=400)
        if len(raw_text) > MAX_TTS_TEXT_CHARS:
            return JSONResponse(
                {"error": f"text exceeds {MAX_TTS_TEXT_CHARS} character limit"}, status_code=413
            )
        strip_md = _parse_bool(payload.get("strip_markdown", True), default=True)
        clean = strip_markdown_for_speech(raw_text) if strip_md else raw_text
        if not clean:
            return Response(status_code=204)

        engine = normalize_engine_id(payload.get("engine") or getattr(tts, "engine", tts_engine))
        supported = engine_languages(engine)
        voice = payload.get("voice")
        explicit_lang = str(payload.get("language") or "").strip().lower()
        fallback_lang = str(payload.get("fallback_language") or "en").strip().lower()

        if explicit_lang and explicit_lang != "auto":
            try:
                lang = normalize_language(explicit_lang)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        else:
            detected = detect_text_language(clean)
            if detected is not None:
                lang = detected
            else:
                try:
                    lang = normalize_language(fallback_lang)
                except ValueError:
                    lang = "en"

        if supported and lang not in supported:
            return Response(
                status_code=204,
                headers={"X-Skipped-Reason": f"unsupported-language:{lang}"},
            )

        cache_key = (clean, lang, engine, _resolve_tts_voice_key(lang, engine, voice))
        cached = audio_cache.get(cache_key)
        if cached is not None:
            return _wav_response(
                cached.wav_bytes,
                duration=cached.duration,
                lang=cached.language,
                engine=cached.engine,
                cache_status="hit",
            )

        try:
            wav_bytes, duration = await anyio.to_thread.run_sync(
                lambda: _synthesize_wav(clean, lang=lang, engine=engine, voice=voice)
            )
        except (VoiceMissingError, TtsDependencyMissingError, ValueError) as exc:
            return JSONResponse({"error": str(exc), "code": "voice_unavailable"}, status_code=422)
        except Exception as exc:
            return JSONResponse({"error": f"Speech synthesis failed: {exc}"}, status_code=500)

        sr, ch, sw = _wav_metadata(wav_bytes)
        audio_cache.put(
            cache_key,
            CachedAudio(
                wav_bytes=wav_bytes,
                duration=duration,
                language=lang,
                engine=engine,
                sample_rate=sr,
                channels=ch,
                sample_width=sw,
            ),
        )
        return _wav_response(
            wav_bytes, duration=duration, lang=lang, engine=engine, cache_status="miss"
        )

    async def synthesize_stream(request: Request) -> Response:
        payload, err = await _read_json_object(request)
        if err is not None:
            return err
        assert payload is not None

        raw_text = str(payload.get("text") or "").strip()
        if not raw_text:
            return JSONResponse({"error": "text is required"}, status_code=400)
        if len(raw_text) > MAX_TTS_TEXT_CHARS:
            return JSONResponse(
                {"error": f"text exceeds {MAX_TTS_TEXT_CHARS} character limit"}, status_code=413
            )
        strip_md = _parse_bool(payload.get("strip_markdown", True), default=True)
        clean = strip_markdown_for_speech(raw_text) if strip_md else raw_text
        if not clean:
            return Response(status_code=204)

        engine = normalize_engine_id(payload.get("engine") or getattr(tts, "engine", tts_engine))
        supported = engine_languages(engine)
        voice = payload.get("voice")
        explicit_lang = str(payload.get("language") or "").strip().lower()
        fallback_lang = str(payload.get("fallback_language") or "en").strip().lower()

        if explicit_lang and explicit_lang != "auto":
            try:
                lang = normalize_language(explicit_lang)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        else:
            detected = detect_text_language(clean)
            if detected is not None:
                lang = detected
            else:
                try:
                    lang = normalize_language(fallback_lang)
                except ValueError:
                    lang = "en"

        if supported and lang not in supported:
            return Response(
                status_code=204,
                headers={"X-Skipped-Reason": f"unsupported-language:{lang}"},
            )

        cache_key = (clean, lang, engine, _resolve_tts_voice_key(lang, engine, voice))
        cached = audio_cache.get(cache_key)
        if cached is not None:
            return _wav_response(
                cached.wav_bytes,
                duration=cached.duration,
                lang=cached.language,
                engine=cached.engine,
                cache_status="hit",
            )

        can_stream = engine_supports_streaming(engine) and callable(
            getattr(tts, "synthesize_stream", None)
        )
        if not can_stream:
            try:
                wav_bytes, duration = await anyio.to_thread.run_sync(
                    lambda: _synthesize_wav(clean, lang=lang, engine=engine, voice=voice)
                )
            except (VoiceMissingError, TtsDependencyMissingError, ValueError) as exc:
                return JSONResponse(
                    {"error": str(exc), "code": "voice_unavailable"}, status_code=422
                )
            except Exception as exc:
                return JSONResponse({"error": f"Speech synthesis failed: {exc}"}, status_code=500)

            sr, ch, sw = _wav_metadata(wav_bytes)
            audio_cache.put(
                cache_key,
                CachedAudio(
                    wav_bytes=wav_bytes,
                    duration=duration,
                    language=lang,
                    engine=engine,
                    sample_rate=sr,
                    channels=ch,
                    sample_width=sw,
                ),
            )
            return _wav_response(
                wav_bytes,
                duration=duration,
                lang=lang,
                engine=engine,
                cache_status="miss",
                streaming=False,
            )

        segments = split_text_for_streaming_tts(raw_text, strip_markdown=strip_md)
        if not segments:
            return Response(status_code=204)

        pcm_stream = TtsPcmStream(
            speaker=tts,
            tts_lock=tts_lock,
            segments=segments,
            lang=lang,
            engine=engine,
            voice=voice,
        )
        try:
            first_chunk = await anyio.to_thread.run_sync(pcm_stream.start)
        except (VoiceMissingError, TtsDependencyMissingError, ValueError) as exc:
            pcm_stream.cancel()
            return JSONResponse({"error": str(exc), "code": "voice_unavailable"}, status_code=422)
        except Exception as exc:
            pcm_stream.cancel()
            return JSONResponse({"error": f"Speech synthesis failed: {exc}"}, status_code=500)

        if first_chunk is None:
            pcm_stream.cancel()
            return Response(status_code=204)

        first_pcm, sample_rate, channels, sample_width = first_chunk

        async def _body_gen():
            from local_speech_server.tts.wav import build_wav_bytes

            max_cache_bytes = (
                audio_cache.max_item_bytes
                if audio_cache.max_item_bytes > 0
                else DEFAULT_AUDIO_CACHE_MAX_ITEM_BYTES
            )
            cacheable = len(first_pcm) <= max_cache_bytes
            collected = bytearray(first_pcm) if cacheable else None
            completed = False
            try:
                yield first_pcm
                while True:
                    chunk = await anyio.to_thread.run_sync(
                        pcm_stream.next_chunk, abandon_on_cancel=True
                    )
                    if chunk is None:
                        completed = True
                        break
                    pcm_bytes = chunk[0]
                    if pcm_bytes:
                        if cacheable and collected is not None:
                            if len(collected) + len(pcm_bytes) > max_cache_bytes:
                                cacheable = False
                                collected = None
                            else:
                                collected.extend(pcm_bytes)
                        yield pcm_bytes
            finally:
                if not completed:
                    pcm_stream.cancel()
            if completed and cacheable and collected:
                frame_rate_bytes = max(1, sample_rate * channels * sample_width)
                audio_cache.put(
                    cache_key,
                    CachedAudio(
                        wav_bytes=build_wav_bytes(
                            bytes(collected),
                            sample_rate,
                            channels=channels,
                            sample_width=sample_width,
                        ),
                        duration=len(collected) / frame_rate_bytes,
                        language=lang,
                        engine=engine,
                        sample_rate=sample_rate,
                        channels=channels,
                        sample_width=sample_width,
                    ),
                )

        return _PcmStreamingResponse(
            _body_gen(),
            pcm_stream=pcm_stream,
            media_type="audio/pcm",
            headers={
                "X-Audio-Sample-Rate": str(sample_rate),
                "X-Audio-Channels": str(channels),
                "X-Audio-Sample-Width": str(sample_width),
                "X-Detected-Language": lang,
                "X-Tts-Engine": engine,
                "X-Audio-Cache": "miss",
                "X-Audio-Streaming": "true",
                "Cache-Control": "no-store",
            },
        )

    async def tts_plan(request: Request) -> Response:
        payload, err = await _read_json_object(request)
        if err is not None:
            return err
        assert payload is not None
        user_text = str(payload.get("text") or "").strip()
        if not user_text:
            return JSONResponse(
                {"prompt_text": "", "constrained": False, "tts_lang": None, "notes": []}
            )
        voice_choice = str(payload.get("voice") or "auto")
        speak_flag = _parse_bool(payload.get("speak", True), default=True)
        engine = normalize_engine_id(payload.get("engine") or getattr(tts, "engine", tts_engine))
        prompt_text, tts_lang, notes = plan_reply_language(
            user_text,
            detected_lang=None,
            voice_choice=voice_choice,
            speak=speak_flag,
            engine=engine,
        )
        return JSONResponse(
            {
                "prompt_text": prompt_text,
                "constrained": prompt_text != user_text,
                "tts_lang": tts_lang,
                "notes": notes,
            }
        )

    async def tts_test(request: Request) -> Response:
        payload, err = await _read_json_object(request)
        if err is not None:
            return err
        assert payload is not None
        raw_lang = str(payload.get("language") or "en").strip().lower()
        try:
            lang = normalize_language(raw_lang)
        except ValueError:
            lang = "en"
        try:
            engine = normalize_engine_id(
                payload.get("engine") or getattr(tts, "engine", tts_engine)
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        supported = engine_languages(engine)
        if supported and lang not in supported:
            return JSONResponse(
                {"error": f"{engine_info(engine).short_name} does not support {lang.upper()}."},
                status_code=422,
            )
        sample_text = VOICE_TEST_SAMPLES.get(lang, VOICE_TEST_SAMPLES["en"])
        voice = payload.get("voice")

        try:
            wav_bytes, duration = await anyio.to_thread.run_sync(
                lambda: _synthesize_wav(sample_text, lang=lang, engine=engine, voice=voice)
            )
        except (VoiceMissingError, TtsDependencyMissingError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except Exception as exc:
            return JSONResponse({"error": f"Voice test failed: {exc}"}, status_code=500)

        return _wav_response(wav_bytes, duration=duration, lang=lang, engine=engine)

    starlette_app = Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/readyz", readyz, methods=["GET"]),
            Route("/v1/status", readyz, methods=["GET"]),
            Route("/v1/stt/transcribe", transcribe, methods=["POST"]),
            Route("/v1/tts/synthesize", synthesize, methods=["POST"]),
            Route("/v1/tts/stream", synthesize_stream, methods=["POST"]),
            Route("/v1/tts/plan", tts_plan, methods=["POST"]),
            Route("/v1/tts/test", tts_test, methods=["POST"]),
        ]
    )
    allowed_hosts = tuple(
        h.strip() for h in os.environ.get("LOCAL_SPEECH_ALLOWED_HOSTS", "").split(",") if h.strip()
    )

    async def app(scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await starlette_app(scope, receive, send)
            return
        headers = {k.lower(): v.decode("latin-1") for k, v in scope.get("headers") or ()}
        if not host_header_allowed(headers.get(b"host"), allowed_hosts=allowed_hosts):
            resp = JSONResponse({"error": "Invalid Host header"}, status_code=403)
            await resp(scope, receive, send)
            return
        origin = (headers.get(b"origin") or "").strip()
        if origin:
            origin_ok = False
            try:
                parsed_origin = urlsplit(origin)
                origin_ok = (
                    parsed_origin.scheme in ("http", "https")
                    and bool(parsed_origin.hostname)
                    and not parsed_origin.username
                    and not parsed_origin.password
                    and host_header_allowed(parsed_origin.hostname, allowed_hosts=allowed_hosts)
                )
            except ValueError:
                origin_ok = False
            if not origin_ok:
                resp = JSONResponse({"error": "Invalid Origin header"}, status_code=403)
                await resp(scope, receive, send)
                return
        raw_length = headers.get(b"content-length")
        if raw_length:
            try:
                if int(raw_length) > _MAX_REQUEST_BODY_BYTES:
                    resp = JSONResponse({"error": "Request body too large"}, status_code=413)
                    await resp(scope, receive, send)
                    return
            except ValueError:
                pass
        received = 0
        response_started = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > _MAX_REQUEST_BODY_BYTES:
                    raise _RequestBodyTooLarge()
            return message

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await starlette_app(scope, limited_receive, tracking_send)
        except _RequestBodyTooLarge:
            if response_started:
                raise
            resp = JSONResponse({"error": "Request body too large"}, status_code=413)
            await resp(scope, receive, send)

    return app


def _env_flag(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _ensure_default_voices_async(voices_dir: Path) -> None:
    """Download any missing default EN/DE/RU Piper voices in the background on first run."""
    missing = [
        filename
        for _remote, filename in DEFAULT_VOICES.values()
        if not voice_is_downloaded(voices_dir, filename)
    ]
    if not missing:
        return

    def _worker() -> None:
        try:
            download_voices(voices_dir)
        except Exception as exc:
            print(f"[local-speech-server] Background default voice download failed: {exc}")

    threading.Thread(target=_worker, name="default-voices-warmup", daemon=True).start()


def serve_speech_server(
    *,
    host: str = "127.0.0.1",
    port: int = 7900,
    allow_remote: bool = False,
    stt_model: str = "tinyasr",
    stt_device: str = "auto",
    stt_compute_type: str | None = None,
    tts_engine: str = "piper",
    voices_dir: Path | None = None,
    auto_download_voices: bool = True,
) -> None:
    """Run the local Speech Server on loopback (or non-loopback with ``allow_remote=True``)."""
    if not allow_remote and not is_loopback_host(host):
        raise ValueError(
            f"Speech server must bind to a loopback host, got {host!r} "
            "(pass --allow-remote or set LOCAL_SPEECH_ALLOW_REMOTE=1 inside containers)"
        )
    import uvicorn

    resolved_voices = Path(voices_dir) if voices_dir is not None else default_voices_dir()
    app = build_speech_app(
        stt_model=stt_model,
        stt_device=stt_device,
        stt_compute_type=stt_compute_type,
        tts_engine=tts_engine,
        voices_dir=resolved_voices,
        auto_download_voices=auto_download_voices,
    )
    if auto_download_voices:
        _ensure_default_voices_async(resolved_voices)
    print(f"local-speech-server: http://{host}:{port}")
    print(f"  Default STT : {stt_model} (device: {stt_device})")
    print(f"  Default TTS : {tts_engine} (voices: {resolved_voices})")
    print(
        "  Endpoints   : /healthz, /readyz, /v1/status, "
        "/v1/stt/transcribe, /v1/tts/synthesize, /v1/tts/stream, /v1/tts/plan, /v1/tts/test"
    )
    uvicorn.run(app, host=host, port=port, log_level="warning")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-speech-server",
        description="Serve local EN/DE/RU STT and TTS over loopback HTTP.",
    )
    parser.add_argument("--host", default=os.environ.get("LOCAL_SPEECH_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("LOCAL_SPEECH_PORT", "7900")),
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        default=_env_flag("LOCAL_SPEECH_ALLOW_REMOTE", default=False),
        help="Allow binding --host outside loopback (e.g. 0.0.0.0 inside a Docker container)",
    )
    parser.add_argument(
        "--stt-model",
        default=os.environ.get("LOCAL_SPEECH_STT_MODEL", "tinyasr"),
        help="STT model: 'tinyasr' (default) or faster-whisper model name ('small', 'large-v3-turbo', ...)",
    )
    parser.add_argument(
        "--stt-device",
        default=os.environ.get("LOCAL_SPEECH_STT_DEVICE", "auto"),
        choices=("auto", "cuda", "cpu"),
    )
    parser.add_argument(
        "--stt-compute-type",
        default=os.environ.get("LOCAL_SPEECH_STT_COMPUTE_TYPE") or None,
    )
    parser.add_argument(
        "--tts-engine",
        type=parse_engine_id,
        choices=tts_engine_ids(),
        default=parse_engine_id(os.environ.get("LOCAL_SPEECH_TTS_ENGINE", "piper")),
    )
    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=None,
        help="Directory for Piper .onnx voices",
    )
    parser.add_argument(
        "--no-auto-download-voices",
        action="store_true",
        default=not _env_flag("LOCAL_SPEECH_AUTO_DOWNLOAD_VOICES", default=True),
        help="Disable lazy auto-downloading of Piper voices on first run",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    serve_speech_server(
        host=args.host,
        port=args.port,
        allow_remote=args.allow_remote,
        stt_model=args.stt_model,
        stt_device=args.stt_device,
        stt_compute_type=args.stt_compute_type,
        tts_engine=args.tts_engine,
        voices_dir=args.voices_dir,
        auto_download_voices=not args.no_auto_download_voices,
    )


if __name__ == "__main__":
    main()
