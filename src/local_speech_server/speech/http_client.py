"""HTTP client adapters for the optional shared local Speech Server.

Allows multiple bot instances on the same host to share one ``wk speech-server``
process (1x Whisper/TinyASR + TTS memory/GPU footprint instead of Nx).
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

from local_speech_server.core.atomic_io import atomic_write_bytes
from local_speech_server.languages import normalize_language
from local_speech_server.speech.whisper import Transcription
from local_speech_server.tts.builtin_voices import BUILTIN_VOICE_BANKS
from local_speech_server.tts.engines import normalize_engine_id
from local_speech_server.voices import normalize_voice_name, voice_filename, voice_language


class SpeechServerError(RuntimeError):
    """HTTP/transport error from the remote speech server with parsed details."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def _http_error(url: str, exc: urllib.error.HTTPError) -> SpeechServerError:
    raw_detail = exc.read().decode("utf-8", errors="replace").strip()
    detail = raw_detail
    code = None
    try:
        parsed = json.loads(raw_detail)
        if isinstance(parsed, dict):
            error_value = parsed.get("error") or parsed.get("detail")
            if isinstance(error_value, str) and error_value.strip():
                detail = error_value.strip()
            code_value = parsed.get("code")
            if isinstance(code_value, str) and code_value:
                code = code_value
    except ValueError:
        pass
    return SpeechServerError(
        f"Speech server HTTP {exc.code} at {url}: {detail or exc.reason}",
        status_code=exc.code,
        code=code,
    )


def _post_json(
    url: str, payload: dict[str, Any], *, timeout: float = 120.0
) -> tuple[bytes, dict[str, str]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.read(), headers
    except urllib.error.HTTPError as exc:
        raise _http_error(url, exc) from exc
    except urllib.error.URLError as exc:
        raise SpeechServerError(f"Could not reach speech server at {url}: {exc.reason}") from exc


class HttpTranscriber:
    """Drop-in ``Transcriber`` proxy forwarding audio to ``wk speech-server``."""

    def __init__(self, endpoint: str, *, model_name: str = "tinyasr") -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model_name = model_name
        self.is_loaded = True
        self.is_loading = False
        self.load_warning: str | None = None
        self.effective_device: str | None = "remote-local"

    def set_model(self, model_name: str) -> bool:
        cleaned = (model_name or "").strip()
        if not cleaned or cleaned == self.model_name:
            return False
        self.model_name = cleaned
        return True

    def ensure_loaded(self) -> None:
        return None

    def preload(self) -> None:
        return None

    def transcribe(self, audio_path: str | Path, *, language: str | None = None) -> Transcription:
        audio_bytes = Path(audio_path).read_bytes()
        raw, _headers = _post_json(
            f"{self.endpoint}/v1/stt/transcribe",
            {
                "model": self.model_name,
                "language": language,
                "filename": Path(audio_path).name,
                "audio_b64": base64.b64encode(audio_bytes).decode("ascii"),
            },
        )
        data = json.loads(raw.decode("utf-8"))
        return Transcription(
            text=str(data.get("text", "")),
            language=str(data.get("language", language or "en")),
            probability=float(data.get("probability", 1.0)),
        )


class HttpSpeaker:
    """Drop-in ``Speaker`` proxy forwarding synthesis to ``wk speech-server``."""

    _MISSING_CACHE_TTL_S = 5.0

    def __init__(
        self,
        endpoint: str,
        voices_dir: Path,
        *,
        engine: str = "piper",
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.voices_dir = Path(voices_dir)
        self.engine = normalize_engine_id(engine)
        self._voices: dict[str, str] = {}
        self._builtin_voices: dict[str, dict[str, str]] = {
            engine_id: {} for engine_id in BUILTIN_VOICE_BANKS
        }
        self._readyz_cache: tuple[float, dict[str, Any]] | None = None

    def _fetch_readyz_tts(self) -> dict[str, Any]:
        now = time.monotonic()
        if (
            self._readyz_cache is not None
            and (now - self._readyz_cache[0]) < self._MISSING_CACHE_TTL_S
        ):
            return self._readyz_cache[1]
        tts: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(f"{self.endpoint}/readyz", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and isinstance(data.get("tts"), dict):
                tts = data["tts"]
        except Exception:
            tts = {}
        self._readyz_cache = (now, tts)
        return tts

    def missing_engine_modules(self, engine: str | None = None) -> list[str]:
        """Query the remote speech server for missing optional modules."""
        wanted = normalize_engine_id(engine or self.engine)
        tts = self._fetch_readyz_tts()
        by_engine = tts.get("missing_modules_by_engine")
        if isinstance(by_engine, dict):
            parsed = {
                normalize_engine_id(str(k)): [str(m) for m in v]
                for k, v in by_engine.items()
                if isinstance(v, list)
            }
            return list(parsed.get(wanted, ()))
        if isinstance(tts.get("engine"), str) and isinstance(tts.get("missing_modules"), list):
            if normalize_engine_id(tts["engine"]) == wanted:
                return [str(m) for m in tts["missing_modules"]]
        return []

    def downloaded_voices(self) -> set[str] | None:
        """Return downloaded Piper voice stems reported by the remote server, if available."""
        tts = self._fetch_readyz_tts()
        raw = tts.get("downloaded_voices")
        if isinstance(raw, list):
            return {str(v).lower() for v in raw if isinstance(v, str) and v}
        return None

    def supports_streaming(self, engine: str | None = None) -> bool:
        """Return True if the remote speech server reports streaming support for ``engine``."""
        wanted = normalize_engine_id(engine or self.engine)
        tts = self._fetch_readyz_tts()
        by_engine = tts.get("supports_streaming_by_engine")
        if isinstance(by_engine, dict):
            parsed = {normalize_engine_id(str(k)): bool(v) for k, v in by_engine.items()}
            if wanted in parsed:
                return parsed[wanted]
        if isinstance(tts.get("engine"), str) and isinstance(tts.get("supports_streaming"), bool):
            if normalize_engine_id(tts["engine"]) == wanted:
                return bool(tts["supports_streaming"])
        return False

    def set_transcriber(self, _transcriber: Any) -> None:
        return None

    def set_engine(self, engine: str | None) -> bool:
        wanted = normalize_engine_id(engine)
        if wanted == self.engine:
            return False
        self.engine = wanted
        return True

    def selected_filename(self, language: str, engine: str | None = None) -> str:
        lang = normalize_language(language)
        active_engine = normalize_engine_id(engine if engine is not None else self.engine)
        bank = BUILTIN_VOICE_BANKS.get(active_engine)
        if bank is not None:
            if lang not in bank.languages:
                return ""
            return self._builtin_voices[bank.engine_id].get(lang) or bank.defaults[lang]
        return self._voices.get(lang) or voice_filename(lang)

    def set_voice(self, language: str, voice: str | Path) -> str:
        lang = normalize_language(language)
        bank = BUILTIN_VOICE_BANKS.get(self.engine)
        if bank is not None:
            if lang not in bank.languages:
                raise ValueError(f"{bank.product_name} has no {lang.upper()} voice")
            filename = bank.normalize(voice)
            voice_lang = bank.language_of(filename)
            if voice_lang is None:
                raise ValueError(f"unknown {bank.product_name} voice {filename!r}")
            if voice_lang != lang:
                raise ValueError(
                    f"voice {filename!r} is a {voice_lang.upper()} voice and cannot "
                    f"be selected for {lang.upper()} sentences"
                )
            self._builtin_voices[bank.engine_id][lang] = filename
            return filename
        filename = normalize_voice_name(voice)
        voice_lang = voice_language(filename)
        if voice_lang is not None and voice_lang != lang:
            raise ValueError(
                f"voice {filename!r} is a {voice_lang.upper()} voice and cannot "
                f"be selected for {lang.upper()} sentences"
            )
        self._voices[lang] = filename
        return filename

    def ensure_loaded(self, language: str, *, engine: str | None = None) -> None:
        return None

    def preload(self, engine: str | None = None) -> None:
        return None

    def _resolve_selected_voice(
        self,
        lang: str,
        active_engine: str,
        voice: str | Path | None = None,
    ) -> str | None:
        if voice is not None:
            selected_voice = normalize_voice_name(voice)
            voice_lang = voice_language(selected_voice)
            if voice_lang is not None and voice_lang != lang:
                raise ValueError(
                    f"voice {selected_voice!r} is a {voice_lang.upper()} voice and cannot "
                    f"be selected for {lang.upper()} sentences"
                )
            return selected_voice
        bank = BUILTIN_VOICE_BANKS.get(active_engine)
        if bank is not None:
            return self._builtin_voices[bank.engine_id].get(lang) or None
        return self._voices.get(lang) or None

    def synthesize(
        self,
        text: str,
        language: str,
        out_path: Path,
        *,
        engine: str | None = None,
        strip_markdown: bool = True,
    ) -> float:
        lang = normalize_language(language)
        active_engine = normalize_engine_id(engine or self.engine)
        selected_voice = self._resolve_selected_voice(lang, active_engine)
        raw, headers = _post_json(
            f"{self.endpoint}/v1/tts/synthesize",
            {
                "text": text,
                "language": lang,
                "engine": active_engine,
                "voice": selected_voice,
                "strip_markdown": strip_markdown,
            },
        )
        atomic_write_bytes(out_path, raw)
        try:
            return float(headers.get("x-audio-duration", "0.0"))
        except ValueError:
            return 0.0

    def synthesize_stream(
        self,
        text: str,
        language: str,
        voice: str | Path | None = None,
        *,
        engine: str | None = None,
        strip_markdown: bool = True,
    ):
        """Stream raw PCM chunks from the shared server's ``/v1/tts/stream``."""
        lang = normalize_language(language)
        active_engine = normalize_engine_id(engine or self.engine)
        selected_voice = self._resolve_selected_voice(lang, active_engine, voice=voice)
        url = f"{self.endpoint}/v1/tts/stream"
        payload = {
            "text": text,
            "language": lang,
            "engine": active_engine,
            "voice": selected_voice,
            "strip_markdown": strip_markdown,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=120.0)
        except urllib.error.HTTPError as exc:
            raise _http_error(url, exc) from exc
        except urllib.error.URLError as exc:
            raise SpeechServerError(
                f"Could not reach speech server at {url}: {exc.reason}"
            ) from exc
        with resp:
            status = int(getattr(resp, "status", 200) or 200)
            if status == 204:
                return
            headers = {k.lower(): v for k, v in resp.headers.items()}
            content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_type == "audio/wav":
                raw = resp.read()
                if not raw:
                    return
                try:
                    with wave.open(io.BytesIO(raw), "rb") as wav:
                        sample_rate = wav.getframerate()
                        channels = wav.getnchannels()
                        sample_width = wav.getsampwidth()
                        frame_bytes = max(1, channels * sample_width)
                        frames_per_chunk = max(1, 16384 // frame_bytes)
                        while True:
                            frames = wav.readframes(frames_per_chunk)
                            if not frames:
                                break
                            yield (frames, sample_rate, channels, sample_width)
                except (wave.Error, EOFError) as exc:
                    raise SpeechServerError(
                        f"Speech server returned an invalid WAV clip at {url}: {exc}"
                    ) from exc
                return
            if content_type != "audio/pcm":
                raise SpeechServerError(
                    f"Speech server did not return a PCM stream at {url} "
                    f"(content-type={content_type or 'missing'})"
                )
            try:
                sample_rate = int(headers["x-audio-sample-rate"])
                channels = int(headers["x-audio-channels"])
                sample_width = int(headers["x-audio-sample-width"])
            except (KeyError, ValueError) as exc:
                raise SpeechServerError(
                    f"Speech server PCM stream at {url} is missing audio metadata"
                ) from exc
            if sample_rate <= 0 or channels <= 0 or sample_width not in (1, 2, 4):
                raise SpeechServerError(f"Speech server PCM stream at {url} has invalid metadata")
            while True:
                chunk = resp.read(16384)
                if not chunk:
                    break
                yield (chunk, sample_rate, channels, sample_width)
