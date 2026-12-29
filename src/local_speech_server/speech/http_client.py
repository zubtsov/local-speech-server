"""HTTP client adapters for the optional shared local Speech Server.

Allows multiple bot instances on the same host to share one ``wk speech-server``
process (1x Whisper/TinyASR + TTS memory/GPU footprint instead of Nx).
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from local_speech_server.core.atomic_io import atomic_write_bytes
from local_speech_server.languages import normalize_language
from local_speech_server.speech.whisper import Transcription
from local_speech_server.tts.engines import normalize_engine_id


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
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Speech server HTTP {exc.code} at {url}: {detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach speech server at {url}: {exc.reason}") from exc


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
        engine: str = "neutts-mini",
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.voices_dir = Path(voices_dir)
        self.engine = normalize_engine_id(engine)
        self._voices: dict[str, str] = {}
        self._missing_cache: tuple[float, dict[str, list[str]]] | None = None

    def missing_engine_modules(self, engine: str | None = None) -> list[str]:
        """Query the remote speech server for missing optional modules."""
        wanted = normalize_engine_id(engine or self.engine)
        now = time.monotonic()
        if (
            self._missing_cache is not None
            and (now - self._missing_cache[0]) < self._MISSING_CACHE_TTL_S
        ):
            return list(self._missing_cache[1].get(wanted, ()))

        parsed: dict[str, list[str]] = {}
        try:
            with urllib.request.urlopen(f"{self.endpoint}/readyz", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            self._missing_cache = (now, parsed)
            return []

        tts = data.get("tts") if isinstance(data, dict) else None
        if isinstance(tts, dict):
            by_engine = tts.get("missing_modules_by_engine")
            if isinstance(by_engine, dict):
                parsed = {
                    normalize_engine_id(str(k)): [str(m) for m in v]
                    for k, v in by_engine.items()
                    if isinstance(v, list)
                }
            elif isinstance(tts.get("engine"), str) and isinstance(
                tts.get("missing_modules"), list
            ):
                parsed = {
                    normalize_engine_id(tts["engine"]): [str(m) for m in tts["missing_modules"]]
                }
        self._missing_cache = (now, parsed)
        return list(parsed.get(wanted, ()))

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
        return self._voices.get(lang, "")

    def set_voice(self, language: str, voice: str | Path) -> str:
        lang = normalize_language(language)
        val = str(voice).strip()
        self._voices[lang] = val
        return val

    def ensure_loaded(self, language: str, *, engine: str | None = None) -> None:
        return None

    def synthesize(
        self,
        text: str,
        language: str,
        out_path: Path,
        *,
        engine: str | None = None,
    ) -> float:
        lang = normalize_language(language)
        active_engine = normalize_engine_id(engine or self.engine)
        raw, headers = _post_json(
            f"{self.endpoint}/v1/tts/synthesize",
            {
                "text": text,
                "language": lang,
                "engine": active_engine,
                "voice": self._voices.get(lang) or None,
            },
        )
        atomic_write_bytes(out_path, raw)
        try:
            return float(headers.get("x-audio-duration", "0.0"))
        except ValueError:
            return 0.0
