"""Tests for local_speech_server.speech.server ASGI endpoints."""

from __future__ import annotations

import base64
from pathlib import Path

from starlette.testclient import TestClient

from local_speech_server.speech.server import build_speech_app
from local_speech_server.speech.whisper import Transcription


class _StubTranscriber:
    model_name = "small"
    is_loaded = True
    is_loading = False
    effective_device = "cpu"
    load_warning = None

    def set_model(self, name: str) -> bool:
        self.model_name = name
        return True

    def transcribe(self, path: str, language: str | None = None) -> Transcription:
        assert Path(path).is_file()
        return Transcription(text="Hello world", language=language or "en", probability=0.98)


class _StubSpeaker:
    def __init__(self, voices_dir: Path, engine: str = "piper") -> None:
        self.voices_dir = voices_dir
        self.engine = engine

    def set_engine(self, engine: str) -> None:
        self.engine = engine

    def set_voice(self, lang: str, voice: str) -> None:
        pass

    def synthesize(self, text: str, lang: str, out_path: Path, engine: str | None = None) -> float:
        out_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        return 0.42


def test_speech_server_endpoints(tmp_path):
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=_StubSpeaker(tmp_path),
    )
    client = TestClient(app)

    assert client.get("/healthz").status_code == 200
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready"
    assert ready["stt"]["model"] == "small"
    assert ready["tts"]["engine"] == "piper"
    assert set(ready["tts"]["missing_modules_by_engine"]) == {
        "piper",
        "kartoffel-nano",
    }
    assert ready["tts"]["missing_modules_by_engine"]["piper"] == []
    assert "en_GB-jarvis-high" in ready["tts"]["piper_voices"]
    assert ready["tts"]["downloaded_voices"] == []

    # JSON STT
    res = client.post(
        "/v1/stt/transcribe",
        json={"audio_b64": base64.b64encode(b"fake-audio").decode("ascii")},
    )
    assert res.status_code == 200
    assert res.json()["text"] == "Hello world"

    # Multipart STT
    res_mp = client.post(
        "/v1/stt/transcribe",
        files={"audio": ("clip.webm", b"fake-webm", "audio/webm")},
    )
    assert res_mp.status_code == 200
    assert res_mp.json()["prompt_text"] == "Hello world"

    # TTS synthesize
    tts = client.post("/v1/tts/synthesize", json={"text": "Hello **there**!", "language": "en"})
    assert tts.status_code == 200
    assert tts.headers["content-type"] == "audio/wav"
    assert tts.headers["x-detected-language"] == "en"

    # TTS test & plan
    assert client.post("/v1/tts/test", json={"language": "de"}).status_code == 200
    plan = client.post("/v1/tts/plan", json={"text": "Hallo Welt"}).json()
    assert plan["tts_lang"] == "de"


def test_http_speaker_missing_engine_modules(monkeypatch, tmp_path):
    import io
    import json
    import urllib.request

    from local_speech_server.speech.http_client import HttpSpeaker

    payloads = [
        {
            "tts": {
                "engine": "piper",
                "missing_modules": [],
                "missing_modules_by_engine": {
                    "piper": [],
                    "kartoffel-nano": ["onnxruntime"],
                },
            }
        }
    ]
    calls = 0

    def fake_urlopen(url, timeout=0):
        nonlocal calls
        calls += 1
        assert url.endswith("/readyz")
        return io.BytesIO(json.dumps(payloads[0]).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    speaker = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="kartoffel-nano")
    assert speaker.missing_engine_modules("piper") == []
    assert speaker.missing_engine_modules("kartoffel-nano") == ["onnxruntime"]
    assert calls == 1  # cached

    # Legacy server without missing_modules_by_engine avoids false positives for other engines
    payloads[0] = {"tts": {"engine": "piper", "missing_modules": []}}
    legacy = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="kartoffel-nano")
    assert legacy.missing_engine_modules("kartoffel-nano") == []
    assert legacy.missing_engine_modules("piper") == []

    def boom(url, timeout=0):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    offline = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="kartoffel-nano")
    assert offline.missing_engine_modules("kartoffel-nano") == []
    assert offline.downloaded_voices() is None


def test_http_speaker_downloaded_voices_drive_options(monkeypatch, tmp_path):
    import io
    import json
    import urllib.request

    from local_speech_server.options import voice_dropdown_spec
    from local_speech_server.speech.http_client import HttpSpeaker

    payload = {
        "tts": {
            "engine": "piper",
            "downloaded_voices": ["en_GB-jarvis-high"],
        }
    }
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, timeout=0: io.BytesIO(json.dumps(payload).encode("utf-8")),
    )
    speaker = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="piper")
    assert speaker.selected_filename("en") == "en_GB-jarvis-high.onnx"
    assert speaker.downloaded_voices() == {"en_gb-jarvis-high"}
    spec = voice_dropdown_spec(speaker, "en")
    assert spec["value"] == "en_GB-jarvis-high"
    labels = dict((val, lbl) for lbl, val in spec["choices"])
    assert labels["en_GB-jarvis-high"] == "en_GB-jarvis-high (downloaded)"
    assert labels["en_US-lessac-medium"] == "en_US-lessac-medium (downloads on first use)"


def test_serve_speech_server_requires_allow_remote_for_non_loopback():
    import pytest

    from local_speech_server.speech.server import build_parser, serve_speech_server

    with pytest.raises(ValueError, match="allow-remote"):
        serve_speech_server(host="0.0.0.0", allow_remote=False)

    args = build_parser().parse_args(["--host", "0.0.0.0", "--allow-remote"])
    assert args.host == "0.0.0.0"
    assert args.allow_remote is True
    assert args.no_auto_download_voices is False

    args_no_dl = build_parser().parse_args(["--no-auto-download-voices"])
    assert args_no_dl.no_auto_download_voices is True
