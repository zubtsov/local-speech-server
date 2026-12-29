"""Tests for local_speech_server.speech.server ASGI endpoints and HF auth."""

from __future__ import annotations

import base64
from pathlib import Path

from starlette.testclient import TestClient

from local_speech_server.hf_auth import GatedModelSpec, HfModelAccessManager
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
    hf = HfModelAccessManager(
        models=[GatedModelSpec("neuphonic/neutts-mini-1", "NeuTTS Mini 1", "neutts-mini")],
        token_getter=lambda: "hf_test_token",
        repo_probe=lambda repo, tok: None,
    )
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=_StubSpeaker(tmp_path),
        hf_auth=hf,
    )
    client = TestClient(app)

    assert client.get("/healthz").status_code == 200
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready"
    assert ready["stt"]["model"] == "small"
    assert ready["tts"]["engine"] == "piper"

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

    # HF auth status
    hf_res = client.get("/v1/auth/hf").json()
    assert hf_res["ready"] is True
