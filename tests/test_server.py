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


class _StreamingStubSpeaker:
    def __init__(self, voices_dir: Path, engine: str = "piper") -> None:
        self.voices_dir = voices_dir
        self.engine = engine
        self.voice = "en_GB-jarvis-high.onnx"
        self.calls: list[str] = []

    def set_engine(self, engine: str) -> None:
        self.engine = engine

    def set_voice(self, lang: str, voice: str) -> None:
        self.voice = voice

    def selected_filename(self, lang: str, engine: str | None = None) -> str:
        return self.voice

    def synthesize(self, text: str, lang: str, out_path: Path, engine: str | None = None) -> float:
        import wave

        self.calls.append(f"wav:{text}")
        with wave.open(str(out_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(22050)
            wav.writeframes(b"\x01\x00" * 100)
        return 100 / 22050

    def synthesize_stream(
        self, text: str, lang: str, voice: str | None = None, engine: str | None = None
    ):
        self.calls.append(f"stream:{text}")
        yield b"\x02\x00" * 64, 22050, 1, 2
        yield b"\x03\x00" * 64, 22050, 1, 2


def test_tts_stream_and_lru_cache_of_10(tmp_path):
    speaker = _StreamingStubSpeaker(tmp_path)
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=speaker,
    )
    client = TestClient(app)

    ready = client.get("/readyz").json()
    assert ready["tts"]["supports_streaming"] is True
    assert ready["tts"]["supports_streaming_by_engine"]["piper"] is True

    # First request streams raw PCM16 chunks across multiple Markdown/sentence segments.
    res = client.post(
        "/v1/tts/stream",
        json={"text": "# Heading\n\nFirst sentence. Second sentence.", "language": "en"},
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "audio/pcm"
    assert res.headers["x-audio-streaming"] == "true"
    assert res.headers["x-audio-cache"] == "miss"
    assert res.headers["x-audio-sample-rate"] == "22050"
    assert res.headers["x-audio-channels"] == "1"
    assert res.headers["x-audio-sample-width"] == "2"
    # 3 segments x 2 chunks x 64 frames x 2 bytes
    assert len(res.content) == 3 * 2 * 64 * 2
    assert speaker.calls == [
        "stream:Heading",
        "stream:First sentence.",
        "stream:Second sentence.",
    ]

    # Repeat request is an instant WAV cache hit with zero additional synthesis.
    speaker.calls.clear()
    hit = client.post(
        "/v1/tts/stream",
        json={"text": "# Heading\n\nFirst sentence. Second sentence.", "language": "en"},
    )
    assert hit.status_code == 200
    assert hit.headers["content-type"] == "audio/wav"
    assert hit.headers["x-audio-cache"] == "hit"
    assert hit.content.startswith(b"RIFF")
    assert speaker.calls == []

    # Different voice uses a distinct cache key and misses.
    other_voice = client.post(
        "/v1/tts/stream",
        json={
            "text": "# Heading\n\nFirst sentence. Second sentence.",
            "language": "en",
            "voice": "en_US-lessac-medium",
        },
    )
    assert other_voice.status_code == 200
    assert other_voice.headers["x-audio-cache"] == "miss"
    assert len(speaker.calls) == 3

    # Verify LRU eviction keeps exactly the last 10 rendered audios.
    speaker.calls.clear()
    for idx in range(1, 11):
        r = client.post("/v1/tts/stream", json={"text": f"Message number {idx}.", "language": "en"})
        assert r.status_code == 200
        assert r.headers["x-audio-cache"] == "miss"

    # Access message 1 so it becomes MRU; message 2 becomes LRU.
    speaker.calls.clear()
    r1 = client.post("/v1/tts/stream", json={"text": "Message number 1.", "language": "en"})
    assert r1.headers["x-audio-cache"] == "hit"
    assert speaker.calls == []

    # Adding message 11 must evict message 2 while keeping message 1 cached.
    r11 = client.post("/v1/tts/stream", json={"text": "Message number 11.", "language": "en"})
    assert r11.headers["x-audio-cache"] == "miss"

    speaker.calls.clear()
    assert (
        client.post("/v1/tts/stream", json={"text": "Message number 1.", "language": "en"}).headers[
            "x-audio-cache"
        ]
        == "hit"
    )
    assert speaker.calls == []

    r2 = client.post("/v1/tts/stream", json={"text": "Message number 2.", "language": "en"})
    assert r2.headers["x-audio-cache"] == "miss"
    assert len(speaker.calls) == 1


def test_tts_stream_fallback_for_non_streaming_speaker(tmp_path):
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=_StubSpeaker(tmp_path),
    )
    client = TestClient(app)

    res = client.post("/v1/tts/stream", json={"text": "Hello fallback.", "language": "en"})
    assert res.status_code == 200
    assert res.headers["content-type"] == "audio/wav"
    assert res.headers["x-audio-streaming"] == "false"
    assert res.headers["x-audio-cache"] == "miss"

    hit = client.post("/v1/tts/stream", json={"text": "Hello fallback.", "language": "en"})
    assert hit.headers["x-audio-cache"] == "hit"


def test_http_speaker_supports_streaming(monkeypatch, tmp_path):
    import io
    import json
    import urllib.request

    from local_speech_server.speech.http_client import HttpSpeaker

    payload = {
        "tts": {
            "engine": "piper",
            "supports_streaming": True,
            "supports_streaming_by_engine": {
                "piper": True,
                "kartoffel-nano": False,
            },
        }
    }
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, timeout=0: io.BytesIO(json.dumps(payload).encode("utf-8")),
    )
    speaker = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="piper")
    assert speaker.supports_streaming("piper") is True
    assert speaker.supports_streaming("kartoffel-nano") is False


def test_speaker_synthesize_stream_piper_and_kartoffel(tmp_path):
    from local_speech_server.speech.speaker import Speaker

    class _Chunk:
        def __init__(self, payload: bytes):
            self.audio_int16_bytes = payload
            self.sample_rate = 22050
            self.sample_channels = 1
            self.sample_width = 2

    class _MultiChunkVoice:
        def synthesize(self, text: str):
            yield _Chunk(b"\x01\x00" * 16)
            yield _Chunk(b"\x02\x00" * 24)

    piper = Speaker(tmp_path, engine="piper", voice_loader=lambda _p: _MultiChunkVoice())
    chunks = list(piper.synthesize_stream("Hello world.", "en"))
    assert len(chunks) == 2
    assert chunks[0] == (b"\x01\x00" * 16, 22050, 1, 2)
    assert chunks[1] == (b"\x02\x00" * 24, 22050, 1, 2)

    class _StreamingKartoffel:
        sample_rate = 24000

        def synthesize_stream(
            self, text: str, language: str | None = None, speaker: str | None = None
        ):
            assert language == "de"
            assert speaker == "m10"
            yield [0.1, -0.1, 0.2], 24000
            yield [0.0, 0.3], 24000

    kartoffel = Speaker(
        tmp_path,
        engine="kartoffel-nano",
        kartoffel_loader=lambda: _StreamingKartoffel(),
    )
    k_chunks = list(kartoffel.synthesize_stream("Hallo Welt.", "de"))
    assert len(k_chunks) == 2
    assert k_chunks[0][1:] == (24000, 1, 2)
    assert len(k_chunks[0][0]) == 6
    assert len(k_chunks[1][0]) == 4


def test_split_text_for_streaming_tts_handles_lines_and_long_clauses():
    from local_speech_server.speech.text import split_text_for_streaming_tts

    # Plain newline-separated items (e.g. extracted from HTML headings/lists).
    items = split_text_for_streaming_tts("Summary\nFirst bullet item\nSecond bullet item")
    assert items == ["Summary", "First bullet item", "Second bullet item"]

    # Fenced code block stays collapsed into a single spoken marker.
    fenced = split_text_for_streaming_tts("Intro.\n```python\nx = 1\ny = 2\n```\nOutro.")
    assert fenced == ["Intro.", "(code omitted)", "Outro."]

    # Overly long single sentence without periods is softly split at clause boundaries.
    long_sentence = (
        "This is a fairly long clause explaining the architecture, "
        "followed by another clause about low latency streaming, "
        "and then a third clause about avoiding delays during playback, "
        "plus a fourth clause about caching the last ten rendered audio clips, "
        "and finally a closing clause without any ending period"
    )
    parts = split_text_for_streaming_tts(long_sentence)
    assert len(parts) >= 2
    assert all(len(p) <= 220 for p in parts)
