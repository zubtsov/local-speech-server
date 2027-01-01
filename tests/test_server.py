"""Tests for local_speech_server.speech.server ASGI endpoints."""

from __future__ import annotations

import base64
from pathlib import Path

from starlette.testclient import TestClient

from local_speech_server.speech.server import build_speech_app
from local_speech_server.speech.whisper import Transcriber, Transcription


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

    def synthesize(
        self,
        text: str,
        lang: str,
        out_path: Path,
        voice: str | None = None,
        *,
        engine: str | None = None,
    ) -> float:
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
    assert client.get("/healthz", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/healthz", headers={"Host": "local-speech-server:7900"}).status_code == 200
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready"
    assert ready["build"]["name"] == "local-speech-server"
    assert ready["build"]["pipeline_url"].endswith("/actions/workflows/publish.yml")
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

    weird_name = client.post(
        "/v1/stt/transcribe",
        json={
            "audio_b64": base64.b64encode(b"fake-audio").decode("ascii"),
            "filename": "..",
        },
    )
    assert weird_name.status_code == 200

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


def test_server_rejects_oversized_tts_text_and_cross_origin_requests(tmp_path):
    from local_speech_server.speech.text import MAX_TTS_TEXT_CHARS

    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=_StubSpeaker(tmp_path),
    )
    client = TestClient(app)
    too_long = "Hello. " * (MAX_TTS_TEXT_CHARS // 7 + 2)
    assert client.post("/v1/tts/synthesize", json={"text": too_long}).status_code == 413
    assert client.post("/v1/tts/stream", json={"text": too_long}).status_code == 413
    assert client.get("/healthz", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/healthz", headers={"Origin": "null"}).status_code == 403
    assert client.get("/healthz", headers={"Origin": "http://localhost:7860"}).status_code == 200


def test_server_rejects_oversized_chunked_multipart_with_413(tmp_path, monkeypatch):
    import local_speech_server.speech.server as server_mod

    monkeypatch.setattr(server_mod, "_MAX_REQUEST_BODY_BYTES", 32)
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=_StubSpeaker(tmp_path),
    )
    client = TestClient(app)

    def body():
        yield (
            b'--b\r\nContent-Disposition: form-data; name="audio"; filename="a.webm"\r\n'
            b"Content-Type: audio/webm\r\n\r\n"
        )
        yield b"x" * 64
        yield b"\r\n--b--\r\n"

    response = client.post(
        "/v1/stt/transcribe",
        content=body(),
        headers={"content-type": "multipart/form-data; boundary=b"},
    )
    assert response.status_code == 413


def test_transcribe_canonicalizes_model_casing_and_keeps_shared_state(tmp_path):
    transcriber = _StubTranscriber()
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=transcriber,
        speaker=_StubSpeaker(tmp_path),
    )
    client = TestClient(app)
    audio = base64.b64encode(b"fake-audio").decode("ascii")
    first = client.post("/v1/stt/transcribe", json={"audio_b64": audio, "model": "SMALL"})
    assert first.status_code == 200
    assert transcriber.model_name == "small"
    follow_up = client.post("/v1/stt/transcribe", json={"audio_b64": audio})
    assert follow_up.status_code == 200
    assert transcriber.model_name == "small"


def test_transcribe_maps_decoder_value_error_to_400(tmp_path):
    class _BadAudioTranscriber(_StubTranscriber):
        def transcribe(self, path: str, language: str | None = None) -> Transcription:
            raise ValueError("audio exceeds 120 second limit")

    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_BadAudioTranscriber(),
        speaker=_StubSpeaker(tmp_path),
    )
    response = TestClient(app).post(
        "/v1/stt/transcribe",
        json={"audio_b64": base64.b64encode(b"fake-audio").decode("ascii")},
    )
    assert response.status_code == 400
    assert "120 second limit" in response.json()["error"]


def test_http_speaker_streams_pcm_from_server(monkeypatch, tmp_path):
    import urllib.request

    from local_speech_server.speech.http_client import HttpSpeaker

    class _FakeResponse:
        headers = {
            "Content-Type": "audio/pcm",
            "X-Audio-Sample-Rate": "22050",
            "X-Audio-Channels": "1",
            "X-Audio-Sample-Width": "2",
        }

        def __init__(self):
            self.chunks = [b"ab", b"cd", b""]

        def read(self, _size=-1):
            return self.chunks.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def fake_urlopen(req, timeout=0):
        assert req.full_url.endswith("/v1/tts/stream")
        return _FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    speaker = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="piper")
    assert list(speaker.synthesize_stream("Hello", "en")) == [
        (b"ab", 22050, 1, 2),
        (b"cd", 22050, 1, 2),
    ]


def test_http_speaker_stream_handles_204_and_cached_wav(monkeypatch, tmp_path):
    import io
    import urllib.request
    import wave

    from local_speech_server.speech.http_client import HttpSpeaker

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(b"\x01\x00" * 10)
    wav_bytes = wav_buf.getvalue()

    class _Resp:
        def __init__(self, status, headers, body=b""):
            self.status = status
            self.headers = headers
            self._body = body

        def read(self, _size=-1):
            data, self._body = self._body, b""
            return data

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    responses = [
        _Resp(204, {}),
        _Resp(200, {"Content-Type": "audio/wav"}, wav_bytes),
    ]
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: responses.pop(0))
    speaker = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="piper")
    assert list(speaker.synthesize_stream("Empty", "en")) == []
    chunks = list(speaker.synthesize_stream("Cached", "en"))
    assert len(chunks) == 1
    assert chunks[0][1:] == (22050, 1, 2)
    assert chunks[0][0] == b"\x01\x00" * 10


def test_tts_stream_overflow_does_not_block_holding_tts_lock(monkeypatch):
    import threading

    import pytest

    from local_speech_server.speech import streaming as streaming_mod

    monkeypatch.setattr(streaming_mod, "MAX_QUEUED_PCM_BYTES", 10)

    class _HugeSpeaker:
        def synthesize_stream(self, text, language, voice=None, engine=None):
            yield b"123456", 22050, 1, 2
            yield b"123456", 22050, 1, 2
            yield b"123456", 22050, 1, 2

    lock = threading.Lock()
    stream = streaming_mod.TtsPcmStream(
        speaker=_HugeSpeaker(),
        tts_lock=lock,
        segments=["Hi"],
        lang="en",
        engine="piper",
    )
    assert stream.start() is not None
    with pytest.raises(RuntimeError, match="buffered audio limit"):
        while stream.next_chunk() is not None:
            pass
    assert lock.acquire(timeout=1.0), "producer must release the TTS lock on overflow"
    lock.release()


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

    def synthesize(
        self,
        text: str,
        lang: str,
        out_path: Path,
        voice: str | None = None,
        *,
        engine: str | None = None,
    ) -> float:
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


def test_server_rejects_oversized_audio_and_invalid_tts_test(tmp_path, monkeypatch):
    import local_speech_server.speech.server as server_mod

    monkeypatch.setattr(server_mod, "_MAX_AUDIO_UPLOAD_BYTES", 8)
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=_StubSpeaker(tmp_path),
    )
    client = TestClient(app)

    payload = base64.b64encode(b"123456789").decode("ascii")
    json_res = client.post("/v1/stt/transcribe", json={"audio_b64": payload})
    assert json_res.status_code == 413
    mp_res = client.post(
        "/v1/stt/transcribe",
        files={"audio": ("clip.webm", b"123456789", "audio/webm")},
    )
    assert mp_res.status_code == 413

    bad_json = client.post(
        "/v1/tts/test",
        content=b"not-json",
        headers={"content-type": "application/json"},
    )
    assert bad_json.status_code == 400
    assert client.post("/v1/tts/test", json=["bad"]).status_code == 400
    assert (
        client.post(
            "/v1/tts/test",
            content=b"{}",
            headers={"content-type": "text/plain"},
        ).status_code
        == 415
    )


def test_http_speaker_validates_voices_and_preserves_http_errors(tmp_path, monkeypatch):
    import io
    import json
    import urllib.error
    import urllib.request

    import pytest

    from local_speech_server.speech.http_client import (
        HttpSpeaker,
        SpeechServerError,
        _post_json,
    )

    piper = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="piper")
    assert piper.set_voice("en", "en_US-amy-medium") == "en_US-amy-medium.onnx"
    with pytest.raises(ValueError, match="cannot be selected"):
        piper.set_voice("en", "ru_RU-irina-medium")

    kartoffel = HttpSpeaker("http://127.0.0.1:7900", tmp_path, engine="kartoffel-nano")
    assert kartoffel.set_voice("de", "M10") == "m10"
    with pytest.raises(ValueError, match="has no EN voice"):
        kartoffel.set_voice("en", "m10")
    with pytest.raises(ValueError, match="unknown"):
        kartoffel.set_voice("de", "x99")

    body = json.dumps({"error": "No EN voice", "code": "voice_unavailable"}).encode()

    def fake_urlopen(_req, timeout=0):
        raise urllib.error.HTTPError(
            "http://127.0.0.1:7900/v1/tts/synthesize",
            422,
            "Unprocessable Entity",
            {},
            io.BytesIO(body),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(SpeechServerError) as excinfo:
        _post_json("http://127.0.0.1:7900/v1/tts/synthesize", {})
    assert excinfo.value.status_code == 422
    assert excinfo.value.code == "voice_unavailable"
    assert "No EN voice" in str(excinfo.value)


def test_server_rejects_oversized_request_body_and_bad_multipart(tmp_path, monkeypatch):
    import local_speech_server.speech.server as server_mod

    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=_StubSpeaker(tmp_path),
    )
    client = TestClient(app)
    bad_multipart = client.post(
        "/v1/stt/transcribe",
        content=b"not a multipart body",
        headers={"content-type": "multipart/form-data; boundary=xyz"},
    )
    assert bad_multipart.status_code == 400

    monkeypatch.setattr(server_mod, "_MAX_REQUEST_BODY_BYTES", 32)
    too_large = client.post(
        "/v1/tts/test",
        content=b'{"language":"en","padding":"' + b"x" * 64 + b'"}',
        headers={"content-type": "application/json"},
    )
    assert too_large.status_code == 413


def test_preload_warmups_call_model_loaders(tmp_path):
    from local_speech_server.speech.speaker import Speaker

    loaded: list[str] = []

    class _FakeVoice:
        def synthesize(self, text):
            yield type(
                "Chunk",
                (),
                {
                    "audio_int16_bytes": b"\x01\x00",
                    "sample_rate": 22050,
                    "sample_channels": 1,
                    "sample_width": 2,
                },
            )()

    speaker = Speaker(
        tmp_path,
        engine="piper",
        voice_loader=lambda path: loaded.append(path.name) or _FakeVoice(),
    )
    speaker.preload("piper")
    assert "en_GB-jarvis-high.onnx" in loaded

    class _FakeWhisperModel:
        pass

    transcriber = Transcriber(
        model_name="small",
        model_factory=lambda name, *, device, compute_type: _FakeWhisperModel(),
    )
    transcriber.preload()
    assert transcriber.is_loaded is True


def test_transcribe_rejects_unknown_stt_model(tmp_path):
    transcriber = _StubTranscriber()
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=transcriber,
        speaker=_StubSpeaker(tmp_path),
    )
    client = TestClient(app)
    res = client.post(
        "/v1/stt/transcribe",
        json={
            "audio_b64": base64.b64encode(b"fake-audio").decode("ascii"),
            "model": "untrusted/remote-model",
        },
    )
    assert res.status_code == 400
    assert transcriber.model_name == "small"


def test_explicit_voice_does_not_leak_into_subsequent_requests(tmp_path):
    import io
    import wave

    class _VoiceSpeaker:
        def __init__(self) -> None:
            self.voices_dir = tmp_path
            self.engine = "piper"
            self.calls: list[str | None] = []
            self.engines: list[str | None] = []

        def set_engine(self, engine: str) -> None:
            raise AssertionError("requests must not mutate the shared engine selection")

        def synthesize(
            self,
            text: str,
            lang: str,
            out_path: Path,
            voice: str | None = None,
            *,
            engine: str | None = None,
        ) -> float:
            self.calls.append(voice)
            self.engines.append(engine)
            if voice == "bad.onnx":
                raise ValueError("unknown voice")
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(22050)
                wav.writeframes(b"\x01\x00" * 100)
            out_path.write_bytes(buf.getvalue())
            return 100 / 22050

    speaker = _VoiceSpeaker()
    app = build_speech_app(
        voices_dir=tmp_path,
        transcriber=_StubTranscriber(),
        speaker=speaker,
    )
    client = TestClient(app)

    explicit = client.post(
        "/v1/tts/synthesize",
        json={"text": "One.", "language": "en", "voice": "custom.onnx"},
    )
    assert explicit.status_code == 200
    assert speaker.calls[-1] == "custom.onnx"

    auto = client.post("/v1/tts/synthesize", json={"text": "One.", "language": "en"})
    assert auto.status_code == 200
    assert speaker.calls[-1] is None
    assert len(speaker.calls) == 2

    auto_hit = client.post(
        "/v1/tts/synthesize",
        json={"text": "One.", "language": "en", "voice": "auto"},
    )
    assert auto_hit.headers["x-audio-cache"] == "hit"
    assert len(speaker.calls) == 2

    german = client.post(
        "/v1/tts/synthesize",
        json={"text": "Hallo.", "language": "de", "engine": "kartoffel-nano"},
    )
    assert german.status_code == 200
    assert speaker.engines[-1] == "kartoffel-nano"
    assert speaker.engine == "piper"

    bad = client.post(
        "/v1/tts/synthesize",
        json={"text": "Two.", "language": "en", "voice": "bad.onnx"},
    )
    assert bad.status_code == 422


def test_tts_pcm_stream_normalizes_auto_voice_without_mutating_speaker():
    import threading

    from local_speech_server.speech.streaming import TtsPcmStream

    class _RecorderSpeaker:
        def __init__(self) -> None:
            self.voices: list[str | None] = []

        def set_voice(self, *_args: object) -> None:
            raise AssertionError("streaming must not mutate the shared voice selection")

        def synthesize_stream(
            self,
            text: str,
            language: str,
            voice: str | None = None,
            engine: str | None = None,
        ):
            self.voices.append(voice)
            yield b"\x01\x00", 22050, 1, 2

    for requested, expected in (("auto", None), (None, None), ("custom.onnx", "custom.onnx")):
        speaker = _RecorderSpeaker()
        stream = TtsPcmStream(
            speaker=speaker,
            tts_lock=threading.Lock(),
            segments=["Hi"],
            lang="en",
            engine="piper",
            voice=requested,
        )
        assert stream.start() == (b"\x01\x00", 22050, 1, 2)
        assert stream.next_chunk() is None
        assert speaker.voices == [expected]


def test_tts_pcm_stream_producer_releases_tts_lock_without_slow_consumer():
    import threading
    import time

    from local_speech_server.speech.streaming import TtsPcmStream

    class _ManyChunksSpeaker:
        def synthesize_stream(self, text, language, voice=None, engine=None):
            for _ in range(50):
                yield b"\x01\x00", 22050, 1, 2

    lock = threading.Lock()
    stream = TtsPcmStream(
        speaker=_ManyChunksSpeaker(),
        tts_lock=lock,
        segments=["Hi"],
        lang="en",
        engine="piper",
    )
    assert stream.start() is not None
    deadline = time.monotonic() + 2.0
    acquired = False
    while time.monotonic() < deadline:
        if lock.acquire(blocking=False):
            lock.release()
            acquired = True
            break
        time.sleep(0.01)
    assert acquired, "producer held the TTS lock while consumer was not draining"
    stream.cancel()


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
