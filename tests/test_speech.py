import sys
import threading
import time
import wave
from pathlib import Path

import pytest

from local_speech_server import voices
from local_speech_server.speech import (
    WHISPER_MODELS,
    Speaker,
    Transcriber,
    VoiceMissingError,
    WhisperDownloadError,
    whisper_model_names,
)
from local_speech_server.speech import whisper as speech_module
from local_speech_server.speech.whisper import _register_windows_cuda_dlls


class FakeChunk:
    sample_rate = 22050
    sample_width = 2
    sample_channels = 1

    def __init__(self, n_frames):
        self.audio_int16_bytes = b"\x00\x00" * n_frames


class FakeVoice:
    def synthesize(self, text):
        yield FakeChunk(2205)  # 0.1 s of silence per call


def test_speaker_writes_wav_and_reports_duration(tmp_path):
    speaker = Speaker(tmp_path, voice_loader=lambda path: FakeVoice())
    out = tmp_path / "out.wav"
    duration = speaker.synthesize("Hallo Welt.", "de", out)
    assert duration == pytest.approx(0.1)
    with wave.open(str(out), "rb") as wav:
        assert wav.getframerate() == 22050
        assert wav.getnframes() == 2205


class FakeInfo:
    language = "en"
    language_probability = 0.99


class FakeSegment:
    text = " hello pi "


class RecordingModel:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def transcribe(self, path, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("Unable to load cuBLAS")
        return [FakeSegment()], FakeInfo()


def make_transcriber(models, device="auto"):
    def factory(name, device, compute_type):
        return models.setdefault(
            device, RecordingModel(device == "cuda" and models.get("_cuda_fails"))
        )

    return Transcriber(model_name="fake", device=device, model_factory=factory)


def test_cpu_transcription_uses_greedy_beam():
    models = {"_cuda_fails": False}
    t = make_transcriber(models, device="cpu")
    result = t.transcribe("clip.wav")
    assert result.text == "hello pi"
    assert models["cpu"].calls[0]["beam_size"] == 1
    assert models["cpu"].calls[0]["vad_filter"] is True
    assert t.is_loaded and not t.is_loading


def test_cuda_uses_beam5():
    models = {"_cuda_fails": False}
    t = make_transcriber(models, device="cuda")
    t.transcribe("clip.wav")
    assert models["cuda"].calls[0]["beam_size"] == 5


def test_cpu_fallback_maps_cuda_only_compute_type():
    calls: list[tuple[str, str]] = []

    def factory(name, device, compute_type):
        calls.append((device, compute_type))
        if device == "cuda" and compute_type != "int8":
            raise RuntimeError("CUDA unavailable")
        return RecordingModel(fail=device == "cuda")

    t = Transcriber(
        model_name="fake",
        device="auto",
        compute_type="int8_float16",
        model_factory=factory,
    )
    result = t.transcribe("clip.wav")
    assert result.text == "hello pi"
    assert t.effective_device == "cpu"
    assert calls == [("cuda", "int8_float16"), ("cpu", "int8")]


def test_cuda_inference_fallback_maps_compute_type():
    calls: list[tuple[str, str]] = []

    def factory(name, device, compute_type):
        calls.append((device, compute_type))
        return RecordingModel(fail=device == "cuda")

    t = Transcriber(
        model_name="fake",
        device="auto",
        compute_type="float16",
        model_factory=factory,
    )
    result = t.transcribe("clip.wav")
    assert result.text == "hello pi"
    assert t.effective_device == "cpu"
    assert calls == [("cuda", "float16"), ("cpu", "int8")]


class RemoteProtocolError(Exception):
    pass


@pytest.mark.parametrize(
    "error",
    [
        OSError(
            "Consistency check failed: file should be of size 123 but has size 45 "
            "(network issues while downloading?)"
        ),
        RemoteProtocolError(
            "peer closed connection without sending complete message body (incomplete chunked read)"
        ),
    ],
)
def test_truncated_download_errors_retry_on_cuda(error):
    state = {"calls": [], "failures": 1}

    def factory(name, device, compute_type):
        state["calls"].append(device)
        if state["failures"] > 0:
            state["failures"] -= 1
            raise error
        return RecordingModel()

    t = Transcriber(
        model_name="large-v3",
        device="auto",
        model_factory=factory,
        download_attempts=3,
        sleep=lambda _: None,
    )
    model = t.ensure_loaded()
    assert model is not None and t.is_loaded
    assert t.effective_device == "cuda"
    assert t.load_warning is None
    assert state["calls"] == ["cuda", "cuda"]


def test_explicit_cuda_inference_failure_does_not_fall_back_to_cpu():
    calls: list[str] = []

    class FailingCudaModel:
        def transcribe(self, *args, **kwargs):
            raise RuntimeError("CUDA driver lost")

    def factory(name, device, compute_type):
        calls.append(device)
        if device == "cuda":
            return FailingCudaModel()
        return RecordingModel()

    t = Transcriber(
        model_name="large-v3",
        device="cuda",
        model_factory=factory,
        sleep=lambda _: None,
    )
    with pytest.raises(RuntimeError, match="CUDA driver lost"):
        t.transcribe("clip.wav")
    assert calls == ["cuda"]
    assert t.effective_device == "cuda"
    assert t.load_warning is None


def test_cuda_inference_failure_retries_on_cpu():
    # CUDA model constructs fine but fails at first inference (missing
    # cuBLAS/cuDNN) -- must retry on CPU instead of failing the turn.
    models = {"_cuda_fails": True}
    t = make_transcriber(models, device="auto")
    result = t.transcribe("clip.wav")
    assert result.text == "hello pi"
    assert t.effective_device == "cpu"
    assert "CPU" in t.load_warning
    assert models["cpu"].calls[0]["beam_size"] == 1


# The exact failure reported when a ~3 GB Whisper download is cut off:
# the Hugging Face cache holds every file except model.bin, and the Hub
# cannot be reached to complete the snapshot (WinError 10054).
INCOMPLETE_SNAPSHOT_MESSAGE = (
    "The cached snapshot for 'Systran/faster-whisper-large-v3' "
    "(revision 'main', commit edaa852ec7e145841d8ffdb056a99866b5f0a478) "
    "is incomplete: 1 file(s) are missing (model.bin). The Hub could not "
    "be reached (ConnectError: [WinError 10054] An existing connection "
    "was forcibly closed by the remote host). Re-run the download with "
    "network access to complete the snapshot."
)


def download_flaky_factory(state):
    """Factory that raises the incomplete-snapshot error while
    ``state['failures']`` lasts, then builds a working model."""

    def factory(name, device, compute_type):
        state["calls"].append(device)
        if state["failures"] > 0:
            state["failures"] -= 1
            raise RuntimeError(INCOMPLETE_SNAPSHOT_MESSAGE)
        return RecordingModel()

    return factory


def test_transient_incomplete_snapshot_retries_without_cpu_fallback():
    # Regression: an incomplete download was misreported as "CUDA Whisper
    # unavailable ... install the nvidia wheels" and retried on CPU,
    # which needs the same missing model.bin and failed identically.
    # It must instead retry the download (resuming it) on CUDA.
    state = {"calls": [], "failures": 2}
    delays: list[float] = []
    t = Transcriber(
        model_name="large-v3",
        device="auto",
        model_factory=download_flaky_factory(state),
        sleep=delays.append,
    )
    model = t.ensure_loaded()
    assert model is not None and t.is_loaded
    assert t.effective_device == "cuda"
    assert t.load_warning is None  # no bogus "CUDA unavailable" warning
    assert state["calls"] == ["cuda", "cuda", "cuda"]  # CPU never tried
    assert delays == [2.0, 4.0]  # exponential backoff between attempts


def test_persistent_incomplete_snapshot_raises_download_error():
    state = {"calls": [], "failures": 99}
    delays: list[float] = []
    t = Transcriber(
        model_name="large-v3",
        device="auto",
        model_factory=download_flaky_factory(state),
        download_attempts=3,
        sleep=delays.append,
    )
    with pytest.raises(WhisperDownloadError, match="not a CUDA/GPU problem") as excinfo:
        t.ensure_loaded()
    assert "model.bin" in str(excinfo.value)  # underlying cause preserved
    assert state["calls"] == ["cuda"] * 3  # retried, never fell back to CPU
    assert delays == [2.0, 4.0]
    assert not t.is_loaded and not t.is_loading
    assert t.effective_device is None
    # A later attempt (e.g. first use after a failed preload, once the
    # network is back) retries the download and succeeds.
    state["failures"] = 0
    t.ensure_loaded()
    assert t.effective_device == "cuda"


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_explicit_device_retries_download_then_raises(device):
    state = {"calls": [], "failures": 99}
    t = Transcriber(
        model_name="large-v3",
        device=device,
        model_factory=download_flaky_factory(state),
        download_attempts=3,
        sleep=lambda _: None,
    )
    with pytest.raises(WhisperDownloadError):
        t.ensure_loaded()
    assert state["calls"] == [device] * 3


def test_genuine_cuda_load_failure_falls_back_to_cpu_immediately():
    # A missing cuBLAS/cuDNN DLL is a real CUDA problem: no pointless
    # download retries, straight to the CPU fallback as before.
    calls: list[str] = []
    delays: list[float] = []

    def factory(name, device, compute_type):
        calls.append(device)
        if device == "cuda":
            raise RuntimeError(
                "Unable to load cuBLAS from cublas64_12.dll; cudnn64_9.dll not found"
            )
        return RecordingModel()

    t = Transcriber(
        model_name="large-v3",
        device="auto",
        model_factory=factory,
        download_attempts=3,
        sleep=delays.append,
    )
    result = t.transcribe("clip.wav")
    assert result.text == "hello pi"
    assert t.effective_device == "cpu"
    assert "CUDA unavailable" in t.load_warning
    assert calls == ["cuda", "cpu"]
    assert delays == []


def test_missing_voice_error_mentions_download_command(tmp_path):
    speaker = Speaker(tmp_path)  # no voices downloaded, real loader
    with pytest.raises(VoiceMissingError, match="download-voices"):
        speaker.ensure_loaded("ru")


def test_whisper_model_catalogue_covers_default():
    from local_speech_server.options import whisper_model_options
    from local_speech_server.speech.server import build_parser

    default_model = build_parser().parse_args([]).stt_model
    assert default_model == "tinyasr"
    assert Transcriber().model_name == "tinyasr"
    names = whisper_model_names()
    ui_values = [value for _label, value in whisper_model_options(default_model)]
    assert ui_values[0] == "tinyasr"
    assert default_model in ui_values
    assert "large-v3-turbo" in names and "small" in names
    assert all(info.label for info in WHISPER_MODELS)


def test_set_model_unloads_and_next_transcribe_loads_new_model():
    requested: list[str] = []

    def factory(name, device, compute_type):
        requested.append(name)
        return RecordingModel()

    t = Transcriber(model_name="large-v3", device="cpu", model_factory=factory)
    t.transcribe("clip.wav")
    assert requested == ["large-v3"] and t.is_loaded
    # Same model / empty name: no-op, loaded model kept.
    assert t.set_model("large-v3") is False and t.is_loaded
    assert t.set_model("") is False and t.is_loaded
    # New model: unloaded now, loaded (with the new name) on next use.
    assert t.set_model("small") is True
    assert not t.is_loaded and t.effective_device is None
    t.transcribe("clip.wav")
    assert requested == ["large-v3", "small"]
    assert t.model_name == "small"


def test_set_model_during_slow_preload_does_not_block_and_discards_stale_load():
    # Regression: set_model used to wait on the same lock held across the
    # whole download/retry cycle, freezing the UI model dropdown while
    # a background preload was still running. A switch must return at once
    # and the stale load must not publish itself as the active model.
    entered = threading.Event()
    release = threading.Event()

    class TaggedModel(RecordingModel):
        def __init__(self, name):
            super().__init__()
            self.name = name

    loaded: list[str] = []

    def factory(name, device, compute_type):
        loaded.append(name)
        if name == "large-v3":
            entered.set()
            assert release.wait(5)
        return TaggedModel(name)

    transcriber = Transcriber(model_name="large-v3", device="cpu", model_factory=factory)
    result: list[object] = []
    thread = threading.Thread(
        target=lambda: result.append(transcriber.ensure_loaded()), daemon=True
    )
    thread.start()
    try:
        assert entered.wait(2)
        started = time.monotonic()
        assert transcriber.set_model("small") is True
        assert time.monotonic() - started < 1.0
        assert not transcriber.is_loaded
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert loaded == ["large-v3", "small"]
    assert result and getattr(result[0], "name", None) == "small"
    assert transcriber.model_name == "small"
    assert transcriber.is_loaded and transcriber.effective_device == "cpu"


def test_speaker_speaks_with_selected_voice_and_caches_by_file(tmp_path):
    loaded: list[str] = []

    def loader(path):
        loaded.append(Path(path).name)
        return FakeVoice()

    speaker = Speaker(tmp_path, voice_loader=loader)
    out = tmp_path / "out.wav"
    # Default selection is the catalogue voice for the language.
    assert speaker.selected_filename("en") == "en_GB-jarvis-high.onnx"
    speaker.synthesize("Hello.", "en", out)
    assert speaker.set_voice("en", "en_US-amy-medium") == "en_US-amy-medium.onnx"
    speaker.synthesize("Hello again.", "en", out)
    speaker.synthesize("And again.", "en", out)  # cached, no reload
    assert loaded == ["en_GB-jarvis-high.onnx", "en_US-amy-medium.onnx"]
    # Switching back reuses the already-loaded default voice.
    speaker.set_voice("en", "en_GB-jarvis-high.onnx")
    speaker.synthesize("Back.", "en", out)
    assert len(loaded) == 2
    assert set(speaker._voices) == {"en_GB-jarvis-high.onnx", "en_US-amy-medium.onnx"}


def test_speaker_rejects_voice_for_wrong_language(tmp_path):
    speaker = Speaker(tmp_path, voice_loader=lambda path: FakeVoice())
    with pytest.raises(ValueError, match="cannot be selected"):
        speaker.set_voice("en", "ru_RU-irina-medium")
    # The failed pick leaves the previous (default) selection in place.
    assert speaker.selected_filename("en") == "en_GB-jarvis-high.onnx"


def test_speaker_rejects_explicit_wrong_language_voice_before_loading(tmp_path):
    loaded: list[str] = []
    speaker = Speaker(tmp_path, voice_loader=lambda path: loaded.append(path.name) or FakeVoice())
    with pytest.raises(ValueError, match="cannot be selected"):
        speaker.synthesize(
            "Hello.",
            "en",
            tmp_path / "out.wav",
            voice="ru_RU-irina-medium",
        )
    assert loaded == []
    with pytest.raises(ValueError, match="cannot be selected"):
        list(speaker.synthesize_stream("Hello.", "en", voice="ru_RU-irina-medium"))
    assert loaded == []


def test_decode_wav_rejects_overlong_audio(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from local_speech_server.speech import whisper as whisper_module

    monkeypatch.setattr(whisper_module, "MAX_DECODED_AUDIO_SECONDS", 1)
    path = tmp_path / "long.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 16000)
    with pytest.raises(ValueError, match="exceeds 1 second limit"):
        whisper_module._decode_audio_wav(path)


def test_decode_wav_accepts_high_sample_rate_within_duration_limit(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from local_speech_server.speech import whisper as whisper_module

    monkeypatch.setattr(whisper_module, "MAX_DECODED_AUDIO_SECONDS", 2)
    path = tmp_path / "high-rate.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(b"\x00\x00" * 72000)  # 1.5 s at 48 kHz
    audio = whisper_module._decode_audio_wav(path)
    assert np.allclose(audio, 0.0)
    assert 23800 <= len(audio) <= 24200


def test_piper_unpronounceable_text_yields_brief_silence(tmp_path):
    class SilentVoice:
        def synthesize(self, text):
            return iter(())

    speaker = Speaker(tmp_path, voice_loader=lambda path: SilentVoice())
    out = tmp_path / "silence.wav"
    duration = speaker.synthesize("---", "en", out)
    assert duration == pytest.approx(1102 / 22050)
    with wave.open(str(out), "rb") as wav:
        assert wav.getnframes() == 1102
        assert wav.getframerate() == 22050
    assert list(tmp_path.glob("*.tmp")) == []


def test_piper_synthesis_failure_leaves_no_partial_file_or_temp(tmp_path):
    class Chunk:
        sample_rate = 22050
        sample_channels = 1
        sample_width = 2
        audio_int16_bytes = b"\x00\x00" * 100

    class FailingVoice:
        def synthesize(self, text):
            yield Chunk()
            raise RuntimeError("boom mid-stream")

    speaker = Speaker(tmp_path, voice_loader=lambda path: FailingVoice())
    out = tmp_path / "partial.wav"
    with pytest.raises(RuntimeError, match="boom mid-stream"):
        speaker.synthesize("hello", "en", out)
    assert not out.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_faster_whisper_audio_decode_matches_installed_av(tmp_path):
    # Regression: faster-whisper 1.2.1 decodes via
    # av.open(..., metadata_errors="ignore"), a parameter PyAV removed
    # in 19.0, so every real transcription failed with "open() got an
    # unexpected keyword argument 'metadata_errors'" -- while the
    # fake-model tests above never touched the real decode path.
    # pyproject pins av<19; exercise the real decoder so a future
    # incompatible bump fails here instead of at the microphone.
    # Skipped only where faster-whisper/av are not installed at all.
    pytest.importorskip("av")
    decode_audio = pytest.importorskip("faster_whisper.audio").decode_audio
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)
    audio = decode_audio(str(path), sampling_rate=16000)
    assert str(audio.dtype) == "float32"
    assert 15900 <= len(audio) <= 16100


def test_lenient_whisper_audio_decode_matches_pyav_wav(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("av")
    from local_speech_server.speech.whisper import _decode_audio_lenient

    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(b"\x00\x10" * 44100)
    audio = _decode_audio_lenient(path)
    assert audio.dtype == np.float32
    assert 15900 <= len(audio) <= 16100
    assert np.abs(audio).max() > 0.001


def test_lenient_audio_decode_falls_back_to_ffmpeg_and_wav_without_pyav(tmp_path, monkeypatch):
    import shutil
    import subprocess

    np = pytest.importorskip("numpy")
    from local_speech_server.speech.whisper import _decode_audio_lenient

    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(32000)
        wav.writeframes(b"\x00\x10\x00\x10" * 3200)

    monkeypatch.setitem(sys.modules, "av", None)

    # 1. With ffmpeg present: uses ffmpeg CLI and returns float32 array.
    expected = np.array([0.25, -0.5, 0.75], dtype="<f4")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/ffmpeg")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, expected.tobytes(), b""),
    )
    decoded_ffmpeg = _decode_audio_lenient(path, sampling_rate=16000)
    assert decoded_ffmpeg.dtype == np.float32
    assert np.allclose(decoded_ffmpeg, expected)

    # 2. Without ffmpeg: falls back to stdlib wave decoding + resampling.
    monkeypatch.setattr(shutil, "which", lambda name: None)
    decoded_wav = _decode_audio_lenient(path, sampling_rate=16000)
    assert decoded_wav.dtype == np.float32
    assert 1550 <= len(decoded_wav) <= 1650
    assert np.abs(decoded_wav).max() > 0.001


def test_missing_faster_whisper_raises_clear_error_without_cpu_fallback(monkeypatch):
    from local_speech_server.speech.whisper import WhisperDependencyMissingError

    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    t = Transcriber(model_name="small", device="auto")
    with pytest.raises(WhisperDependencyMissingError, match="faster-whisper"):
        t.ensure_loaded()
    assert t.effective_device is None
    assert t.load_warning is None


def test_cuda_decode_error_uses_lenient_decode_without_cpu_fallback(tmp_path):
    # "Invalid argument: 'avcodec_send_packet()' returned 22" comes from
    # PyAV decoding a bad packet, not CUDA; retrying the same file on CPU
    # fails identically. The same CUDA model must decode leniently instead.
    pytest.importorskip("numpy")
    pytest.importorskip("av")
    path = tmp_path / "bad.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)

    calls: list[str] = []
    audio_args: list[object] = []

    class DecodeThenSucceedModel:
        def transcribe(self, audio, **kwargs):
            audio_args.append(audio)
            if isinstance(audio, str):
                raise ValueError("Invalid argument: 'avcodec_send_packet()' returned 22")
            return [FakeSegment()], FakeInfo()

    def factory(name, device, compute_type):
        calls.append(device)
        return DecodeThenSucceedModel()

    t = Transcriber(model_name="fake", device="auto", model_factory=factory)
    result = t.transcribe(path)
    assert result.text == "hello pi"
    assert calls == ["cuda"]
    assert t.effective_device == "cuda"
    assert t.load_warning is None
    assert isinstance(audio_args[0], str)
    assert not isinstance(audio_args[1], (str, Path))


def test_unrecoverable_decode_error_does_not_fall_back_to_cpu(monkeypatch):
    monkeypatch.setattr(
        speech_module,
        "_decode_audio_lenient",
        lambda path: (_ for _ in ()).throw(RuntimeError("no frames")),
    )
    calls: list[str] = []

    class FailingModel:
        def transcribe(self, *args, **kwargs):
            raise ValueError("Invalid argument: 'avcodec_send_packet()' returned 22")

    def factory(name, device, compute_type):
        calls.append(device)
        return FailingModel()

    t = Transcriber(model_name="fake", device="auto", model_factory=factory)
    with pytest.raises(ValueError, match="avcodec_send_packet"):
        t.transcribe("bad.wav")
    assert calls == ["cuda"]
    assert t.effective_device == "cuda"
    assert t.load_warning is None


def test_register_windows_cuda_dlls_preloads_dlls_by_full_path(tmp_path, monkeypatch):
    # Regression: add_dll_directory alone left CTranslate2's bare-name
    # LoadLibraryA("cublas64_12.dll") failing on a real Windows host
    # ("Library cublas64_12.dll is not found or cannot be loaded"),
    # even with the nvidia-*-cu12 wheels installed. Registration must
    # also prepend PATH and preload the DLLs by full path, once.
    import ctypes
    import os
    import site

    cublas_bin = tmp_path / "nvidia" / "cublas" / "bin"
    cudnn_bin = tmp_path / "nvidia" / "cudnn" / "bin"
    cublas_bin.mkdir(parents=True)
    cudnn_bin.mkdir(parents=True)
    for dll in (
        cublas_bin / "cublas64_12.dll",
        cublas_bin / "cublasLt64_12.dll",
        cudnn_bin / "cudnn64_9.dll",
    ):
        dll.write_bytes(b"")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(speech_module, "_PRELOADED_CUDA_DLLS", set())
    monkeypatch.setattr(speech_module, "_CUDA_DLL_DIRECTORY_HANDLES", [])
    monkeypatch.setenv("PATH", "C:\\Windows")

    registered: list[str] = []
    loaded: list[str] = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: registered.append(p), raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda p: loaded.append(p))

    _register_windows_cuda_dlls()
    assert [Path(p) for p in registered] == [cublas_bin, cudnn_bin]
    assert {Path(p) for p in loaded} == {
        cublas_bin / "cublas64_12.dll",
        cublas_bin / "cublasLt64_12.dll",
        cudnn_bin / "cudnn64_9.dll",
    }
    path_entries = os.environ["PATH"].split(os.pathsep)
    assert path_entries[:2] == [str(cublas_bin), str(cudnn_bin)]

    # Idempotent: a second registration (model reload) neither reloads
    # the DLLs, re-registers directories nor duplicates the PATH entries.
    _register_windows_cuda_dlls()
    assert len(registered) == 2
    assert len(loaded) == 3
    assert os.environ["PATH"].split(os.pathsep).count(str(cublas_bin)) == 1


def test_register_windows_cuda_dlls_noop_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(speech_module, "_CUDA_DLL_DIRECTORY_HANDLES", [])
    assert _register_windows_cuda_dlls() is None
    assert speech_module._CUDA_DLL_DIRECTORY_HANDLES == []


def test_register_windows_cuda_dlls_defers_cudnn_to_cuda_torch(tmp_path, monkeypatch):
    # Regression: nvidia-cudnn-cu12 and CUDA PyTorch ship identically named
    # cudnn*_9.dll files from different CUDA/minor versions. Preloading
    # nvidia/cudnn/bin before importing torch caused WinError 127 when
    # torch loaded cudnn_cnn64_9.dll.
    import ctypes
    import os
    import site
    import types

    cublas_bin = tmp_path / "nvidia" / "cublas" / "bin"
    cudnn_bin = tmp_path / "nvidia" / "cudnn" / "bin"
    torch_lib = tmp_path / "torch" / "lib"
    for d in (cublas_bin, cudnn_bin, torch_lib):
        d.mkdir(parents=True)
    for dll in (
        cublas_bin / "cublas64_12.dll",
        cudnn_bin / "cudnn64_9.dll",
        torch_lib / "cudnn64_9.dll",
    ):
        dll.write_bytes(b"")

    registered: list[str] = []
    loaded: list[str] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(
        os, "add_dll_directory", lambda p: registered.append(p) or object(), raising=False
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda p: loaded.append(p) or object())
    monkeypatch.setenv("PATH", r"C:\Windows\System32")
    monkeypatch.setattr(speech_module, "_CUDA_DLL_DIRECTORY_HANDLES", [])
    monkeypatch.setattr(speech_module, "_PRELOADED_CUDA_DLLS", set())
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

    _register_windows_cuda_dlls()
    assert [Path(p) for p in registered] == [cublas_bin]
    assert [Path(p) for p in loaded] == [cublas_bin / "cublas64_12.dll"]
    assert str(cudnn_bin) not in os.environ["PATH"].split(os.pathsep)


def test_speaker_resolves_uppercase_onnx_voice_files(tmp_path):
    model = tmp_path / "EN_US-AMY-MEDIUM.ONNX"
    model.write_bytes(b"x" * 2048)
    config = tmp_path / "EN_US-AMY-MEDIUM.ONNX.json"
    config.write_text("{}", encoding="utf-8")
    assert voices.voice_is_downloaded(tmp_path, "EN_US-AMY-MEDIUM")
    loaded = []
    speaker = Speaker(tmp_path)
    speaker._load_voice = lambda path, config_path=None: (
        loaded.append(Path(path).name) or FakeVoice()
    )
    speaker.set_voice("en", "EN_US-AMY-MEDIUM")
    speaker.ensure_loaded("en")
    assert loaded == ["EN_US-AMY-MEDIUM.ONNX"]


def test_speaker_caches_uppercase_voice_under_single_resolved_key(tmp_path):
    model = tmp_path / "EN_US-AMY-MEDIUM.ONNX"
    model.write_bytes(b"x" * 2048)
    (tmp_path / "EN_US-AMY-MEDIUM.ONNX.json").write_text("{}", encoding="utf-8")
    loaded = []

    def loader(path):
        loaded.append(Path(path).name)
        return FakeVoice()

    speaker = Speaker(tmp_path, voice_loader=loader)
    for voice in ("EN_US-AMY-MEDIUM", "en_US-amy-medium"):
        speaker.set_voice("en", voice)
        speaker.ensure_loaded("en")
    assert loaded == ["EN_US-AMY-MEDIUM.ONNX"]
    assert list(speaker._voices) == ["EN_US-AMY-MEDIUM.ONNX"]


def test_speaker_passes_resolved_config_to_piper_load(tmp_path, monkeypatch):
    try:
        from piper_tts import voice as piper_voice
    except ImportError:
        piper_voice = pytest.importorskip("piper.voice")

    model = tmp_path / "EN_US-AMY-MEDIUM.ONNX"
    model.write_bytes(b"x" * 2048)
    config = tmp_path / "EN_US-AMY-MEDIUM.onnx.json"
    config.write_text("{}", encoding="utf-8")
    loaded = []
    warmed = []

    class FakeVoice:
        def synthesize(self, text):
            warmed.append(text)
            yield object()

    def fake_load(model_path, config_path=None, **kwargs):
        loaded.append((Path(model_path).name, Path(config_path).name))
        return FakeVoice()

    monkeypatch.setattr(piper_voice.PiperVoice, "load", staticmethod(fake_load))
    speaker = Speaker(tmp_path)
    speaker.set_voice("en", "EN_US-AMY-MEDIUM")
    speaker.ensure_loaded("en")
    assert loaded == [("EN_US-AMY-MEDIUM.ONNX", "EN_US-AMY-MEDIUM.onnx.json")]
    assert warmed == ["Hello."]  # warm-up synthesis ran once


def test_speaker_piper_warmup_swallows_synthesis_error(tmp_path, monkeypatch):
    try:
        from piper_tts import voice as piper_voice
    except ImportError:
        piper_voice = pytest.importorskip("piper.voice")

    model = tmp_path / "en_GB-jarvis-high.onnx"
    model.write_bytes(b"x" * 2048)
    (tmp_path / "en_GB-jarvis-high.onnx.json").write_text("{}", encoding="utf-8")

    class BrokenVoice:
        def synthesize(self, text):
            raise RuntimeError("warm-up synthesis failed")

    monkeypatch.setattr(piper_voice.PiperVoice, "load", staticmethod(lambda *a, **k: BrokenVoice()))
    speaker = Speaker(tmp_path)
    speaker.ensure_loaded("en")  # warm-up failure is swallowed


def test_speaker_reset_voice_all_and_explicit_voice_loading(tmp_path):
    loaded = []

    def loader(path):
        loaded.append(Path(path).name)
        return FakeVoice()

    speaker = Speaker(tmp_path, voice_loader=loader)
    speaker.set_voice("en", "en_US-amy-medium")
    speaker.set_voice("de", "de_DE-ramona-low")
    out = tmp_path / "out.wav"
    speaker.synthesize("Hello.", "en", out, voice="en_US-ryan-medium")
    assert loaded == ["en_US-ryan-medium.onnx"]
    # An explicit per-synthesis voice does not overwrite the selection.
    assert speaker.selected_filename("en") == "en_US-amy-medium.onnx"
    assert speaker.selected_filename("de") == "de_DE-ramona-low.onnx"
    speaker.reset_voice()
    assert speaker.selected_filename("en") == "en_GB-jarvis-high.onnx"
    assert speaker.selected_filename("de") == "de_DE-thorsten-medium.onnx"


def test_speaker_rejects_piper_stub_and_missing_config(tmp_path):
    (tmp_path / "en_US-amy-medium.onnx").write_bytes(b"x" * 10)
    (tmp_path / "en_US-amy-medium.onnx.json").write_text("{}", encoding="utf-8")
    (tmp_path / "de_DE-thorsten-medium.onnx").write_bytes(b"x" * 2048)
    speaker = Speaker(tmp_path)
    with pytest.raises(VoiceMissingError, match="en_US-amy-medium"):
        speaker.ensure_loaded("en", "en_US-amy-medium")
    with pytest.raises(VoiceMissingError, match="de_DE-thorsten-medium"):
        speaker.ensure_loaded("de", "de_DE-thorsten-medium")


def test_missing_selected_voice_error_names_the_voice(tmp_path):
    speaker = Speaker(tmp_path)  # no voices on disk, real loader
    speaker.set_voice("de", "de_DE-ramona-low")
    with pytest.raises(VoiceMissingError, match="de_DE-ramona-low"):
        speaker.ensure_loaded("de")
    with pytest.raises(VoiceMissingError, match="download-voices de_DE-ramona-low"):
        speaker.ensure_loaded("de")


def test_speaker_auto_downloads_missing_catalogue_voice_on_first_use(tmp_path, monkeypatch):
    from local_speech_server.speech import speaker as speaker_module

    downloaded: list[str] = []
    loaded: list[str] = []

    def fake_download(voices_dir, voice, **_kwargs):
        downloaded.append(str(voice))
        model = Path(voices_dir) / "en_GB-jarvis-high.onnx"
        model.write_bytes(b"x" * 2048)
        (Path(voices_dir) / "en_GB-jarvis-high.onnx.json").write_text("{}", encoding="utf-8")
        return model

    monkeypatch.setattr(speaker_module, "download_voice", fake_download)
    speaker = Speaker(tmp_path, auto_download=True)
    speaker._load_voice = lambda path, config_path=None: (
        loaded.append(Path(path).name) or FakeVoice()
    )
    speaker.set_voice("en", "en_GB-jarvis-high")
    speaker.ensure_loaded("en")
    assert downloaded == ["en_GB-jarvis-high.onnx"]
    assert loaded == ["en_GB-jarvis-high.onnx"]
    # Second call uses cached voice without re-downloading.
    speaker.ensure_loaded("en")
    assert len(downloaded) == 1
