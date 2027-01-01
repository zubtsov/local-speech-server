"""Tests for TelegramMessenger/TinyASR support and Transcriber dispatch."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pytest

from local_speech_server.options import whisper_model_options
from local_speech_server.speech import (
    TINYASR_MODEL_ID,
    Transcriber,
    Transcription,
    is_tinyasr_model,
)
from local_speech_server.speech import tinyasr as tinyasr_module


def test_is_tinyasr_model_matches_aliases():
    for alias in (
        "tinyasr",
        "TinyASR",
        "  tiny-asr  ",
        "telegram-tinyasr",
        "telegram/tinyasr",
        "TelegramMessenger/TinyASR",
    ):
        assert is_tinyasr_model(alias), alias
    for other in ("", None, "small", "large-v3-turbo", "Systran/faster-whisper-small"):
        assert not is_tinyasr_model(other), other


def test_join_tinyasr_words_handles_spacing_and_join_flag():
    pieces = [
        {"text": "Hello,", "start": 0.1, "end": 0.4},
        {"text": "world!", "start": 0.5, "end": 0.9},
        {"text": "\n\n", "start": 0.9, "end": 0.9, "join": True},
        {"text": "Next", "start": 1.0, "end": 1.2},
        {"text": "line.", "start": 1.3, "end": 1.6},
    ]
    assert tinyasr_module._join_tinyasr_words(pieces) == "Hello, world!\n\nNext line."
    assert tinyasr_module._join_tinyasr_words([]) == ""


def test_normalize_tinyasr_lang():
    assert tinyasr_module._normalize_tinyasr_lang(None) is None
    assert tinyasr_module._normalize_tinyasr_lang("auto") is None
    assert tinyasr_module._normalize_tinyasr_lang("DE-de") == "de"
    assert tinyasr_module._normalize_tinyasr_lang("ru_RU") == "ru"
    assert tinyasr_module._normalize_tinyasr_lang("en") == "en"
    with pytest.raises(ValueError, match="do not support language"):
        tinyasr_module._normalize_tinyasr_lang("ja")


def test_ensure_tinyasr_models_downloads_and_caches(tmp_path, monkeypatch):
    calls: list[tuple[str, str]] = []
    source_dir = tmp_path / "hf"
    source_dir.mkdir()

    def fake_hf_hub_download(*, repo_id: str, filename: str):
        calls.append((repo_id, filename))
        out = source_dir / filename.replace("/", "_")
        out.write_bytes(gzip.compress(f"payload:{filename}".encode()))
        return str(out)

    fake_hub = type("FakeHub", (), {"hf_hub_download": staticmethod(fake_hf_hub_download)})
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    model_dir = tmp_path / "models"
    result = tinyasr_module.ensure_tinyasr_models(
        model_dir, download_attempts=2, sleep=lambda _: None
    )
    assert result == model_dir
    assert (model_dir / "silero_vad.onnx").read_bytes() == b"payload:models/silero_vad.onnx.gz"
    assert (model_dir / "tinylid.bin").read_bytes() == b"payload:models/tinylid.bin.gz"
    assert (model_dir / "en-ru-uk.tzf").read_bytes() == b"payload:models/en-ru-uk.tzf.gz"
    assert (model_dir / "fr-de.tzf").read_bytes() == b"payload:models/fr-de.tzf.gz"
    assert len(calls) == 4

    # Second call hits local uncompressed cache with zero downloads.
    calls.clear()
    tinyasr_module.ensure_tinyasr_models(model_dir)
    assert calls == []


def test_ensure_gunzipped_rejects_oversized_decompressed_data(tmp_path, monkeypatch):
    gz_file = tmp_path / "bomb.gz"
    gz_file.write_bytes(gzip.compress(b"x" * 100))
    fake_hub = type(
        "FakeHub",
        (),
        {"hf_hub_download": staticmethod(lambda **_: str(gz_file))},
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    dest = tmp_path / "out" / "bomb.bin"
    with pytest.raises(RuntimeError, match="uncompressed data exceeds"):
        tinyasr_module._ensure_gunzipped("models/bomb.gz", dest, max_bytes=10)
    assert not dest.exists()


def test_ensure_gunzipped_retries_transient_errors(tmp_path, monkeypatch):
    attempts = 0
    gz_file = tmp_path / "a.gz"
    gz_file.write_bytes(gzip.compress(b"ok"))
    sleeps: list[float] = []

    def flaky_download(*, repo_id: str, filename: str):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError("reset by peer")
        return str(gz_file)

    fake_hub = type("FakeHub", (), {"hf_hub_download": staticmethod(flaky_download)})
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    dest = tmp_path / "out" / "a.bin"
    tinyasr_module._ensure_gunzipped(
        "models/a.gz",
        dest,
        download_attempts=4,
        download_backoff=1.0,
        sleep=sleeps.append,
    )
    assert attempts == 3
    assert sleeps == [1.0, 2.0]
    assert dest.read_bytes() == b"ok"


class _FakeTinyAsr:
    def __init__(self, fail: bool = False):
        self.loaded = False
        self.fail = fail
        self.calls: list[tuple[str, str | None]] = []

    def ensure_loaded(self) -> None:
        self.loaded = True

    def transcribe(self, audio_path: str | Path, language: str | None = None):
        self.calls.append((str(audio_path), language))
        if self.fail:
            raise RuntimeError("tinyasr boom")
        return "Hallo Welt.", "de", 0.97


class _FakeWhisper:
    def transcribe(self, path, **kwargs):
        info = type("Info", (), {"language": "en", "language_probability": 0.99})()
        seg = type("Seg", (), {"text": "hello whisper"})()
        return [seg], info


def test_transcriber_dispatches_tinyasr_and_switches_back_to_whisper():
    fake_tiny = _FakeTinyAsr()
    t = Transcriber(
        model_name="TelegramMessenger/TinyASR",
        device="auto",
        model_factory=lambda name, device, compute_type: _FakeWhisper(),
        tinyasr_factory=lambda: fake_tiny,
    )
    assert t.model_name == TINYASR_MODEL_ID
    result = t.transcribe("clip.wav", language="de")
    assert result == Transcription(text="Hallo Welt.", language="de", probability=0.97)
    assert fake_tiny.loaded is True
    assert fake_tiny.calls == [("clip.wav", "de")]
    assert t.effective_device == "cpu"
    assert t.is_loaded is True

    # Switching back to Whisper clears the old TinyASR model and uses Whisper.
    assert t.set_model("small") is True
    assert t.is_loaded is False
    result2 = t.transcribe("clip.wav")
    assert result2.text == "hello whisper"


def test_transcriber_does_not_cuda_fallback_on_tinyasr_error():
    whisper_calls = 0

    def whisper_factory(name, device, compute_type):
        nonlocal whisper_calls
        whisper_calls += 1
        return _FakeWhisper()

    t = Transcriber(
        model_name="tinyasr",
        device="auto",
        model_factory=whisper_factory,
        tinyasr_factory=lambda: _FakeTinyAsr(fail=True),
    )
    with pytest.raises(RuntimeError, match="tinyasr boom"):
        t.transcribe("clip.wav")
    assert whisper_calls == 0


def test_whisper_model_options_lists_tinyasr_without_duplicate_alias():
    options = whisper_model_options("TelegramMessenger/TinyASR")
    values = [value for _label, value in options]
    assert values.count(TINYASR_MODEL_ID) == 1
    assert "TelegramMessenger/TinyASR" not in values


def test_missing_tinyasr_dll_reports_clear_license_and_env_hint(tmp_path, monkeypatch):
    missing = tmp_path / "missing-tinyasr.dll"
    monkeypatch.setenv("LOCAL_SPEECH_TINYASR_DLL", str(missing))
    assert tinyasr_module.default_tinyasr_dll_path() == missing
    with pytest.raises(FileNotFoundError, match="Apache-2.0"):
        tinyasr_module.load_tinyasr_library()


def test_ensure_tinyasr_library_downloads_verifies_and_caches(tmp_path):
    import hashlib
    import io
    import zipfile

    dll_payload = b"MZ-fake-tinyasr-dll-payload"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("tinyasr.dll", dll_payload)
        zf.writestr("LICENSE", "Apache License 2.0\n")
        zf.writestr("BUILD_INFO.json", '{"api_version": 10}\n')
    archive = buf.getvalue()
    archive_sha = hashlib.sha256(archive).hexdigest()
    dll_sha = hashlib.sha256(dll_payload).hexdigest()

    dest = tmp_path / "tinyasr" / "tinyasr.dll"
    calls: list[str] = []

    def fake_fetch(url: str) -> bytes:
        calls.append(url)
        return archive

    result = tinyasr_module.ensure_tinyasr_library(
        dest,
        download_url="https://example.invalid/tinyasr.zip",
        expected_archive_sha256=archive_sha,
        expected_dll_sha256=dll_sha,
        fetch_bytes=fake_fetch,
        sleep=lambda _: None,
    )
    assert result == dest
    assert dest.read_bytes() == dll_payload
    assert (dest.parent / "tinyasr.LICENSE").read_text() == "Apache License 2.0\n"
    assert (dest.parent / "tinyasr.BUILD_INFO.json").read_text() == '{"api_version": 10}\n'
    assert calls == ["https://example.invalid/tinyasr.zip"]

    # Cached file skips re-download.
    calls.clear()
    tinyasr_module.ensure_tinyasr_library(
        dest,
        download_url="https://example.invalid/tinyasr.zip",
        fetch_bytes=fake_fetch,
    )
    assert calls == []


def test_ensure_tinyasr_library_rejects_oversized_archive_and_dll(tmp_path, monkeypatch):
    import io
    import zipfile

    dest = tmp_path / "tinyasr.dll"
    monkeypatch.setattr(tinyasr_module, "_MAX_TINYASR_ARCHIVE_BYTES", 10)
    with pytest.raises(RuntimeError, match="archive.*byte limit"):
        tinyasr_module.ensure_tinyasr_library(
            dest,
            download_url="https://example.invalid/tinyasr.zip",
            fetch_bytes=lambda _url: b"x" * 11,
            sleep=lambda _: None,
        )
    assert not dest.exists()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("tinyasr.dll", b"12345")
    archive = buf.getvalue()
    monkeypatch.setattr(tinyasr_module, "_MAX_TINYASR_ARCHIVE_BYTES", len(archive) + 1)
    monkeypatch.setattr(tinyasr_module, "_MAX_TINYASR_DLL_BYTES", 4)
    with pytest.raises(RuntimeError, match="DLL.*byte limit"):
        tinyasr_module.ensure_tinyasr_library(
            dest,
            download_url="https://example.invalid/tinyasr.zip",
            fetch_bytes=lambda _url: archive,
            sleep=lambda _: None,
        )
    assert not dest.exists()


def test_ensure_tinyasr_library_rejects_sha256_mismatch(tmp_path):
    dest = tmp_path / "tinyasr" / "tinyasr.dll"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        tinyasr_module.ensure_tinyasr_library(
            dest,
            download_url="https://example.invalid/tinyasr.zip",
            expected_archive_sha256="0" * 64,
            fetch_bytes=lambda _url: b"corrupted",
            sleep=lambda _: None,
        )
    assert not dest.exists()
