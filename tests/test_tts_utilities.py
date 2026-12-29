"""Unit tests for shared TTS/WAV runtime helpers."""

from __future__ import annotations

import wave

import pytest

from local_speech_server.tts import (
    flatten_samples,
    read_wav_floats,
    root_cause_text,
    write_pcm16_wav,
)


def test_root_cause_text_unwraps_cause_and_context():
    try:
        try:
            raise ValueError("deep root")
        except ValueError as root:
            raise RuntimeError("wrapper") from root
    except RuntimeError as wrapped:
        assert root_cause_text(wrapped) == "ValueError: deep root"
    assert root_cause_text(ValueError("plain")) == "ValueError: plain"


def test_wav_round_trip_generator_and_invalid_width(tmp_path):
    out = tmp_path / "clip.wav"
    duration = write_pcm16_wav(out, (v for v in [0.0, 0.5, -0.5, 1.0]), 16000)
    assert duration == pytest.approx(4 / 16000)

    samples, rate = read_wav_floats(out)
    assert rate == 16000
    # Generator fallback truncates float*32767 toward zero, read divides by 32768.
    assert samples == pytest.approx([0.0, 16383 / 32768, -16383 / 32768, 32767 / 32768])

    bad = tmp_path / "8bit.wav"
    with wave.open(str(bad), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(8000)
        wav.writeframes(b"\x00")
    with pytest.raises(RuntimeError, match="expected 16-bit"):
        read_wav_floats(bad)


def test_read_wav_floats_downmixes_stereo_by_first_channel(tmp_path):
    import io
    import struct

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(struct.pack("<4h", 1000, -1000, 2000, -2000))
    path = tmp_path / "stereo.wav"
    path.write_bytes(buffer.getvalue())
    samples, rate = read_wav_floats(path)
    assert rate == 16000
    assert samples == pytest.approx([1000 / 32768, 2000 / 32768])


def test_flatten_samples_handles_nested_lists_and_tensor_like():
    assert flatten_samples([[0.1, 0.2], (0.3, [0.4])]) == pytest.approx([0.1, 0.2, 0.3, 0.4])

    class FakeTensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def float(self):
            return self

        def reshape(self, *_shape):
            return self

        def tolist(self):
            return [0.5, -0.5]

    assert flatten_samples(FakeTensor()) == [0.5, -0.5]


def test_write_pcm16_wav_concurrent_and_error_cleanup(tmp_path):
    import sys
    import threading

    out = tmp_path / "shared.wav"
    errors: list[BaseException] = []

    def writer(value: float) -> None:
        try:
            for _ in range(10):
                try:
                    write_pcm16_wav(out, [value] * 256, 16000)
                except PermissionError:
                    # Windows NTFS can briefly deny simultaneous os.replace()
                    # onto the exact same destination path.
                    if sys.platform != "win32":
                        raise
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(0.1 * i,)) for i in range(1, 5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors
    samples, rate = read_wav_floats(out)
    assert rate == 16000 and len(samples) == 256
    assert not list(tmp_path.glob("*.tmp"))

    bad = tmp_path / "bad.wav"
    with pytest.raises(RuntimeError, match="non-finite"):
        write_pcm16_wav(bad, [0.0, float("nan")], 16000)
    assert not bad.exists()
    assert not list(tmp_path.glob("*.tmp"))
