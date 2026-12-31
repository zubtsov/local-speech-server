"""WAV helpers for float samples returned by the Hugging Face engines."""

from __future__ import annotations

import io
import math
import struct
import wave
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from local_speech_server.core.atomic_io import atomic_open


def samples_to_pcm16_bytes(samples: Iterable[float] | Sequence[float]) -> tuple[bytes, int]:
    """Convert float samples in [-1, 1] to little-endian PCM16 bytes and frame count."""
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and (isinstance(samples, (list, tuple)) or hasattr(samples, "__array__")):
        array = np.asarray(samples, dtype=np.float64).reshape(-1)
        if array.size == 0:
            raise RuntimeError("HF TTS produced no audio for the given text.")
        if not bool(np.all(np.isfinite(array))):
            raise RuntimeError("TTS produced non-finite audio samples; refusing to write WAV.")
        pcm = (np.clip(array, -1.0, 1.0) * 32767.0).astype("<i2")
        return pcm.tobytes(), int(array.size)

    values = samples.tolist() if hasattr(samples, "tolist") else samples
    out = bytearray()
    total = 0
    batch: list[int] = []
    for sample in values:
        value = float(sample)
        if not math.isfinite(value):
            raise RuntimeError("TTS produced non-finite audio samples; refusing to write WAV.")
        value = max(-1.0, min(1.0, value))
        batch.append(int(value * 32767))
        if len(batch) >= 8192:
            out.extend(struct.pack(f"<{len(batch)}h", *batch))
            total += len(batch)
            batch.clear()
    if batch:
        out.extend(struct.pack(f"<{len(batch)}h", *batch))
        total += len(batch)
    if total == 0:
        raise RuntimeError("HF TTS produced no audio for the given text.")
    return bytes(out), total


def build_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int,
    *,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM frames in a standard RIFF/WAVE header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm_bytes)
    return buf.getvalue()


def write_pcm16_wav(
    path: str | Path, samples: Iterable[float] | Sequence[float], sample_rate: int
) -> float:
    """Write float samples in [-1, 1] as a mono 16-bit PCM WAV; return duration (s).

    Samples are clipped to full scale and must be finite. The WAV is
    written to a temporary sibling and atomically replaced only on
    success, so a failed/non-finite synthesis never leaves a truncated
    file at ``path``.
    """
    pcm_bytes, count = samples_to_pcm16_bytes(samples)
    with atomic_open(path) as temp_file, wave.open(temp_file, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm_bytes)
    return count / sample_rate


def read_wav_floats(path: str | Path) -> tuple[list[float], int]:
    """Read a (mono) PCM16 WAV as float samples plus its sample rate."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if width != 2:
        raise RuntimeError(f"expected 16-bit PCM audio in {path}, got {width * 8}-bit")
    ints = struct.unpack(f"<{len(raw) // 2}h", raw[: len(raw) - len(raw) % 2])
    if channels > 1:  # downmix by taking the first channel's frames
        ints = ints[::channels]
    return [value / 32768.0 for value in ints], rate


def flatten_samples(wav: Any) -> list[float]:
    """Flatten a torch/numpy/list waveform (possibly shape (1, T)) to floats."""
    if hasattr(wav, "detach"):  # torch tensor
        return wav.detach().cpu().float().reshape(-1).tolist()
    if hasattr(wav, "reshape") and hasattr(wav, "tolist"):  # numpy array
        return wav.reshape(-1).tolist()
    values = wav.tolist() if hasattr(wav, "tolist") else wav
    out: list[float] = []
    for item in values:
        if isinstance(item, (list, tuple)):
            out.extend(flatten_samples(item))
        else:
            out.append(float(item))
    return out
