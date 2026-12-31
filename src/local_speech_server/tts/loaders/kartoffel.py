"""Kartoffel TinyVoca Nano loader (German-only ONNX graphs on CPU)."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

from local_speech_server.tts.builtin_voices import (
    KARTOFFEL_DEFAULT_VOICES,
    KARTOFFEL_HF_MODEL_ID,
    KARTOFFEL_MAX_FRAMES,
    KARTOFFEL_MAX_TOKENS,
    KARTOFFEL_SAMPLE_RATE,
    KARTOFFEL_SNAPSHOT_PATTERNS,
    KARTOFFEL_VOICES,
)
from local_speech_server.tts.runtime import (
    KARTOFFEL_TTS_INSTALL_HINT,
    TtsDependencyMissingError,
    root_cause_text,
)


class KartoffelHandle:
    """Speaker-facing wrapper around the Kartoffel TinyVoca Nano ONNX graphs.

    ``phonemize`` is the bundled ``tiny_voca.text.phonemize`` (German
    ``dizione`` frontend, ``own``): text -> phoneme ``ids``/``stress``.
    The acoustic graph maps phonemes + speaker index to mel/f0/uv, the
    vocoder graph maps those to a 24 kHz waveform -- upstream's
    documented ONNX inference path, run on CPU (the model is tiny;
    ~15x realtime using up to 4 intra-op CPU threads). ``synthesize`` follows
    the ``(text, language=..., speaker=...) -> (samples, sample_rate)``
    handle protocol consumed by ``Speaker``.
    """

    def __init__(
        self,
        acoustic,
        vocoder,
        phonemize,
        speakers,
        sample_rate: int = KARTOFFEL_SAMPLE_RATE,
        max_tokens: int = KARTOFFEL_MAX_TOKENS,
        max_frames: int = KARTOFFEL_MAX_FRAMES,
        np_module=None,
    ):
        self._acoustic = acoustic
        self._vocoder = vocoder
        self._phonemize = phonemize
        self.speakers = list(speakers)
        self.sample_rate = int(sample_rate)
        self._max_tokens = max(1, int(max_tokens))
        self._max_frames = max(1, int(max_frames))
        self._np = np_module

    def _numpy(self):
        if self._np is None:
            import numpy as np

            self._np = np
        return self._np

    def _validate_request(self, language: str | None, speaker: str | None) -> str:
        # Defense in depth (Speaker guards first): this model speaks
        # German only -- never feed it another language's text.
        if language is not None and (language or "")[:2].lower() != "de":
            raise ValueError(
                f"Kartoffel TinyVoca Nano speaks German only, not "
                f"{str(language).upper()}; switch speech engine for "
                "English/Russian sentences"
            )
        default = KARTOFFEL_DEFAULT_VOICES["de"]
        voice = speaker or (default if default in self.speakers else self.speakers[0])
        if voice not in self.speakers:
            raise ValueError(
                f"Unknown Kartoffel TinyVoca Nano voice {voice!r}. "
                f"Available ({len(self.speakers)}): "
                f"{self.speakers[:10]} ..."
            )
        return voice

    def synthesize(
        self,
        text: str,
        language: str | None = None,
        speaker: str | None = None,
    ) -> tuple[list[float], int]:
        voice = self._validate_request(language, speaker)
        pieces: list = []
        for chunk in self._chunks(text):
            piece = self._synthesize_chunk(chunk, voice)
            if piece is not None and piece.size:
                pieces.append(piece)
        if not pieces:
            # Nothing pronounceable (e.g. punctuation only): upstream's
            # frontend raises NothingToPronounce. A brief silence reads
            # as a pause and keeps the reply's other sentences speaking,
            # instead of muting German for the rest of the turn.
            return [0.0] * int(0.05 * self.sample_rate), self.sample_rate
        np = self._numpy()
        samples = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        # Peak-normalize like upstream's examples (0.92 of full scale).
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 1e-6:
            samples = samples * (0.92 / peak)
        return samples.tolist(), self.sample_rate

    def synthesize_stream(
        self,
        text: str,
        language: str | None = None,
        speaker: str | None = None,
    ):
        """Yield ``(samples, sample_rate)`` chunks incrementally as each segment renders."""
        voice = self._validate_request(language, speaker)
        np = self._numpy()
        yielded = False
        for chunk in self._chunks(text):
            piece = self._synthesize_chunk(chunk, voice)
            if piece is None or not piece.size:
                continue
            peak = float(np.max(np.abs(piece)))
            if peak > 1e-6:
                gain = min(0.92 / peak, 4.0)
                piece = piece * gain
            yielded = True
            yield piece.tolist(), self.sample_rate
        if not yielded:
            yield [0.0] * int(0.05 * self.sample_rate), self.sample_rate

    def warm_up(self) -> None:
        """Warm the G2P frontend + ONNX graphs with a tiny phrase."""
        self.synthesize("Hallo.", language="de")

    def _chunks(self, text: str) -> list[str]:
        """Text pieces that each phonemize to at most ``max_tokens`` tokens."""

        def fits(candidate: str) -> bool:
            try:
                return len(self._phonemize(candidate).ids) <= self._max_tokens
            except ValueError:
                return False

        try:
            if len(self._phonemize(text).ids) <= self._max_tokens:
                return [text]
        except ValueError:
            return []  # unpronounceable as a whole -> brief silence
        words = text.split()
        if not words:
            return []
        pieces: list[str] = []
        idx = 0
        total = len(words)
        while idx < total:
            best = idx + 1
            if fits(words[idx]):
                low, high = idx + 2, total
                while low <= high:
                    mid = (low + high) // 2
                    if fits(" ".join(words[idx:mid])):
                        best = mid
                        low = mid + 1
                    else:
                        high = mid - 1
            pieces.append(" ".join(words[idx:best]))
            idx = best
        return pieces

    def _synthesize_chunk(self, text: str, voice: str):
        try:
            ph = self._phonemize(text)
        except ValueError:
            return None  # unpronounceable chunk: skip it, keep the rest
        # A single word/piece over the token limit (not realistic for
        # German words) is truncated rather than fed over-long.
        ids = tuple(ph.ids)[: self._max_tokens]
        stress = tuple(ph.stress)[: len(ids)]
        np = self._numpy()
        mel, f0, uv, durations = self._acoustic.run(
            None,
            {
                "tokens": np.array([ids], np.int64),
                "stress": np.array([stress], np.int64),
                "speaker": np.array([self.speakers.index(voice)], np.int64),
                "emotion": np.array([0], np.int64),  # 0 = neutral
                "strength": np.array([1.0], np.float32),
                "speed": np.array([1.0], np.float32),
                "noise_scale": np.array([1.0], np.float32),
            },
        )
        duration_array = np.asarray(durations, dtype=np.float64).reshape(-1)
        total_frames = float(duration_array.sum()) if duration_array.size else 0.0
        if total_frames > self._max_frames:
            words = text.split()
            if len(words) > 1:
                # The model graph does not enforce its own 32 s/frame
                # limit: split over-long chunks on a word boundary.
                mid = len(words) // 2
                left = self._synthesize_chunk(" ".join(words[:mid]), voice)
                right = self._synthesize_chunk(" ".join(words[mid:]), voice)
                if left is None:
                    return right
                if right is None:
                    return left
                return np.concatenate([left, right])

            # A single very long token/word cannot be split on words:
            # cap the frame/time axis to the limit. Mel is
            # [batch, frames, mels]: never cap the mels axis (a test or
            # config with max_frames < 80 must not shrink features).
            def cap(value, axes: tuple[int, ...] | None = None):
                array = np.asarray(value)
                target_axes = range(1, array.ndim) if axes is None else axes
                over = [
                    a for a in target_axes if a < array.ndim and array.shape[a] > self._max_frames
                ]
                if not over:
                    return value
                slices = [slice(None)] * array.ndim
                for axis in over:
                    slices[axis] = slice(0, self._max_frames)
                return array[tuple(slices)]

            mel_ndim = np.asarray(mel).ndim
            mel = cap(mel, (mel_ndim - 2 if mel_ndim >= 2 else 0,))
            f0, uv = cap(f0), cap(uv)
        wav = self._vocoder.run(None, {"mel": mel, "f0": f0, "uv": uv})[0][0]
        return np.asarray(wav, dtype=np.float32).reshape(-1)


_LOAD_LOCK = threading.Lock()
_INJECTED_SRC_DIRS: list[str] = []


def _remove_injected_imports() -> None:
    """Undo ``sys.path`` / module-cache changes from an earlier snapshot load."""
    if not _INJECTED_SRC_DIRS:
        return
    old_dirs = [Path(entry).resolve() for entry in _INJECTED_SRC_DIRS]
    injected = set(_INJECTED_SRC_DIRS)
    sys.path[:] = [entry for entry in sys.path if entry not in injected]
    _INJECTED_SRC_DIRS.clear()
    for name, module in list(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        try:
            resolved = Path(filename).resolve()
        except OSError:
            continue
        if any(resolved.is_relative_to(directory) for directory in old_dirs):
            sys.modules.pop(name, None)


def load_kartoffel_model() -> KartoffelHandle:
    """Load Kartoffel TinyVoca Nano via ONNX Runtime (downloads on first use).

    CPU-only by design (upstream's ONNX path; the model runs ~15x
    realtime using up to 4 intra-op CPU threads, and the ``onnxruntime``
    wheel in the kartoffel-tts extra ships no CUDA provider). Only the
    files in :data:`KARTOFFEL_SNAPSHOT_PATTERNS` download (~60 MB: the
    two ONNX graphs, ``config.json`` and the bundled pure-Python
    ``dizione`` G2P frontend with its lexicon -- upstream's documented
    ONNX inference path imports that frontend from the snapshot, so it
    runs locally; the PyTorch weights are not downloaded or used).
    """
    try:
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise TtsDependencyMissingError(
            f"Kartoffel TinyVoca Nano ({KARTOFFEL_HF_MODEL_ID}) needs "
            f"onnxruntime + numpy + huggingface-hub; "
            f"{KARTOFFEL_TTS_INSTALL_HINT}."
        ) from exc
    with _LOAD_LOCK:
        try:
            download_kwargs: dict[str, object] = {
                "allow_patterns": list(KARTOFFEL_SNAPSHOT_PATTERNS),
            }
            revision = (os.environ.get("WILHELM_KARTOFFEL_REVISION") or "").strip() or None
            if revision is not None:
                download_kwargs["revision"] = revision
            repo_dir = Path(snapshot_download(KARTOFFEL_HF_MODEL_ID, **download_kwargs))
            config = json.loads((repo_dir / "config.json").read_text(encoding="utf-8"))
            speakers = list(config.get("speakers") or KARTOFFEL_VOICES["de"])
            sample_rate = int(config.get("sample_rate") or KARTOFFEL_SAMPLE_RATE)
            max_tokens = int(config.get("max_tokens") or KARTOFFEL_MAX_TOKENS)
            max_frames = int(config.get("max_frames") or KARTOFFEL_MAX_FRAMES)
            _remove_injected_imports()
            src_dir = str(repo_dir / "src")
            # Append rather than prepend so downloaded snapshot modules cannot
            # shadow stdlib or installed third-party packages.
            sys.path.append(src_dir)
            _INJECTED_SRC_DIRS.append(src_dir)
            from tiny_voca import text as tv_text

            tv_text.set_frontend("own")  # bundled German dizione, no espeak-ng
            # The graphs are tiny: a handful of intra-op threads is as fast
            # as all-core defaults but leaves the machine/browser responsive
            # when the background prefetcher synthesizes ahead during playback.
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            acoustic = ort.InferenceSession(
                str(repo_dir / "onnx" / "acoustic.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            vocoder = ort.InferenceSession(
                str(repo_dir / "onnx" / "vocoder.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            handle = KartoffelHandle(
                acoustic,
                vocoder,
                tv_text.phonemize,
                speakers,
                sample_rate=sample_rate,
                max_tokens=max_tokens,
                max_frames=max_frames,
                np_module=np,
            )
            handle.warm_up()
            return handle
        except Exception as exc:
            raise RuntimeError(
                f"Kartoffel TinyVoca Nano ({KARTOFFEL_HF_MODEL_ID}) failed "
                f"to load ({root_cause_text(exc)})."
            ) from exc
