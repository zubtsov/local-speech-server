"""Reference ``.wav`` voices for the NeuTTS Mini cloning engine."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from local_speech_server.core.atomic_io import atomic_write_json, interprocess_lock
from local_speech_server.languages import SUPPORTED_LANGUAGES

#: Hidden cache directory inside ``voices_dir`` holding cloned voice files
#: (NeuTTS ``.mtv`` encodings) and the reference metadata manifest.
REFERENCE_CACHE_DIRNAME = ".wilhelm_cache"


def normalize_reference_name(reference: str | Path) -> str:
    """Reference file name for a stem/name/path (``clara`` -> ``clara.wav``)."""
    name = Path(str(reference)).name.strip()
    if name.lower().endswith(".onnx"):
        raise ValueError(
            f"{name!r} is a Piper .onnx voice; cloning voices are .wav reference "
            "files (a few seconds of speech), e.g. ref_en.wav"
        )
    if not name.lower().endswith(".wav"):
        name += ".wav"
    return name


def _valid_reference_file(path: Path) -> bool:
    """Match Speaker's reference check: a real clip, not an empty stub."""
    try:
        return path.is_file() and path.stat().st_size > 1024
    except OSError:
        return False


def resolve_reference_file(voices_dir: Path, filename: str) -> Path:
    """Resolve ``voices_dir/filename`` to the real reference file.

    Prefers an exact-case valid clip, then the lexicographically first valid
    case-insensitive match (so wrong-case stubs cannot shadow real clips and
    resolution agrees with the dropdown/default), then an exact-case file,
    and finally any case-insensitive file match.
    """
    exact = voices_dir / filename
    target = filename.lower()
    try:
        candidates = sorted(
            (p for p in voices_dir.iterdir() if p.name.lower() == target and p.is_file()),
            key=lambda p: p.name,
        )
    except OSError:
        candidates = []
    valid = [p for p in candidates if _valid_reference_file(p)]
    for path in valid:
        if path.name == filename:
            return path
    if valid:
        return valid[0]
    if exact.is_file():
        return exact
    return candidates[0] if candidates else exact


def discover_reference_wavs(voices_dir: Path) -> list[Path]:
    """Valid ``*.wav`` reference files present in ``voices_dir``, sorted.

    Suffix matching is case-insensitive so ``REF_EN.WAV`` works on
    case-sensitive filesystems too; empty/truncated stubs (<1 KiB) are
    excluded just like Speaker rejects them.
    """
    if not voices_dir.is_dir():
        return []
    return sorted(
        (
            path
            for path in voices_dir.iterdir()
            if path.suffix.lower() == ".wav" and _valid_reference_file(path)
        ),
        key=lambda path: (path.name.lower(), path.name),
    )


def reference_language_from_filename(path: str | Path) -> str | None:
    """Supported language code embedded as a name token (``ref_de.wav`` -> ``de``).

    Looks at whole alphanumeric tokens separated by punctuation/spaces, so
    ``alice-voice.wav`` has no language token while ``alice_en.wav``,
    ``ref_ru.wav`` and ``de.wav`` do.
    """
    stem = Path(str(path)).stem
    for token in re.findall(r"[A-Za-z]+", stem):
        code = token.lower()
        if code in SUPPORTED_LANGUAGES:
            return code
    return None


def sidecar_transcript(path: str | Path) -> tuple[str, Path] | None:
    """Transcript stored beside a reference WAV (``alice.txt``/``alice.wav.txt``)."""
    wav = Path(path)
    for candidate in (wav.with_suffix(".txt"), wav.with_name(wav.name + ".txt")):
        try:
            text = candidate.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            return text, candidate
    return None


def reference_cache_dir(voices_dir: Path) -> Path:
    """Directory for cloned reference artifacts inside ``voices_dir``."""
    return Path(voices_dir) / REFERENCE_CACHE_DIRNAME


def neutts_clone_path(voices_dir: Path, wav_path: str | Path) -> Path:
    """``.mtv`` clone file path for a reference WAV under ``voices_dir``.

    Includes a short hash of the exact filename to prevent case collisions
    (``Ref.wav`` vs ``ref.wav``) on case-sensitive filesystems while falling
    back to legacy ``<stem>.mtv`` files when already present.
    """
    wav = Path(wav_path)
    neutts_dir = reference_cache_dir(voices_dir) / "neutts"
    legacy = neutts_dir / f"{wav.stem}.mtv"
    if legacy.is_file():
        return legacy
    suffix = hashlib.sha256(wav.name.encode("utf-8")).hexdigest()[:8]
    return neutts_dir / f"{wav.stem}_{suffix}.mtv"


def _reference_manifest_path(voices_dir: Path) -> Path:
    return reference_cache_dir(voices_dir) / "references.json"


def _reference_lock_path(voices_dir: Path) -> Path:
    return reference_cache_dir(voices_dir) / "references.lock"


def load_reference_cache(voices_dir: Path) -> dict[str, dict[str, object]]:
    """Read the reference metadata manifest (empty when absent/corrupt)."""
    try:
        data = json.loads(_reference_manifest_path(voices_dir).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): value for key, value in data.items() if isinstance(value, dict)}


def save_reference_cache(voices_dir: Path, entries: dict[str, dict[str, object]]) -> None:
    """Best-effort locked atomic write of the reference metadata manifest."""
    path = _reference_manifest_path(voices_dir)
    try:
        with interprocess_lock(_reference_lock_path(voices_dir), timeout=10.0):
            atomic_write_json(path, entries)
    except OSError, TimeoutError:
        pass


def reference_file_sha256(path: str | Path) -> str:
    """Content hash of a reference WAV (cache staleness detection)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
