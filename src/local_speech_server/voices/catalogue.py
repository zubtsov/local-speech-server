"""Piper voice catalogue: names, languages, discovery and completeness."""

from __future__ import annotations

import json
from pathlib import Path

_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com"

#: language code -> catalogue voice stem of its default voice. The
#: downloader path and file name are derived from :data:`VOICE_CATALOGUE`
#: below so the default cannot drift from the catalogue entry.
_DEFAULT_VOICE_STEMS: dict[str, str] = {
    "en": "en_US-lessac-medium",
    "de": "de_DE-thorsten-medium",
    "ru": "ru_RU-irina-medium",
}

#: Every voice the UI/CLI can download by name: voice stem (file name
#: without ``.onnx``) -> (catalogue path, language code). The default
#: voice per language is the first entry for that language. Paths follow
#: the catalogue layout ``<lang>/<locale>/<speaker>/<quality>``.
VOICE_CATALOGUE: dict[str, tuple[str, str]] = {
    "en_US-lessac-medium": ("en/en_US/lessac/medium", "en"),
    "en_US-lessac-low": ("en/en_US/lessac/low", "en"),
    "en_US-amy-medium": ("en/en_US/amy/medium", "en"),
    "en_US-amy-low": ("en/en_US/amy/low", "en"),
    "en_US-ryan-medium": ("en/en_US/ryan/medium", "en"),
    "en_US-ryan-high": ("en/en_US/ryan/high", "en"),
    "en_US-kristin-medium": ("en/en_US/kristin/medium", "en"),
    "en_GB-alan-medium": ("en/en_GB/alan/medium", "en"),
    "en_GB-alan-low": ("en/en_GB/alan/low", "en"),
    "en_GB-alba-medium": ("en/en_GB/alba/medium", "en"),
    "en_GB-jarvis-high": ("https://huggingface.co/vishalrao8/piper-jarvis-high/resolve/main", "en"),
    "de_DE-thorsten-medium": ("de/de_DE/thorsten/medium", "de"),
    "de_DE-thorsten-low": ("de/de_DE/thorsten/low", "de"),
    "de_DE-thorsten-high": ("de/de_DE/thorsten/high", "de"),
    "de_DE-ramona-low": ("de/de_DE/ramona/low", "de"),
    "de_AT-thorsten-medium": ("de/de_AT/thorsten/medium", "de"),
    "de_AT-thorsten-high": ("de/de_AT/thorsten/high", "de"),
    "ru_RU-irina-medium": ("ru/ru_RU/irina/medium", "ru"),
    "ru_RU-irina-low": ("ru/ru_RU/irina/low", "ru"),
    "ru_RU-dmitri-medium": ("ru/ru_RU/dmitri/medium", "ru"),
    "ru_RU-dmitri-low": ("ru/ru_RU/dmitri/low", "ru"),
}

#: language code -> (catalogue path, file name) of the default voice.
#: Medium voices: good quality on CPU at realtime-or-faster speed.
DEFAULT_VOICES: dict[str, tuple[str, str]] = {
    lang: (VOICE_CATALOGUE[stem][0], f"{stem}.onnx") for lang, stem in _DEFAULT_VOICE_STEMS.items()
}


def normalize_voice_name(voice: str | Path) -> str:
    """Normalize a voice reference to a file name (``en_US-amy-medium.onnx``).

    Accepts a stem (``en_US-amy-medium``), a file name, or a path.
    """
    name = Path(str(voice)).name.strip()
    while name.lower().endswith(".onnx.json"):
        name = name[: -len(".json")]
    if not name.lower().endswith(".onnx"):
        name += ".onnx"
    return name


def voice_stem(voice: str | Path) -> str:
    """File name without ``.onnx`` (``en_US-amy-medium``)."""
    return normalize_voice_name(voice)[: -len(".onnx")]


def voice_language(voice: str | Path) -> str | None:
    """Language code of a voice file/stem (``en_US-amy-medium`` -> ``en``).

    Returns ``None`` when the name does not start with a supported
    language prefix (``<lang>_<REGION>-...``) -- e.g. a custom voice
    dropped into ``voices/`` under an arbitrary name.
    """
    stem = voice_stem(voice)
    prefix = stem.split("-", 1)[0].split("_", 1)[0].lower()
    return prefix if prefix in DEFAULT_VOICES else None


def default_voice_stem(language: str) -> str:
    """Stem of the default voice for a language (``en`` -> ``en_US-lessac-medium``)."""
    return voice_stem(voice_filename(language))


def known_voices(language: str | None = None) -> list[str]:
    """Catalogue voice stems for a language (all languages when ``None``).

    The default voice for each language comes first within its language.
    """
    wanted = language[:2].lower() if language else None
    stems = [
        stem
        for stem, (_remote, lang) in VOICE_CATALOGUE.items()
        if wanted is None or lang == wanted
    ]
    if wanted is None:
        return stems
    default = default_voice_stem(wanted)
    if default in stems:
        stems.remove(default)
        stems.insert(0, default)
    return stems


def discover_voice_files(voices_dir: Path) -> list[Path]:
    """``*.onnx`` voice model files present in ``voices_dir``, sorted.

    Partial downloads are stored as ``<name>.onnx.part`` (so the
    ``*.onnx`` glob already excludes them). A voice counts as downloaded
    (see :func:`voice_is_downloaded`) only when its ``.onnx.json`` config
    is present and valid too.
    """
    if not voices_dir.is_dir():
        return []
    return sorted(p for p in voices_dir.iterdir() if p.is_file() and p.suffix.lower() == ".onnx")


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX
    except OSError:
        return False


def _file_complete(path: Path, *, is_model: bool) -> bool:
    """True if ``path`` looks like a finished download (not a stub/error page)."""
    if not path.is_file() or _is_lfs_pointer(path):
        return False
    size = path.stat().st_size
    if is_model:
        # A tiny file means a previous download grabbed an error page or an
        # LFS pointer (133 bytes); real medium models are tens of MB. An
        # HTTP error page served with status 200 can be larger than 1 KiB,
        # so also reject a leading HTML/XML markup marker.
        if size <= 1024:
            return False
        try:
            with open(path, "rb") as fh:
                head = fh.read(512).lstrip(b"\xef\xbb\xbf \t\r\n").lower()
        except OSError:
            return False
        return not head.startswith((b"<!doctype", b"<html", b"<"))
    if size == 0:
        return False
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return False
    return True


def resolve_voice_file(voices_dir: Path, filename: str) -> Path:
    """Resolve ``voices_dir/filename`` case-insensitively to the real entry."""
    candidate = voices_dir / filename
    target = filename.lower()
    try:
        for path in voices_dir.iterdir():
            if path.is_file() and path.name.lower() == target:
                return path
    except OSError:
        pass
    return candidate


def voice_is_downloaded(voices_dir: Path, voice: str | Path) -> bool:
    """True when both the model and its ``.onnx.json`` config are complete."""
    filename = normalize_voice_name(voice)
    return _file_complete(
        resolve_voice_file(voices_dir, filename), is_model=True
    ) and _file_complete(resolve_voice_file(voices_dir, filename + ".json"), is_model=False)


def voice_filename(language: str) -> str:
    lang = language[:2].lower()
    if lang not in DEFAULT_VOICES:
        lang = "en"
    return DEFAULT_VOICES[lang][1]
