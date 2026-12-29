"""Piper voice models: one per language (English, German, Russian).

Voices are downloaded from the official rhasspy/piper-voices catalogue
into ``voices/`` next to the project:

    wilhelm-kuenstlich-download-voices            # all three
    wilhelm-kuenstlich-download-voices --force   # re-download

Each voice is an ``.onnx`` model plus a ``.onnx.json`` config. Check the
individual voice licences in the catalogue before commercial use.

Importing this package stays light: catalogue helpers are imported
eagerly, while the downloader/CLI entrypoints are resolved lazily so
speech code can use the catalogue without pulling in urllib/argparse.
"""

from __future__ import annotations

from typing import Any

from local_speech_server.voices.catalogue import (
    DEFAULT_VOICES,
    VOICE_CATALOGUE,
    default_voice_stem,
    discover_voice_files,
    known_voices,
    normalize_voice_name,
    resolve_voice_file,
    voice_filename,
    voice_is_downloaded,
    voice_language,
    voice_stem,
)

__all__ = [
    "DEFAULT_VOICES",
    "VOICE_CATALOGUE",
    "default_voice_stem",
    "discover_voice_files",
    "download_voice",
    "download_voices",
    "known_voices",
    "main",
    "normalize_voice_name",
    "resolve_voice_file",
    "voice_filename",
    "voice_is_downloaded",
    "voice_language",
    "voice_stem",
]


def __getattr__(name: str) -> Any:
    if name in ("download_voice", "download_voices"):
        from local_speech_server.voices import download

        value = getattr(download, name)
    elif name == "main":
        from local_speech_server.voices.cli import main as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
