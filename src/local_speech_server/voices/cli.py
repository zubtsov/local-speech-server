"""Command line entrypoint for downloading Piper voices.

wilhelm-kuenstlich-download-voices            # all three defaults
wilhelm-kuenstlich-download-voices --force    # re-download
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from local_speech_server.paths import default_voices_dir
from local_speech_server.voices.catalogue import VOICE_CATALOGUE
from local_speech_server.voices.download import download_voice, download_voices


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="wilhelm-kuenstlich-download-voices",
        description="Download the English, German and Russian Piper voices.",
    )
    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Directory for Piper .onnx voices (default: $WILHELM_VOICES_DIR, "
            "./voices if present, else <repo>/voices)"
        ),
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    parser.add_argument(
        "voices",
        nargs="*",
        metavar="VOICE",
        help=(
            "Specific voice(s) to download by name, e.g. en_US-amy-medium "
            "ru_RU-dmitri-medium (default: the en/de/ru default voices). "
            f"Known voices: {', '.join(VOICE_CATALOGUE)}"
        ),
    )
    args = parser.parse_args(argv)
    voices_dir: Path = args.voices_dir or default_voices_dir()
    try:
        if args.voices:
            paths = [download_voice(voices_dir, name, force=args.force) for name in args.voices]
        else:
            paths = download_voices(voices_dir, force=args.force)
    except Exception as exc:  # network, HTTP, permission -- tell the human
        print(f"ERROR downloading voices into {voices_dir}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"Voices ready in {voices_dir}:")
    for path in paths:
        print(f"  {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
