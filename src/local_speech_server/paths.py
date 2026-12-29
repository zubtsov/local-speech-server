"""Loopback host checks and default voices directory resolution."""

from __future__ import annotations

import os
from pathlib import Path

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` is a loopback interface."""
    normalized = str(host or "").strip().lower()
    if normalized in LOOPBACK_HOSTS:
        return True
    return normalized.startswith("127.")


def default_voices_dir() -> Path:
    """Locate the Piper voices / NeuTTS reference directory.

    Order: ``$LOCAL_SPEECH_VOICES_DIR``, ``$WILHELM_VOICES_DIR``,
    ``./voices``, then ``~/.local-speech-server/voices``.
    """
    for var in ("LOCAL_SPEECH_VOICES_DIR", "WILHELM_VOICES_DIR"):
        raw = (os.environ.get(var) or "").strip()
        if raw:
            return Path(raw).expanduser()
    cwd_voices = Path.cwd() / "voices"
    if cwd_voices.is_dir():
        return cwd_voices
    return Path.home() / ".local-speech-server" / "voices"
