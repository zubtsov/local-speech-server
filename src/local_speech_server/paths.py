"""Loopback host checks and default voices directory resolution."""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` is a loopback interface or loopback IP literal."""
    normalized = str(host or "").strip().lower()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if normalized in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def host_header_allowed(
    host_header: str | None,
    *,
    allowed_hosts: Iterable[str] = (),
    allow_single_label: bool = True,
) -> bool:
    """Validate Host against loopback/IP literals, optional local names, or explicit allowlist."""
    raw = str(host_header or "").strip().lower()
    if not raw:
        return False
    try:
        parsed = urlsplit(f"http://{raw}")
    except ValueError:
        return False
    if (
        parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        return False
    host = (parsed.hostname or "").rstrip(".")
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    if allow_single_label and "." not in host:
        # Single-label names (Docker service names, local hosts) are not public DNS names.
        return True
    wanted = {str(item or "").strip().lower().strip("[]").rstrip(".") for item in allowed_hosts}
    return host in wanted


def default_voices_dir() -> Path:
    """Locate the Piper voices directory.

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
