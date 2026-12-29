"""Atomic file writes and cross-process advisory file locking.

Consolidates temp-file staging + ``os.replace`` + cleanup across the
codebase, and provides a stdlib-only cross-process file lock (``msvcrt``
on Windows, ``fcntl`` on POSIX) for shared model/reference caches.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO


@contextmanager
def atomic_open(path: str | Path) -> Iterator[BinaryIO]:
    """Open a sibling temp file for binary writing and ``os.replace`` on success."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            yield handle
            handle.flush()
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if fd != -1:
            os.close(fd)
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write ``data`` to ``path`` via a sibling temp file + ``os.replace``."""
    dest = Path(path)
    with atomic_open(dest) as handle:
        handle.write(data)
    return dest


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to ``path``."""
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write formatted JSON to ``path``."""
    rendered = json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=True) + "\n"
    return atomic_write_text(path, rendered)


def _set_file_lock(fd: int, *, lock: bool) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK if lock else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, (fcntl.LOCK_EX | fcntl.LOCK_NB) if lock else fcntl.LOCK_UN)


@contextmanager
def interprocess_lock(
    lock_path: str | Path,
    *,
    timeout: float = 30.0,
    poll_interval: float = 0.05,
) -> Iterator[None]:
    """Acquire an advisory cross-process file lock on ``lock_path``.

    Safe across multiple bot instances sharing model caches or cloning
    manifests on Windows (``msvcrt.locking``) and POSIX (``fcntl.flock``).
    """
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, timeout)
    with path.open("a+b") as handle:
        # Ensure at least 1 byte exists for Windows msvcrt byte-range lock.
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        acquired = False
        try:
            while True:
                try:
                    handle.seek(0)
                    _set_file_lock(handle.fileno(), lock=True)
                    acquired = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting for cross-process lock {path} after {timeout:g}s"
                        ) from None
                    time.sleep(poll_interval)
            yield
        finally:
            if acquired:
                try:
                    handle.seek(0)
                    _set_file_lock(handle.fileno(), lock=False)
                except OSError:
                    pass
