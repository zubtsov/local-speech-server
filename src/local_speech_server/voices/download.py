"""Download Piper voice models from the rhasspy/piper-voices catalogue.

Each voice is an ``.onnx`` model plus a ``.onnx.json`` config. Check the
individual voice licences in the catalogue before commercial use.
"""

from __future__ import annotations

import http.client
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from local_speech_server import __version__
from local_speech_server.core.atomic_io import interprocess_lock
from local_speech_server.voices.catalogue import (
    DEFAULT_VOICES,
    VOICE_CATALOGUE,
    _file_complete,
    _is_lfs_pointer,
    normalize_voice_name,
    resolve_voice_file,
    voice_language,
    voice_stem,
)

# ``/resolve/`` (not ``/raw/``): the .onnx models are Git-LFS files, and the
# raw endpoint serves the 133-byte LFS *pointer* text instead of the model
# bytes. ``/resolve/`` redirects to the CDN copy of the actual file. The
# repo is public, so no Hugging Face login/token is needed.
_CATALOGUE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


class _TransientDownloadError(Exception):
    """Body ended early / did not match the declared length; retry+resume."""


class _LfsPointerError(ValueError):
    """Server handed back an LFS pointer instead of the file (wrong URL)."""


class _InvalidDownloadError(RuntimeError):
    """Downloaded body failed validation (e.g. an HTML error page)."""


#: Exceptions worth retrying: dropped/reset connections (e.g. Windows
#: ``WinError 10054`` arrives as ConnectionResetError / URLError), timeouts
#: and truncated bodies. A flaky network or CDN reset should not leave a
#: half-written model behind -- see ``_download``.
_TRANSIENT_ERRORS = (
    urllib.error.URLError,
    ConnectionError,
    TimeoutError,
    http.client.HTTPException,
    ssl.SSLError,
)

_RETRYABLE_HTTP_STATUS = frozenset({408, 409, 425, 429})

_MAX_MODEL_BYTES = 512 * 1024 * 1024  # 512 MiB
_MAX_CONFIG_BYTES = 10 * 1024 * 1024  # 10 MiB


def _response_header(response: Any, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    if hasattr(headers, "get") and (value := headers.get(name)) is not None:
        return value
    if not hasattr(headers, "items"):
        return None
    wanted = name.lower()
    return next((val for key, val in headers.items() if str(key).lower() == wanted), None)


def _header_int(response: Any, name: str) -> int | None:
    raw = _response_header(response, name)
    try:
        return int(raw) if raw is not None else None
    except TypeError, ValueError:
        return None


_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.IGNORECASE)


def _content_range(response: Any) -> tuple[int | None, int | None]:
    """Parse ``Content-Range: bytes <start>-<end>/<total>``.

    Returns ``(start, total)``; start is None for unsatisfied forms like
    ``bytes */1234`` or unparseable headers. total is None when unknown.
    """
    raw = _response_header(response, "Content-Range")
    if not raw or "/" not in raw:
        return None, None
    total_text = raw.rsplit("/", 1)[-1].strip()
    total = int(total_text) if total_text.isdigit() else None
    match = _CONTENT_RANGE_RE.search(raw)
    if match:
        return int(match.group(1)), total
    return None, total


def _download_once(
    url: str,
    part: Path,
    timeout: float,
    *,
    max_bytes: int | None = None,
) -> None:
    """Fetch ``url`` into ``part``, resuming from its current size if any.

    Raises _TransientDownloadError for a truncated body and urllib errors
    for network/HTTP failures; the caller decides what is retryable.
    ``part`` is left in place on failure so the next attempt can resume.
    """
    existing = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": f"wilhelm-kuenstlich/{__version__}"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response_ctx = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            if exc.code == 416 and existing:  # Range unsatisfiable: file complete?
                total = _content_range(exc)[1]
                if total is not None and total == existing:
                    return
                part.unlink(missing_ok=True)  # stale partial: start over
                raise _TransientDownloadError(
                    f"server cannot resume at byte {existing} for {url}; restarting"
                ) from exc
            raise
        finally:
            close = getattr(exc, "close", None)
            if close is not None:
                close()
    with response_ctx as response:
        status = getattr(response, "status", None)
        if status is None and hasattr(response, "getcode"):
            status = response.getcode()
        # Append only if the server honoured Range (206); a 200 means it
        # ignored Range and is sending the whole file, so truncate.
        append = bool(existing) and status == 206
        range_start: int | None = None
        range_total: int | None = None
        if status == 206:
            range_start, range_total = _content_range(response)
            if append and range_start != existing:
                part.unlink(missing_ok=True)
                reason = (
                    "missing Content-Range"
                    if range_start is None
                    else f"resumed at byte {range_start}, expected {existing}"
                )
                raise _TransientDownloadError(f"server {reason} for {url}; restarting from byte 0")
        start = existing if append else 0
        content_length = _header_int(response, "Content-Length")
        expected: int | None
        if range_total is not None:
            expected = range_total
        elif content_length is not None:
            expected = start + content_length
        else:
            expected = None

        def _reject_oversize() -> None:
            part.unlink(missing_ok=True)
            raise _InvalidDownloadError(
                f"download from {url} exceeded maximum allowed size ({max_bytes} bytes)"
            )

        if max_bytes is not None and expected is not None and expected > max_bytes:
            _reject_oversize()
        written = 0
        exceeded = False
        with open(part, "ab" if append else "wb") as out:
            while chunk := response.read(1024 * 256):
                written += len(chunk)
                if max_bytes is not None and start + written > max_bytes:
                    exceeded = True
                    break
                out.write(chunk)
        if exceeded:
            _reject_oversize()
        actual = start + written
        if expected is not None and actual != expected:
            raise _TransientDownloadError(
                f"truncated download from {url}: got {actual} of {expected} bytes"
            )


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRYABLE_HTTP_STATUS or exc.code >= 500
    return isinstance(exc, (*_TRANSIENT_ERRORS, _TransientDownloadError))


def _download(
    url: str,
    destiny: Path,
    *,
    attempts: int = 8,
    timeout: float = 60,
    backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    restart: bool = False,
    validator: Callable[[Path], bool] | None = None,
) -> None:
    """Download ``url`` to ``destiny`` atomically, with retries + resume.

    Bytes land in ``<destiny>.part`` and are replaced into place only once
    complete and valid, so a dropped connection (e.g. WinError 10054) never
    leaves a corrupt model at ``destiny``. Transient failures retry with
    exponential backoff (capped at 30s), resuming via HTTP Range where
    possible; a mismatched or missing Content-Range restarts from byte 0
    instead of appending corrupt bytes. ``restart=True`` discards any
    pre-existing partial (``--force``). ``validator`` lets callers reject
    downloaded error pages before publishing. ``_LfsPointerError`` and
    ``_InvalidDownloadError`` are non-retryable: the server returned a
    complete but wrong body.
    """
    destiny.parent.mkdir(parents=True, exist_ok=True)
    part = destiny.with_suffix(destiny.suffix + ".part")
    if restart:
        part.unlink(missing_ok=True)
    attempts = max(1, attempts)
    max_bytes = _MAX_CONFIG_BYTES if destiny.name.endswith(".json") else _MAX_MODEL_BYTES
    for attempt in range(1, attempts + 1):
        try:
            _download_once(url, part, timeout, max_bytes=max_bytes)
            if _is_lfs_pointer(part):
                part.unlink(missing_ok=True)
                raise _LfsPointerError(
                    f"server returned a Git LFS pointer instead of the file for {url}. "
                    "The catalogue URL must use /resolve/ (not /raw/) so the "
                    "actual model bytes are served."
                )
            size = part.stat().st_size if part.is_file() else 0
            if size == 0:
                part.unlink(missing_ok=True)
                raise _TransientDownloadError(f"empty download from {url}")
            if validator is not None and not validator(part):
                part.unlink(missing_ok=True)
                raise _InvalidDownloadError(
                    f"downloaded {url} failed validation ({size} bytes); not published"
                )
        except Exception as exc:
            if attempt >= attempts or not _is_retryable(exc):
                raise
            delay = min(backoff * 2 ** (attempt - 1), 30.0)
            print(
                f"  download failed ({exc}); retrying in {delay:g}s "
                f"(attempt {attempt + 1}/{attempts}) ..."
            )
            sleep(delay)
            continue
        part.replace(destiny)
        return


def _voice_file_url(remote_dir: str, filename: str, suffix: str = "") -> str:
    """Resolve a catalogue remote location (relative path or full base URL)."""
    if remote_dir.startswith(("https://", "http://")):
        return f"{remote_dir.rstrip('/')}/{filename}{suffix}"
    return f"{_CATALOGUE}/{remote_dir}/{filename}{suffix}"


def _download_voice_files(
    voices_dir: Path,
    remote_dir: str,
    filename: str,
    *,
    force: bool = False,
    attempts: int = 8,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Download one voice (model + config); returns failure descriptions.

    Each file is checked independently, so a rerun after a failure only
    fetches what is actually missing instead of re-downloading a good
    63 MB model because its small config failed.
    """
    lang = voice_language(filename) or "?"
    if not force and all(
        _file_complete(resolve_voice_file(voices_dir, filename + suffix), is_model=not suffix)
        for suffix in ("", ".json")
    ):
        for suffix in ("", ".json"):
            print(f"[{lang}] already present: {resolve_voice_file(voices_dir, filename + suffix)}")
        return []
    failures: list[str] = []
    with interprocess_lock(voices_dir / ".voices.lock", timeout=120.0):
        for suffix in ("", ".json"):
            name = filename + suffix
            is_model = not suffix
            destiny = resolve_voice_file(voices_dir, name)
            if not force and _file_complete(destiny, is_model=is_model):
                print(f"[{lang}] already present: {destiny}")
                continue
            url = _voice_file_url(remote_dir, filename, suffix)
            print(f"[{lang}] downloading {url} ...")
            try:
                _download(
                    url,
                    destiny,
                    attempts=attempts,
                    sleep=sleep,
                    restart=force,
                    validator=lambda path, is_model=is_model: _file_complete(
                        path, is_model=is_model
                    ),
                )
            except Exception as exc:
                failures.append(f"{url}: {exc}")
                print(f"[{lang}] FAILED {url}: {exc}", file=sys.stderr)
    return failures


def _raise_download_failures(
    failures: list[str], voices_dir: Path, *, stem: str | None = None
) -> None:
    if not failures:
        return
    subject = f" for {stem}" if stem else ""
    raise RuntimeError(
        f"failed to download {len(failures)} voice file(s){subject} into {voices_dir}: "
        + "; ".join(failures)
        + ". Re-run to resume -- already-downloaded files are kept."
    )


def download_voice(
    voices_dir: Path,
    voice: str | Path,
    *,
    force: bool = False,
    attempts: int = 8,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download one catalogue voice by stem/file name; returns its model path."""
    filename = normalize_voice_name(voice)
    stem = voice_stem(filename)
    entry = VOICE_CATALOGUE.get(stem)
    if entry is None:
        for known_stem, known_entry in VOICE_CATALOGUE.items():
            if known_stem.lower() == stem.lower():
                stem = known_stem
                filename = f"{known_stem}.onnx"
                entry = known_entry
                break
    if entry is None:
        raise ValueError(
            f"unknown voice {stem!r}: not in the Piper catalogue, so it cannot "
            f"be downloaded. Known voices: {', '.join(VOICE_CATALOGUE)}. "
            "A custom voice file already in voices/ needs no download."
        )
    remote_dir, _lang = entry
    failures = _download_voice_files(
        voices_dir, remote_dir, filename, force=force, attempts=attempts, sleep=sleep
    )
    _raise_download_failures(failures, voices_dir, stem=stem)
    return resolve_voice_file(voices_dir, filename)


def download_voices(
    voices_dir: Path,
    force: bool = False,
    *,
    attempts: int = 8,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Path]:
    """Download any missing default voice files; returns the model paths present."""
    results: list[Path] = []
    failures: list[str] = []
    for remote_dir, filename in DEFAULT_VOICES.values():
        failures.extend(
            _download_voice_files(
                voices_dir,
                remote_dir,
                filename,
                force=force,
                attempts=attempts,
                sleep=sleep,
            )
        )
        results.append(resolve_voice_file(voices_dir, filename))
    _raise_download_failures(failures, voices_dir)
    return results
