"""Speech to text with TelegramMessenger/TinyASR (native C API via ctypes).

Loads the prebuilt ``tinyasr.dll`` (compiled from ``dkaraush/tinyasr`` with
``--features c-api``) and downloads quantized INT4 model packs lazily from
``TelegramMessenger/TinyASR`` on Hugging Face:

* ``models/silero_vad.onnx.gz`` — Silero VAD (required by tinyasr & tinylid)
* ``models/tinylid.bin.gz``     — 4-bit Whisper-tiny LID (78 languages, ~4 MB)
* ``models/en-ru-uk.tzf.gz``    — English, Russian, Ukrainian (~33 MB)
* ``models/fr-de.tzf.gz``       — French, German (~32 MB)

``tinyasr`` requires exactly one language code per recognition pass, so
automatic language detection runs ``tinylid_detect`` first across
``en,de,ru`` and routes ``en``/``ru`` to ``en-ru-uk.tzf`` and ``de`` to
``fr-de.tzf``.
"""

from __future__ import annotations

import ctypes
import gzip
import hashlib
import io
import json
import os
import platform
import sys
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_speech_server.core.atomic_io import atomic_open, interprocess_lock

TINYASR_MODEL_ID = "tinyasr"
TINYASR_HF_REPO_ID = "TelegramMessenger/TinyASR"
TINYASR_EXPECTED_VERSION = 10
TINYASR_RELEASE_TAG = "v0.1.0"
TINYASR_WINDOWS_X64_ARCHIVE_URL = (
    f"https://github.com/zubtsov/tinyasr/releases/download/"
    f"{TINYASR_RELEASE_TAG}/tinyasr-{TINYASR_RELEASE_TAG}-windows-x64.zip"
)
TINYASR_WINDOWS_X64_ARCHIVE_SHA256 = (
    "265fa2c319e778bccdef21d22b467206eb5c95c4dc23da6371c4bef91e0f02a3"
)
TINYASR_WINDOWS_X64_DLL_SHA256 = "857b9100f652f3366bca12a05b775b8b01111014a7db851762d64758c26e3359"

#: Aliases accepted on CLI / env / UI for Telegram's TinyASR model.
TINYASR_ALIASES = frozenset(
    {
        "tinyasr",
        "tiny-asr",
        "telegram-tinyasr",
        "telegram/tinyasr",
        "telegrammessenger/tinyasr",
    }
)

#: Maps ISO language codes supported by this app to TinyASR pack stems.
TINYASR_LANG_TO_PACK: dict[str, str] = {
    "en": "en-ru-uk",
    "ru": "en-ru-uk",
    "uk": "en-ru-uk",
    "de": "fr-de",
    "fr": "fr-de",
}

#: Comma-separated candidate list passed to ``tinylid_detect`` on auto-detect.
TINYASR_DETECT_CANDIDATES = "en,de,ru"

#: Default packed asset filenames under ``models/`` in the HF repo.
TINYASR_VAD_FILE = "silero_vad.onnx"
TINYASR_LID_FILE = "tinylid.bin"
TINYASR_REQUIRED_PACKS: tuple[str, ...] = ("en-ru-uk", "fr-de")
_MAX_UNCOMPRESSED_ASSET_BYTES = 512 * 1024 * 1024  # 512 MiB per gzip asset
_MAX_TINYASR_ARCHIVE_BYTES = 64 * 1024 * 1024
_MAX_TINYASR_DLL_BYTES = 128 * 1024 * 1024

_TINYASR_DIR_ENVS = ("LOCAL_SPEECH_TINYASR_DIR", "WILHELM_TINYASR_DIR")
_TINYASR_DLL_ENVS = ("LOCAL_SPEECH_TINYASR_DLL", "WILHELM_TINYASR_DLL")
_TINYASR_REVISION_ENVS = ("LOCAL_SPEECH_TINYASR_REVISION", "WILHELM_TINYASR_REVISION")
_TINYASR_RELEASE_URL_ENV = "LOCAL_SPEECH_TINYASR_RELEASE_URL"
_TINYASR_DIR_ENV = _TINYASR_DIR_ENVS[0]
_TINYASR_DLL_ENV = _TINYASR_DLL_ENVS[0]
_TINYASR_REVISION_ENV = _TINYASR_REVISION_ENVS[0]


def _first_env(names: tuple[str, ...]) -> str:
    for name in names:
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    return ""


@dataclass(frozen=True)
class TinyAsrModelInfo:
    """Metadata for the selectable TinyASR speech-recognition model."""

    name: str
    label: str


TINYASR_MODEL_INFO = TinyAsrModelInfo(
    name=TINYASR_MODEL_ID,
    label="tinyasr \u2014 Telegram TinyASR INT4, CPU-only EN/DE/RU (\u224870 MB)",
)


def is_tinyasr_model(model_name: str | None) -> bool:
    """True if ``model_name`` selects TelegramMessenger/TinyASR."""
    if not model_name:
        return False
    return str(model_name).strip().lower() in TINYASR_ALIASES


def default_tinyasr_dir() -> Path:
    """Directory storing uncompressed TinyASR runtime files (``.tzf``/``.onnx``/``.bin``)."""
    env = _first_env(_TINYASR_DIR_ENVS)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local-speech-server" / "tinyasr"


def default_tinyasr_dll_path() -> Path:
    """Locate the native TinyASR shared library for the current platform.

    Checks ``$LOCAL_SPEECH_TINYASR_DLL`` (or ``$WILHELM_TINYASR_DLL``) first,
    then falls back to ``~/.local-speech-server/tinyasr/<lib>``. On Windows x64,
    :func:`ensure_tinyasr_library` automatically downloads and verifies
    ``tinyasr.dll`` from ``zubtsov/tinyasr`` GitHub Releases on first use.
    """
    env = _first_env(_TINYASR_DLL_ENVS)
    if env:
        return Path(env).expanduser()
    lib_name = (
        "tinyasr.dll"
        if sys.platform == "win32"
        else ("libtinyasr.dylib" if sys.platform == "darwin" else "libtinyasr.so")
    )
    return default_tinyasr_dir() / lib_name


def _is_windows_x64() -> bool:
    return sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64")


def _download_bytes(
    url: str,
    *,
    timeout: float = 60.0,
    max_bytes: int = _MAX_TINYASR_ARCHIVE_BYTES,
) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "local-speech-server/0.1 (tinyasr-downloader)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"download exceeds {max_bytes} byte limit: {url}")
    return data


def ensure_tinyasr_library(
    dll_path: Path | None = None,
    *,
    download_url: str | None = None,
    expected_archive_sha256: str | None = None,
    expected_dll_sha256: str | None = None,
    download_attempts: int = 4,
    download_backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    fetch_bytes: Callable[[str], bytes] | None = None,
) -> Path:
    """Ensure the native TinyASR shared library exists locally, downloading it on Windows x64."""
    explicit_env = bool(_first_env(_TINYASR_DLL_ENVS))
    path = Path(dll_path) if dll_path is not None else default_tinyasr_dll_path()
    if path.is_file() and path.stat().st_size > 0:
        return path

    # Never silently overwrite a missing user-specified explicit DLL override.
    if explicit_env and dll_path is None:
        return path

    custom_url = (download_url or os.environ.get(_TINYASR_RELEASE_URL_ENV) or "").strip()
    if not custom_url and not _is_windows_x64():
        return path

    url = custom_url or TINYASR_WINDOWS_X64_ARCHIVE_URL
    want_archive_sha = (
        expected_archive_sha256
        if expected_archive_sha256 is not None
        else (None if custom_url else TINYASR_WINDOWS_X64_ARCHIVE_SHA256)
    )
    want_dll_sha = (
        expected_dll_sha256
        if expected_dll_sha256 is not None
        else (None if custom_url else TINYASR_WINDOWS_X64_DLL_SHA256)
    )
    fetcher = fetch_bytes or _download_bytes

    with interprocess_lock(path.parent / ".tinyasr.lock", timeout=120.0):
        if path.is_file() and path.stat().st_size > 0:
            return path
        attempts = max(1, download_attempts)
        archive_bytes: bytes | None = None
        for attempt in range(1, attempts + 1):
            try:
                archive_bytes = fetcher(url)
                break
            except Exception as exc:
                if attempt >= attempts:
                    raise RuntimeError(
                        f"Could not download TinyASR binary archive from {url} ({exc})."
                    ) from exc
                delay = min(max(0.0, download_backoff) * 2 ** (attempt - 1), 30.0)
                print(
                    f"[local-speech-server] TinyASR binary download failed ({exc}); "
                    f"retrying in {delay:g}s (attempt {attempt + 1}/{attempts}) ...",
                    file=sys.stderr,
                    flush=True,
                )
                sleep(delay)
        assert archive_bytes is not None
        if len(archive_bytes) > _MAX_TINYASR_ARCHIVE_BYTES:
            raise RuntimeError(
                f"TinyASR archive from {url} exceeds {_MAX_TINYASR_ARCHIVE_BYTES} byte limit."
            )

        if want_archive_sha:
            actual_archive_sha = hashlib.sha256(archive_bytes).hexdigest().lower()
            if actual_archive_sha != want_archive_sha.lower():
                raise RuntimeError(
                    f"TinyASR archive SHA-256 mismatch for {url}: "
                    f"got {actual_archive_sha}, expected {want_archive_sha.lower()}."
                )

        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
            members = {Path(name).name.lower(): name for name in zf.namelist()}
            dll_member = members.get(path.name.lower()) or members.get("tinyasr.dll")
            if not dll_member:
                raise RuntimeError(
                    f"TinyASR archive from {url} did not contain {path.name!r} or 'tinyasr.dll'."
                )
            dll_info = zf.getinfo(dll_member)
            if dll_info.file_size > _MAX_TINYASR_DLL_BYTES:
                raise RuntimeError(
                    f"TinyASR DLL in {url} exceeds {_MAX_TINYASR_DLL_BYTES} byte limit."
                )
            dll_bytes = zf.read(dll_member)
            if want_dll_sha:
                actual_dll_sha = hashlib.sha256(dll_bytes).hexdigest().lower()
                if actual_dll_sha != want_dll_sha.lower():
                    raise RuntimeError(
                        f"tinyasr.dll SHA-256 mismatch: "
                        f"got {actual_dll_sha}, expected {want_dll_sha.lower()}."
                    )
            with atomic_open(path) as out_fh:
                out_fh.write(dll_bytes)
            for meta_name in ("LICENSE", "BUILD_INFO.json"):
                meta_member = members.get(meta_name.lower())
                if meta_member:
                    meta_dest = path.parent / f"tinyasr.{meta_name}"
                    with atomic_open(meta_dest) as meta_fh:
                        meta_fh.write(zf.read(meta_member))
    return path


def _resolve_tinyasr_revision() -> str | None:
    return _first_env(_TINYASR_REVISION_ENVS) or None


def _ensure_gunzipped(
    repo_filename: str,
    dest_path: Path,
    *,
    download_attempts: int = 6,
    download_backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    max_bytes: int = _MAX_UNCOMPRESSED_ASSET_BYTES,
) -> Path:
    """Download ``repo_filename`` from HF and gunzip it atomically to ``dest_path``."""
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path
    from huggingface_hub import hf_hub_download

    attempts = max(1, download_attempts)
    revision = _resolve_tinyasr_revision()
    gz_path: Path | None = None
    for attempt in range(1, attempts + 1):
        try:
            kwargs: dict[str, Any] = {
                "repo_id": TINYASR_HF_REPO_ID,
                "filename": repo_filename,
            }
            if revision is not None:
                kwargs["revision"] = revision
            gz_path = Path(hf_hub_download(**kwargs))
            break
        except Exception as exc:
            if attempt >= attempts:
                raise RuntimeError(
                    f"Could not download {repo_filename!r} from {TINYASR_HF_REPO_ID} ({exc})."
                ) from exc
            delay = min(max(0.0, download_backoff) * 2 ** (attempt - 1), 30.0)
            print(
                f"[wilhelm] TinyASR download of {repo_filename} failed ({exc}); "
                f"retrying in {delay:g}s (attempt {attempt + 1}/{attempts}) ...",
                file=sys.stderr,
                flush=True,
            )
            sleep(delay)
    assert gz_path is not None
    written = 0
    with atomic_open(dest_path) as out_fh, gzip.open(gz_path, "rb") as in_fh:
        while chunk := in_fh.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                raise RuntimeError(
                    f"Refusing {repo_filename!r}: uncompressed data exceeds {max_bytes} bytes"
                )
            out_fh.write(chunk)
    return dest_path


def ensure_tinyasr_models(
    model_dir: Path | None = None,
    *,
    download_attempts: int = 6,
    download_backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Ensure Silero VAD, TinyLID, and the EN/DE/RU packs exist uncompressed."""
    target_dir = Path(model_dir) if model_dir is not None else default_tinyasr_dir()
    assets = [
        (f"models/{TINYASR_VAD_FILE}.gz", target_dir / TINYASR_VAD_FILE),
        (f"models/{TINYASR_LID_FILE}.gz", target_dir / TINYASR_LID_FILE),
        *((f"models/{pack}.tzf.gz", target_dir / f"{pack}.tzf") for pack in TINYASR_REQUIRED_PACKS),
    ]
    # Fast-path when all assets are already unpacked.
    if all(dest.is_file() and dest.stat().st_size > 0 for _repo, dest in assets):
        return target_dir
    with interprocess_lock(target_dir / ".tinyasr.lock", timeout=120.0):
        for repo_file, dest in assets:
            _ensure_gunzipped(
                repo_file,
                dest,
                download_attempts=download_attempts,
                download_backoff=download_backoff,
                sleep=sleep,
            )
    return target_dir


def _bind_tinyasr_c_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Configure ctypes signatures matching ``include/tinyasr.h`` & ``include/tinylid.h``."""
    vp, cp, sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
    u32, i32, flt = ctypes.c_uint32, ctypes.c_int32, ctypes.c_float
    u8p, fltp = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(flt)
    specs = (
        ("tinyasr_version", [], u32),
        ("tinyasr_load_file", [cp, cp, cp, sz], vp),
        ("tinyasr_free", [vp], None),
        ("tinyasr_set_threads", [vp, u32], None),
        ("tinyasr_file_new", [vp, cp, u32, cp, sz], vp),
        ("tinyasr_file_push", [vp, fltp, sz], None),
        ("tinyasr_file_finish", [vp], None),
        ("tinyasr_file_lang", [vp], cp),
        ("tinyasr_file_next", [vp], cp),
        ("tinyasr_file_free", [vp], None),
        ("tinylid_load", [u8p, sz], vp),
        ("tinylid_free", [vp], None),
        ("tinylid_set_threads", [vp, u32], None),
        ("tinylid_set_vad", [vp, u8p, sz], i32),
        ("tinylid_detect", [vp, fltp, sz, cp, cp, sz, fltp], i32),
    )
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def load_tinyasr_library(
    dll_path: Path | None = None,
    *,
    auto_download: bool = True,
) -> ctypes.CDLL:
    """Load and verify the native TinyASR shared library."""
    path = Path(dll_path) if dll_path is not None else default_tinyasr_dll_path()
    if not path.is_file() and auto_download and dll_path is None:
        path = ensure_tinyasr_library(None)
    if not path.is_file():
        raise FileNotFoundError(
            f"TinyASR native library not found at {path}. "
            "TinyASR (dkaraush/tinyasr, Apache-2.0) prebuilt binaries (Windows, macOS, Linux) are "
            "published at https://github.com/zubtsov/tinyasr/releases: "
            f"set {_TINYASR_DLL_ENV} (or place the compiled library at {path}), "
            "or select a faster-whisper model (e.g. 'small' or 'large-v3-turbo')."
        )
    lib = _bind_tinyasr_c_api(ctypes.CDLL(str(path)))
    version = int(lib.tinyasr_version())
    if version != TINYASR_EXPECTED_VERSION:
        raise RuntimeError(
            f"TinyASR library {path} reports API version {version}, "
            f"expected {TINYASR_EXPECTED_VERSION}."
        )
    return lib


def _join_tinyasr_words(pieces: list[dict[str, Any]]) -> str:
    """Join word entries emitted by ``tinyasr_file_next`` into plain text."""
    parts: list[str] = []
    for word in pieces:
        token = str(word.get("text") or "")
        if not token:
            continue
        join = bool(word.get("join"))
        if not parts or join or token.startswith("\n") or parts[-1].endswith("\n"):
            parts.append(token)
        else:
            parts.append(" " + token)
    return "".join(parts).strip()


def _normalize_tinyasr_lang(language: str | None) -> str | None:
    """Normalize an explicit language hint to a TinyASR code, or ``None`` for auto."""
    if not language:
        return None
    raw = str(language).strip().lower().replace("_", "-")
    if not raw or raw == "auto":
        return None
    base = raw.split("-", 1)[0]
    if base in TINYASR_LANG_TO_PACK:
        return base
    raise ValueError(
        f"TinyASR EN/DE/RU packs do not support language {language!r}; "
        f"supported: {', '.join(sorted(TINYASR_LANG_TO_PACK))}."
    )


class TinyAsrRuntime:
    """Manages loaded ``tinyasr_models`` (en-ru-uk, fr-de) and ``TinylidModel``."""

    def __init__(
        self,
        model_dir: Path | None = None,
        dll_path: Path | None = None,
        *,
        threads: int | None = None,
        beam: int = 0,
        download_attempts: int = 6,
        download_backoff: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else default_tinyasr_dir()
        self._explicit_dll_path = dll_path is not None or bool(_first_env(_TINYASR_DLL_ENVS))
        self.dll_path = Path(dll_path) if dll_path is not None else default_tinyasr_dll_path()
        self.threads = max(1, int(threads if threads is not None else min(4, os.cpu_count() or 1)))
        self.beam = max(0, int(beam))
        self.download_attempts = download_attempts
        self.download_backoff = download_backoff
        self._sleep = sleep
        self._lib: ctypes.CDLL | None = None
        self._models: dict[str, int] = {}
        self._lid: int | None = None
        self._lock = threading.Lock()
        self._closed = False

    def _is_loaded_locked(self) -> bool:
        return bool(self._lid) and all(pack in self._models for pack in TINYASR_REQUIRED_PACKS)

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._is_loaded_locked()

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("TinyAsrRuntime is closed.")
            if self._is_loaded_locked():
                return
        model_dir = ensure_tinyasr_models(
            self.model_dir,
            download_attempts=self.download_attempts,
            download_backoff=self.download_backoff,
            sleep=self._sleep,
        )
        if not self._explicit_dll_path and not self.dll_path.is_file():
            ensure_tinyasr_library(
                self.dll_path,
                download_attempts=self.download_attempts,
                download_backoff=self.download_backoff,
                sleep=self._sleep,
            )
        vad_path = model_dir / TINYASR_VAD_FILE
        lid_path = model_dir / TINYASR_LID_FILE
        with self._lock:
            if self._closed:
                raise RuntimeError("TinyAsrRuntime is closed.")
            if self._lib is None:
                self._lib = load_tinyasr_library(self.dll_path, auto_download=False)
            lib = self._lib
            vad_bytes = vad_path.read_bytes()
            if not self._lid:
                lid_bytes = lid_path.read_bytes()
                lid_buf = (ctypes.c_uint8 * len(lid_bytes)).from_buffer_copy(lid_bytes)
                lid = lib.tinylid_load(lid_buf, len(lid_bytes))
                if not lid:
                    raise RuntimeError(f"tinylid_load failed for {lid_path}.")
                vad_buf = (ctypes.c_uint8 * len(vad_bytes)).from_buffer_copy(vad_bytes)
                if lib.tinylid_set_vad(lid, vad_buf, len(vad_bytes)) != 0:
                    lib.tinylid_free(lid)
                    raise RuntimeError(f"tinylid_set_vad failed for {vad_path}.")
                lib.tinylid_set_threads(lid, self.threads)
                self._lid = int(lid)
            for pack in TINYASR_REQUIRED_PACKS:
                if pack in self._models:
                    continue
                pack_path = model_dir / f"{pack}.tzf"
                err = ctypes.create_string_buffer(512)
                handle = lib.tinyasr_load_file(
                    str(pack_path).encode("utf-8"),
                    str(vad_path).encode("utf-8"),
                    err,
                    len(err),
                )
                if not handle:
                    reason = err.value.decode("utf-8", errors="replace") or "unknown error"
                    raise RuntimeError(f"tinyasr_load_file failed for {pack_path}: {reason}")
                lib.tinyasr_set_threads(handle, self.threads)
                self._models[pack] = int(handle)

    def detect_language(
        self, pcm: Any, candidates: str = TINYASR_DETECT_CANDIDATES
    ) -> tuple[str | None, float]:
        """Detect spoken language among comma-separated ``candidates``."""
        self.ensure_loaded()
        assert self._lib is not None and self._lid
        if len(pcm) == 0:
            return None, 0.0
        pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        lang_buf = ctypes.create_string_buffer(32)
        prob = ctypes.c_float(0.0)
        rc = int(
            self._lib.tinylid_detect(
                ctypes.c_void_p(self._lid),
                pcm_ptr,
                len(pcm),
                candidates.encode("utf-8"),
                lang_buf,
                len(lang_buf),
                ctypes.byref(prob),
            )
        )
        if rc == 1:
            return lang_buf.value.decode("utf-8", errors="replace"), float(prob.value)
        if rc == 0:
            return None, 0.0
        raise RuntimeError(f"tinylid_detect failed with code {rc}.")

    def transcribe_pcm(
        self,
        pcm: Any,
        *,
        language: str | None = None,
    ) -> tuple[str, str, float]:
        """Transcribe 16 kHz mono float32 PCM samples -> ``(text, language, prob)``."""
        import numpy as np

        audio = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return "", "", 0.0
        self.ensure_loaded()
        assert self._lib is not None

        explicit = _normalize_tinyasr_lang(language)
        if explicit is not None:
            lang = explicit
            prob = 1.0
        else:
            detected, prob = self.detect_language(audio)
            if not detected:
                return "", "", 0.0
            lang = detected.split("-", 1)[0].lower()

        pack = TINYASR_LANG_TO_PACK.get(lang)
        if pack is None:
            raise ValueError(f"No TinyASR model pack loaded for language {lang!r}.")
        model_handle = self._models[pack]
        lib = self._lib
        err = ctypes.create_string_buffer(512)
        file_handle = lib.tinyasr_file_new(
            ctypes.c_void_p(model_handle),
            lang.encode("utf-8"),
            self.beam,
            err,
            len(err),
        )
        if not file_handle:
            reason = err.value.decode("utf-8", errors="replace") or "unknown error"
            raise RuntimeError(f"tinyasr_file_new failed for language {lang!r}: {reason}")
        try:
            pcm_ptr = audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            lib.tinyasr_file_push(file_handle, pcm_ptr, audio.size)
            lib.tinyasr_file_finish(file_handle)
            words: list[dict[str, Any]] = []
            while True:
                raw = lib.tinyasr_file_next(file_handle)
                if not raw:
                    break
                piece = json.loads(raw.decode("utf-8", errors="replace"))
                if isinstance(piece, list):
                    words.extend(item for item in piece if isinstance(item, dict))
            resolved_lang_ptr = lib.tinyasr_file_lang(file_handle)
            resolved_lang = (
                resolved_lang_ptr.decode("utf-8", errors="replace") if resolved_lang_ptr else lang
            )
        finally:
            lib.tinyasr_file_free(file_handle)
        return _join_tinyasr_words(words), resolved_lang, prob

    def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None,
    ) -> tuple[str, str, float]:
        """Decode ``audio_path`` to 16 kHz mono float32 and transcribe it."""
        from local_speech_server.speech.whisper import _decode_audio_lenient

        audio = _decode_audio_lenient(audio_path, sampling_rate=16000)
        return self.transcribe_pcm(audio, language=language)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            lib = self._lib
            if lib is not None:
                for handle in self._models.values():
                    lib.tinyasr_free(ctypes.c_void_p(handle))
                if self._lid:
                    lib.tinylid_free(ctypes.c_void_p(self._lid))
            self._models.clear()
            self._lid = None

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass
