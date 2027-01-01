"""Speech to text with faster-whisper: lazy load, CUDA with CPU fallback."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_speech_server.speech.tinyasr import (
    TINYASR_MODEL_ID,
    TinyAsrRuntime,
    is_tinyasr_model,
)


def _canonical_model_name(model_name: str) -> str:
    name = (model_name or "").strip() or model_name
    return TINYASR_MODEL_ID if is_tinyasr_model(name) else name


@dataclass(frozen=True)
class WhisperModelInfo:
    """One selectable faster-whisper model (name passed to WhisperModel)."""

    name: str
    label: str


#: faster-whisper models offered in the UI. ``large-v3-turbo`` keeps
#: near large-v3 quality at a fraction of the cost; ``large-v3`` is the
#: most accurate multilingual model; smaller ones trade accuracy for
#: speed/size and are friendlier on CPU. Any other Hugging Face model id
#: can still be passed with ``--stt-model`` -- the UI then lists it as a
#: custom entry so it stays selectable.
WHISPER_MODELS: tuple[WhisperModelInfo, ...] = (
    WhisperModelInfo("tiny", "tiny \u2014 fastest, least accurate (\u224875 MB)"),
    WhisperModelInfo("base", "base \u2014 fast (\u2248140 MB)"),
    WhisperModelInfo("small", "small \u2014 good balance, CPU-friendly (\u2248480 MB)"),
    WhisperModelInfo("medium", "medium \u2014 accurate (\u22481.5 GB)"),
    WhisperModelInfo("large-v3", "large-v3 \u2014 most accurate, multilingual (\u22483 GB)"),
    WhisperModelInfo(
        "large-v3-turbo",
        "large-v3-turbo \u2014 near large-v3 quality, faster (\u22481.6 GB)",
    ),
)


def whisper_model_names() -> list[str]:
    """Names of the Whisper models offered in the UI, best default handling aside."""
    return [info.name for info in WHISPER_MODELS]


@dataclass
class Transcription:
    text: str
    language: str  # detected (or forced) language code, e.g. "de"
    probability: float


# Handles/paths kept for the process lifetime: see
# _register_windows_cuda_dlls (the registration must outlive the call).
# Entries are (directory, handle) pairs so repeated model loads do not
# register the same DLL directory (and leak its handle) again.
_CUDA_DLL_DIRECTORY_HANDLES: list[tuple[str, object]] = []
_PRELOADED_CUDA_DLLS: set[str] = set()


def _cpu_compute_type(compute_type: str | None) -> str:
    """Map a compute type to a CPU-supported one for CPU fallback."""
    if not compute_type:
        return "int8"
    value = str(compute_type).strip().lower()
    # CTranslate2 CPU supports float32/int8/int8_float32; CUDA-oriented
    # half/bf16 types fail on CPUs without efficient FP16 support.
    if value in ("float16", "int8_float16", "bfloat16", "int8_bfloat16", "int16"):
        return "int8"
    return value


def _register_windows_cuda_dlls() -> None:
    """Make the pip-provided CUDA 12 DLLs loadable on Windows.

    faster-whisper needs cuBLAS/cuDNN; the NVIDIA driver alone does not
    ship them. They arrive with the ``nvidia-*-cu12`` wheels (declared
    as win32-only dependencies). No-op elsewhere / when the packages
    are absent (CPU fallback then applies).

    Registering the ``bin`` dirs via ``os.add_dll_directory`` alone is
    NOT enough, and was observed failing on a real host with
    "Library cublas64_12.dll is not found or cannot be loaded":
    CTranslate2 loads cuBLAS by bare name with ``LoadLibraryA`` (after
    pointing ``SetDllDirectory`` at ``$CUDA_PATH\\bin`` when that env
    var is set), which need not consult ``add_dll_directory`` dirs
    the way Python's own extension/ctypes loading does. So also:

    * prepend the ``bin`` dirs to ``PATH`` (searched by bare-name
      loads, e.g. cuDNN loading its component DLLs), and
    * preload every DLL by full path via ``ctypes.CDLL`` before
      faster-whisper/ctranslate2 is imported -- once a DLL is loaded,
      a later bare-name ``LoadLibrary`` of it returns the already
      loaded module instead of searching the filesystem.
    """
    if sys.platform != "win32":
        return
    import ctypes
    import site

    site_dirs = site.getsitepackages()
    # When a CUDA build of PyTorch is installed in the same venv, its
    # torch\lib\cudnn*_9.dll collides with nvidia-cudnn-cu12's DLLs (same
    # filenames, different CUDA/minor version). Preloading nvidia-cudnn-cu12
    # first breaks `import torch` with WinError 127 on cudnn_cnn64_9.dll.
    # Import torch first so its cuDNN 9 suite binds cleanly, and skip
    # preloading nvidia/cudnn/bin (Whisper/CTranslate2 reuses the already
    # loaded cudnn64_9.dll while still getting cublas64_12.dll below).
    torch_owns_cudnn = False
    if any((Path(base) / "torch" / "lib" / "cudnn64_9.dll").is_file() for base in site_dirs):
        try:
            import torch  # noqa: F401
        except Exception:
            pass
        else:
            torch_owns_cudnn = True

    dll_subdirs = [Path("nvidia") / "cublas" / "bin"]
    if not torch_owns_cudnn:
        dll_subdirs.append(Path("nvidia") / "cudnn" / "bin")
    dll_subdirs.append(Path("nvidia") / "cuda_runtime" / "bin")

    dll_dirs: list[Path] = []
    for base in site_dirs:
        for sub in dll_subdirs:
            dll_dir = Path(base) / sub
            if dll_dir.is_dir() and dll_dir not in dll_dirs:
                dll_dirs.append(dll_dir)
                key = str(dll_dir)
                if not any(
                    registered == key for registered, _handle in _CUDA_DLL_DIRECTORY_HANDLES
                ):
                    try:
                        handle = os.add_dll_directory(key)
                    except OSError:
                        pass
                    else:
                        _CUDA_DLL_DIRECTORY_HANDLES.append((key, handle))
    if not dll_dirs:
        return

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    missing = [str(d) for d in dll_dirs if str(d) not in path_entries]
    if missing:
        prefix = os.pathsep.join(missing)
        os.environ["PATH"] = prefix + (
            os.pathsep + os.environ["PATH"] if os.environ.get("PATH") else ""
        )

    pending: list[Path] = []
    for dll_dir in dll_dirs:
        for dll in sorted(dll_dir.glob("*.dll")):
            if str(dll) not in _PRELOADED_CUDA_DLLS:
                pending.append(dll)
    # Two passes: a DLL whose dependencies are neighbours in the same
    # bin dir may fail first if they have not been loaded yet.
    for attempt in (1, 2):
        failed: list[Path] = []
        for dll in pending:
            try:
                _PRELOADED_CUDA_DLLS.add(str(dll))
                ctypes.CDLL(str(dll))
            except OSError as exc:
                _PRELOADED_CUDA_DLLS.discard(str(dll))
                failed.append(dll)
                if attempt == 2 and dll.name in (
                    "cublas64_12.dll",
                    "cudnn64_9.dll",
                ):
                    print(
                        f"[wilhelm] WARNING: could not preload {dll} "
                        f"({exc}); CUDA transcription may fall back to CPU.",
                        file=sys.stderr,
                        flush=True,
                    )
        pending = failed
        if not pending:
            break


# Substrings (lowercase) identifying a failed audio decode inside
# faster-whisper's PyAV pipeline rather than a CUDA/CTranslate2 problem.
# PyAV raises av.error.ArgumentError -- a ValueError, not the
# InvalidDataError faster-whisper ignores -- when FFmpeg's
# avcodec_send_packet() rejects a packet as invalid (e.g. a truncated
# browser recording), so retrying the same file on CPU can never help.
_AUDIO_DECODE_ERROR_MARKERS = (
    "avcodec_send_packet",
    "avcodec_receive_frame",
    "avcodec_send_frame",
    "avcodec_receive_packet",
    "invalid data found when processing input",
    "could not find codec parameters",
)

#: Maximum decoded audio duration accepted by the STT decoders.
MAX_DECODED_AUDIO_SECONDS = 120


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    err: BaseException | None = exc
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        yield err
        err = err.__cause__ if err.__cause__ is not None else err.__context__


def _is_audio_decode_error(exc: BaseException) -> bool:
    """True if ``exc`` (or anything it wraps) is a PyAV/FFmpeg audio decode failure."""
    for err in _iter_exception_chain(exc):
        err_type = type(err)
        if err_type.__module__.split(".", 1)[0] == "av":
            return True
        text = f"{err_type.__name__}: {err}".lower()
        if any(marker in text for marker in _AUDIO_DECODE_ERROR_MARKERS):
            return True
    return False


def _decode_audio_ffmpeg(audio_path: str | Path, sampling_rate: int = 16000) -> Any:
    """Decode audio to 16 kHz mono float32 via the ``ffmpeg`` CLI."""
    import shutil
    import subprocess

    import numpy as np

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("ffmpeg executable not found")
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-err_detect",
        "ignore_err",
        "-i",
        str(audio_path),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(int(sampling_rate)),
        "-t",
        str(MAX_DECODED_AUDIO_SECONDS + 1),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"ffmpeg timed out decoding {audio_path!s}") from exc
    max_bytes = MAX_DECODED_AUDIO_SECONDS * int(sampling_rate) * 4
    if len(proc.stdout) > max_bytes:
        raise ValueError(f"audio exceeds {MAX_DECODED_AUDIO_SECONDS} second limit: {audio_path!s}")
    if proc.returncode != 0 and not proc.stdout:
        raise ValueError(f"ffmpeg could not decode {audio_path!s}: exit {proc.returncode}")
    usable = len(proc.stdout) - (len(proc.stdout) % 4)
    if usable <= 0:
        raise ValueError(f"could not decode any audio from {audio_path!s}")
    return np.frombuffer(proc.stdout[:usable], dtype="<f4").copy()


def _decode_audio_wav(audio_path: str | Path, sampling_rate: int = 16000) -> Any:
    """Decode uncompressed PCM WAV to mono float32 using stdlib ``wave``."""
    import wave

    import numpy as np

    with wave.open(str(audio_path), "rb") as wav:
        channels = wav.getnchannels()
        sampwidth = wav.getsampwidth()
        rate = wav.getframerate()
        frame_count = wav.getnframes()
        if channels <= 0 or rate <= 0 or frame_count <= 0:
            raise ValueError(f"could not decode any audio from {audio_path!s}")
        if frame_count / rate > MAX_DECODED_AUDIO_SECONDS:
            raise ValueError(
                f"audio exceeds {MAX_DECODED_AUDIO_SECONDS} second limit: {audio_path!s}"
            )
        raw = wav.readframes(frame_count)
    if not raw:
        raise ValueError(f"could not decode any audio from {audio_path!s}")
    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width {sampwidth} in {audio_path!s}")
    if channels > 1:
        frames = samples.size // channels
        samples = samples[: frames * channels].reshape(frames, channels).mean(axis=1)
    max_samples = MAX_DECODED_AUDIO_SECONDS * int(sampling_rate)
    if rate != sampling_rate and samples.size > 1:
        out_len = max(1, int(round(samples.size * (sampling_rate / rate))))
        if out_len > max_samples:
            raise ValueError(
                f"audio exceeds {MAX_DECODED_AUDIO_SECONDS} second limit: {audio_path!s}"
            )
        x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32)


def _decode_audio_lenient(audio_path: str | Path, sampling_rate: int = 16000) -> Any:
    """Decode audio to 16 kHz mono float32, skipping bad packets.

    Prefers PyAV (``av``) when installed; falls back to the ``ffmpeg`` CLI
    (e.g. minimal audio-only FFmpeg in thin containers) and finally stdlib
    ``wave`` for uncompressed PCM WAV inputs.
    """
    import gc
    import io

    import numpy as np

    try:
        import av
    except ModuleNotFoundError:
        try:
            return _decode_audio_ffmpeg(audio_path, sampling_rate=sampling_rate)
        except FileNotFoundError:
            try:
                return _decode_audio_wav(audio_path, sampling_rate=sampling_rate)
            except Exception as wav_exc:
                raise RuntimeError(
                    f"Cannot decode audio {audio_path!s}: neither PyAV ('av') nor "
                    f"'ffmpeg' is installed, and stdlib WAV decoding failed ({wav_exc})."
                ) from wav_exc

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=sampling_rate,
    )
    raw_buffer = io.BytesIO()
    dtype = None
    written_samples = 0
    max_samples = MAX_DECODED_AUDIO_SECONDS * int(sampling_rate)

    def _write_resampled(resampled_frames: Any) -> None:
        nonlocal dtype, written_samples
        for resampled in resampled_frames or ():
            array = resampled.to_ndarray()
            written_samples += int(array.size)
            if written_samples > max_samples:
                raise ValueError(
                    f"audio exceeds {MAX_DECODED_AUDIO_SECONDS} second limit: {audio_path!s}"
                )
            dtype = array.dtype
            raw_buffer.write(array)

    try:
        with av.open(str(audio_path), mode="r", metadata_errors="ignore") as container:
            if not container.streams.audio:
                raise ValueError(f"no audio stream in {audio_path!s}")
            audio_stream = container.streams.audio[0]
            for packet in container.demux(audio_stream):
                try:
                    frames = packet.decode()
                except Exception as exc:
                    if _is_audio_decode_error(exc):
                        continue
                    raise
                for frame in frames:
                    frame.pts = None
                    _write_resampled(resampler.resample(frame))
            _write_resampled(resampler.resample(None))
    finally:
        del resampler
        gc.collect()

    if dtype is None:
        raise ValueError(f"could not decode any audio from {audio_path!s}")
    audio = np.frombuffer(raw_buffer.getbuffer(), dtype=dtype)
    return audio.astype(np.float32) / 32768.0


class WhisperDependencyMissingError(RuntimeError):
    """``faster-whisper`` is not installed in the current environment."""


class WhisperDownloadError(RuntimeError):
    """The Whisper model files could not be downloaded or completed.

    Raised instead of the raw Hugging Face error so callers (and the UI)
    can tell a network problem -- e.g. an incomplete cached snapshot
    missing ``model.bin`` after a dropped connection (WinError 10054) --
    apart from a genuine CUDA problem (missing cuBLAS/cuDNN). Falling
    back to CPU would not help here: CPU needs exactly the same files.
    """


# Substrings (lowercase) identifying a failed/incomplete model download,
# as opposed to a CUDA problem. Matched against the exception chain of
# whatever the model factory raises, including exception type names
# (huggingface_hub often wraps the real cause, e.g. an httpx
# ``ConnectError`` inside ``IncompleteSnapshotError``).
_DOWNLOAD_ERROR_MARKERS = (
    "incompletesnapshoterror",
    "cached snapshot",
    "is incomplete:",
    "file(s) are missing",
    "consistency check failed",
    "should be of size",
    "network issues while downloading",
    "incomplete chunked read",
    "peer closed connection",
    "without sending complete message body",
    "hub could not be reached",
    "could not be reached",
    "re-run the download with network access",
    "outgoing traffic is disabled",
    "local_files_only",
    "requested files in the disk cache",
    "connecterror",
    "connecttimeout",
    "readtimeout",
    "maxretryerror",
    "newconnectionerror",
    "winerror 10054",
    "winerror 10061",
    "connection forcibly closed",
    "forcibly closed by the remote host",
    "connection reset",
    "connection aborted",
    "network is unreachable",
    "name resolution",
    "getaddrinfo failed",
    "nodename nor servname",
    "server disconnected",
    "eof occurred in violation of protocol",
    "broken pipe",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "429 too many requests",
)

_DOWNLOAD_ERROR_TYPE_NAMES = frozenset(
    {
        "IncompleteSnapshotError",
        "LocalEntryNotFoundError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "ReadError",
        "MaxRetryError",
        "NewConnectionError",
        "ProxyError",
        "ProtocolError",
        "RemoteProtocolError",
        "TransportError",
        "IncompleteRead",
        "gaierror",
        "SSLError",
        "SSLEOFError",
        "URLError",
    }
)


def _is_download_error(exc: BaseException) -> bool:
    """True if ``exc`` (or anything it wraps) looks like a network/download failure."""
    for err in _iter_exception_chain(exc):
        if isinstance(err, (ConnectionError, TimeoutError)):
            return True
        if type(err).__name__ in _DOWNLOAD_ERROR_TYPE_NAMES:
            return True
        text = f"{type(err).__name__}: {err}".lower()
        if any(marker in text for marker in _DOWNLOAD_ERROR_MARKERS):
            return True
    return False


class _StaleLoadError(RuntimeError):
    """A model load was superseded by ``set_model`` while in flight."""


class Transcriber:
    """faster-whisper wrapper: lazy load, CUDA with automatic CPU fallback.

    Model *downloads* are retried with exponential backoff first: a
    dropped connection mid-download (WinError 10054) leaves an
    incomplete Hugging Face cache (``model.bin`` missing), and retrying
    resumes it, whereas a CPU fallback would need the same missing
    files and fail identically -- mislabelled as a CUDA problem.
    """

    def __init__(
        self,
        model_name: str = TINYASR_MODEL_ID,
        device: str = "auto",
        compute_type: str | None = None,
        model_factory: Any = None,  # injectable for tests
        *,
        tinyasr_factory: Any = None,  # injectable for tests
        download_attempts: int = 6,
        download_backoff: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,  # injectable for tests
    ) -> None:
        self.model_name = _canonical_model_name(model_name)
        self.device_preference = device
        self.compute_type = compute_type
        self._model_factory = model_factory
        self._tinyasr_factory = tinyasr_factory
        self.download_attempts = download_attempts
        self.download_backoff = download_backoff
        self._sleep = sleep
        self._model: Any = None
        self._generation = 0
        # ``_lock`` guards only short state reads/writes. Model loads can
        # take minutes (download retries), so they hold ``_load_lock``
        # instead -- otherwise switching the UI model while a preload is
        # in flight would block the settings API handler for the whole download.
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._transcribe_lock = threading.Lock()
        self._loading = False
        self.effective_device: str | None = None
        self.load_warning: str | None = None

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def is_loading(self) -> bool:
        """True while the model is being loaded/downloaded (first use)."""
        with self._lock:
            return self._loading

    def set_model(self, model_name: str) -> bool:
        """Switch to another Whisper model for subsequent transcriptions.

        Unloads the current model (if any) so the next :meth:`transcribe`
        loads -- and if needed downloads -- the new one. Never waits for
        an in-flight preload: any load already running is marked stale
        and its result is discarded when it finishes, so the UI stays
        responsive while a big download is still underway. An in-flight
        transcription keeps the model it already fetched and finishes
        with it. Returns True when the model actually changed.
        """
        name = (model_name or "").strip()
        if not name:
            return False
        name = _canonical_model_name(name)
        with self._lock:
            if name == self.model_name:
                return False
            self.model_name = name
            self._generation += 1
            self._model = None
            self.effective_device = None
            self.load_warning = None
        return True

    def _ensure_current(self, generation: int | None) -> None:
        if generation is None:
            return
        with self._lock:
            if generation != self._generation:
                raise _StaleLoadError("Whisper model selection changed during load.")

    def _make_model(self, model_name: str, device: str, compute_type: str) -> Any:
        if self._model_factory is not None:
            return self._model_factory(model_name, device=device, compute_type=compute_type)
        try:
            from faster_whisper import WhisperModel
        except ModuleNotFoundError as exc:
            raise WhisperDependencyMissingError(
                f"Cannot load faster-whisper model {model_name!r}: 'faster-whisper' is not "
                "installed in this environment (default STT is 'tinyasr'). Install the 'whisper' "
                "extra (uv sync --extra whisper) or use the :whisper-cuda Docker image."
            ) from exc

        return WhisperModel(model_name, device=device, compute_type=compute_type)

    def _make_tinyasr(self) -> Any:
        if self._tinyasr_factory is not None:
            return self._tinyasr_factory()
        return TinyAsrRuntime(
            download_attempts=self.download_attempts,
            download_backoff=self.download_backoff,
            sleep=self._sleep,
        )

    def _make_model_with_download_retries(
        self,
        model_name: str,
        device: str,
        compute_type: str,
        generation: int | None,
    ) -> Any:
        """Build the model, retrying transient download failures."""
        attempts = max(1, self.download_attempts)
        self._ensure_current(generation)
        for attempt in range(1, attempts + 1):
            try:
                model = self._make_model(model_name, device, compute_type)
            except Exception as exc:
                self._ensure_current(generation)
                if not _is_download_error(exc):
                    raise
                if attempt >= attempts:
                    raise WhisperDownloadError(
                        f"could not download the Whisper model {model_name!r} "
                        f"from Hugging Face ({exc}). Check the network connection "
                        "and try again -- the download resumes where it left off, "
                        "so re-running does not start over. (This is a "
                        "download/network problem, not a CUDA/GPU problem.)"
                    ) from exc
                delay = min(max(0.0, self.download_backoff) * 2 ** (attempt - 1), 30.0)
                print(
                    f"[wilhelm] Whisper model download failed ({exc}); "
                    f"retrying in {delay:g}s (attempt {attempt + 1}/{attempts}) ...",
                    file=sys.stderr,
                    flush=True,
                )
                self._sleep(delay)
                self._ensure_current(generation)
                continue
            self._ensure_current(generation)
            return model
        raise AssertionError("unreachable")  # loop returns or raises

    def _loaded_snapshot_locked(self) -> tuple[Any, str, str, int] | None:
        if self._model is None:
            return None
        assert self.effective_device is not None
        return self._model, self.effective_device, self.model_name, self._generation

    def _ensure_model(self) -> tuple[Any, str, str, int]:
        """Return (model, device, model_name, generation)."""
        while True:
            with self._lock:
                if (snap := self._loaded_snapshot_locked()) is not None:
                    return snap
                generation = self._generation
            with self._load_lock:
                with self._lock:
                    if (snap := self._loaded_snapshot_locked()) is not None:
                        return snap
                    if generation != self._generation:
                        continue
                    model_name = self.model_name
                    device_pref = self.device_preference
                    compute_type = self.compute_type
                    self._loading = True
                try:
                    loaded = self._load_for(model_name, device_pref, compute_type, generation)
                except _StaleLoadError:
                    continue
                finally:
                    with self._lock:
                        self._loading = False
                with self._lock:
                    if generation != self._generation:
                        continue
                    model, device, warning = loaded
                    self._model = model
                    self.effective_device = device
                    self.load_warning = warning
                    return model, device, model_name, generation

    def ensure_loaded(self) -> Any:
        return self._ensure_model()[0]

    def preload(self) -> None:
        """Warm the selected STT model in the background (used after settings changes)."""
        try:
            self.ensure_loaded()
        except Exception as exc:
            print(
                f"[local-speech-server] Whisper preload failed: {exc}",
                file=sys.stderr,
                flush=True,
            )

    def _load_for(
        self,
        model_name: str,
        device_pref: str,
        compute_type: str | None,
        generation: int,
    ) -> tuple[Any, str, str | None]:
        if is_tinyasr_model(model_name):
            runtime = self._make_tinyasr()
            runtime.ensure_loaded()
            self._ensure_current(generation)
            return runtime, "cpu", None
        _register_windows_cuda_dlls()

        def build(device: str, fallback_compute: str) -> Any:
            chosen_compute = compute_type or fallback_compute
            if device == "cpu":
                chosen_compute = _cpu_compute_type(chosen_compute)
            return self._make_model_with_download_retries(
                model_name,
                device,
                chosen_compute,
                generation,
            )

        if device_pref == "cpu":
            return build("cpu", "int8"), "cpu", None
        if device_pref == "cuda":
            return build("cuda", "int8_float16"), "cuda", None
        # auto: try CUDA (RTX 3060), fall back to CPU gracefully
        try:
            return build("cuda", "int8_float16"), "cuda", None
        except _StaleLoadError, WhisperDependencyMissingError:
            raise
        except WhisperDownloadError as exc:
            # Not a CUDA problem at all: the model files themselves
            # are missing/incomplete, and CPU needs the same files,
            # so falling back would only fail again the same way.
            # Surface the download problem instead of blaming CUDA.
            print(
                f"[wilhelm] {exc} Not falling back to CPU -- it needs the same model files.",
                file=sys.stderr,
                flush=True,
            )
            raise
        except Exception as exc:  # missing cuBLAS/cuDNN, old driver...
            self._ensure_current(generation)
            print(
                f"[wilhelm] CUDA Whisper unavailable ({exc}); "
                "falling back to CPU. Install the nvidia-cublas-cu12 / "
                "nvidia-cudnn-cu12 wheels for GPU transcription.",
                file=sys.stderr,
                flush=True,
            )
            warning = "CUDA unavailable, Whisper running on CPU (slower)."
            return build("cpu", "int8"), "cpu", warning

    def _run(
        self,
        model: Any,
        audio_path: str | Path,
        language: str | None,
        device: str,
        model_name: str | None = None,
    ) -> Transcription:
        if is_tinyasr_model(model_name):
            text, detected, probability = model.transcribe(audio_path, language=language or None)
            return Transcription(
                text=str(text or "").strip(),
                language=str(detected or ""),
                probability=float(probability or 0.0),
            )
        # language=None -> faster-whisper auto-detects (en/de/ru).
        # beam_size=5 is affordable on GPU but makes large models crawl on CPU
        # (minutes for a short clip); greedy decoding is near-identical for
        # a single clean mic utterance, so only spend beams on CUDA.
        transcribe_options: dict[str, Any] = {
            "language": language or None,
            "vad_filter": True,
            "beam_size": 5 if device == "cuda" else 1,
            "condition_on_previous_text": False,
        }

        def run(audio: Any) -> tuple[str, Any]:
            segments, info = model.transcribe(audio, **transcribe_options)
            text = "".join(segment.text for segment in segments).strip()
            return text, info

        try:
            text, info = run(str(audio_path))
        except Exception as exc:
            if not _is_audio_decode_error(exc):
                raise
            # A bad packet in the recording is not a CUDA failure: PyAV
            # would raise the same error on CPU. Decode leniently (skipping
            # rejected packets) and run the same model on the audio array.
            try:
                decoded_audio = _decode_audio_lenient(audio_path)
            except Exception:
                raise exc from None
            text, info = run(decoded_audio)
        return Transcription(
            text=text,
            language=getattr(info, "language", "") or "",
            probability=float(getattr(info, "language_probability", 0.0) or 0.0),
        )

    def transcribe(self, audio_path: str | Path, language: str | None = None) -> Transcription:
        # Serialize transcriptions: concurrent mic turns would otherwise
        # race the lazy load and the CUDA->CPU reload below.
        with self._transcribe_lock:
            model, device, model_name, generation = self._ensure_model()
            try:
                return self._run(model, audio_path, language, device, model_name=model_name)
            except Exception as exc:
                if is_tinyasr_model(model_name) or _is_audio_decode_error(exc):
                    raise
                if device != "cuda" or (self.device_preference or "").strip().lower() != "auto":
                    raise
                # The CUDA model often *constructs* fine and only fails at
                # first inference (missing cuBLAS/cuDNN DLLs), so the load-
                # time fallback above never fires. Retry once on CPU.
                detail = " ".join(str(exc).split())[:200]
                print(
                    f"[wilhelm] CUDA Whisper failed during transcription "
                    f"({detail}); retrying on CPU.",
                    file=sys.stderr,
                    flush=True,
                )
                warning = f"CUDA Whisper failed ({detail}); switched to CPU (slower)."
                # Let the retry finish even if the user picks another model
                # meanwhile, but only publish it if this model is still current.
                cpu_model = self._make_model_with_download_retries(
                    model_name, "cpu", _cpu_compute_type(self.compute_type), None
                )
                result = self._run(cpu_model, audio_path, language, "cpu")
                with self._lock:
                    if generation == self._generation:
                        self._model = cpu_model
                        self.effective_device = "cpu"
                        self.load_warning = warning
                return result
