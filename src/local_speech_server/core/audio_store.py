"""Per-instance immutable sentence WAV store with rolling eviction.

Every synthesized sentence WAV receives a monotonic, never-reused filename
(``r0001.wav``, ``r0002.wav``, ...) while a generous rolling window (both
file count and age) evicts stale clips so multi-day runs cannot exhaust disk
space.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_WAV_MAX_FILES = 100
DEFAULT_WAV_MAX_AGE_SECONDS = 600.0
DEFAULT_AUDIO_CACHE_MAX_ENTRIES = 10
DEFAULT_AUDIO_CACHE_MAX_ITEM_BYTES = 20 * 1024 * 1024  # 20 MiB per rendered clip


@dataclass(frozen=True)
class CachedAudio:
    """One rendered audio clip stored in :class:`AudioLruCache`."""

    wav_bytes: bytes
    duration: float
    language: str
    engine: str
    sample_rate: int = 22050
    channels: int = 1
    sample_width: int = 2


class AudioLruCache:
    """Thread-safe LRU cache retaining the last ``max_entries`` rendered audios."""

    def __init__(
        self,
        max_entries: int = DEFAULT_AUDIO_CACHE_MAX_ENTRIES,
        *,
        max_item_bytes: int = DEFAULT_AUDIO_CACHE_MAX_ITEM_BYTES,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_item_bytes = max(0, int(max_item_bytes))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, ...], CachedAudio] = OrderedDict()

    def get(self, key: tuple[str, ...]) -> CachedAudio | None:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            self._entries.move_to_end(key)
            return item

    def put(self, key: tuple[str, ...], item: CachedAudio) -> bool:
        if not item.wav_bytes:
            return False
        if self.max_item_bytes > 0 and len(item.wav_bytes) > self.max_item_bytes:
            return False
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = item
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class AudioStore:
    """Manages immutable sentence WAV paths and rolling cleanup."""

    def __init__(
        self,
        directory: Path | None = None,
        *,
        owns_dir: bool | None = None,
        max_files: int = DEFAULT_WAV_MAX_FILES,
        max_age_seconds: float = DEFAULT_WAV_MAX_AGE_SECONDS,
    ) -> None:
        if directory is None:
            self.directory = Path(tempfile.mkdtemp(prefix="wilhelm-kuenstlich-tts-"))
            self._owns_dir = True if owns_dir is None else owns_dir
        else:
            self.directory = Path(directory)
            self.directory.mkdir(parents=True, exist_ok=True)
            self._owns_dir = False if owns_dir is None else owns_dir
        self.max_files = max(1, int(max_files))
        self.max_age_seconds = max(0.0, float(max_age_seconds))
        self._lock = threading.Lock()
        self._counter = 0
        self._issued: deque[tuple[Path, float]] = deque()

    def next_sentence_path(self) -> Path:
        """Allocate a fresh, never-reused WAV path and evict expired clips."""
        now = time.monotonic()
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            while True:
                self._counter += 1
                path = self.directory / f"r{self._counter:04d}.wav"
                if not path.exists():
                    break
            self._issued.append((path, now))
            victims = self._collect_evictions_locked(now)
        self._unlink_paths(victims)
        return path

    def _collect_evictions_locked(self, now: float) -> list[Path]:
        victims: list[Path] = []
        # Always keep at least the most recent clips (up to max_files) if
        # they are within max_age_seconds; only evict files that exceed BOTH
        # the age guard or exceed a hard cap of 2x max_files so in-flight
        # FileResponse streams are never truncated.
        hard_cap = max(self.max_files * 2, self.max_files + 10)
        while len(self._issued) > hard_cap:
            old_path, _created = self._issued.popleft()
            victims.append(old_path)
        while len(self._issued) > self.max_files:
            old_path, created = self._issued[0]
            if self.max_age_seconds > 0 and (now - created) < self.max_age_seconds:
                break
            self._issued.popleft()
            victims.append(old_path)
        return victims

    @staticmethod
    def _unlink_paths(paths: list[Path]) -> None:
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not evict WAV %s (likely still open)", path)

    def clear_stale_files(self) -> int:
        """Remove leftover ``rNNNN.wav`` files from a previous crash/run."""
        removed = 0
        if not self.directory.is_dir():
            return 0
        for item in self.directory.glob("r*.wav"):
            try:
                item.unlink(missing_ok=True)
                removed += 1
            except OSError:
                logger.debug("Could not clear stale WAV %s", item)
        return removed

    def stats(self) -> tuple[int, int]:
        """Return ``(file_count, total_bytes)`` currently in the WAV directory."""
        if not self.directory.is_dir():
            return 0, 0
        count = 0
        total_bytes = 0
        for item in self.directory.iterdir():
            if not item.is_file():
                continue
            try:
                total_bytes += item.stat().st_size
                count += 1
            except OSError:
                continue
        return count, total_bytes

    def close(self) -> None:
        """Clean up temp WAV files when this store owns its directory."""
        with self._lock:
            self._issued.clear()
        if self._owns_dir:
            self._owns_dir = False
            shutil.rmtree(self.directory, ignore_errors=True)
