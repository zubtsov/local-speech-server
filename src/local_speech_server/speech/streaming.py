"""Threaded PCM chunk streaming helper for low-latency TTS HTTP responses."""

from __future__ import annotations

import queue
import threading
from typing import Any

_END = object()
MAX_QUEUED_PCM_BYTES = 16 * 1024 * 1024


class TtsPcmStream:
    """Bridges a blocking ``speaker.synthesize_stream`` iterator onto an async HTTP stream.

    Runs the entire synthesis loop on a single producer thread holding ``tts_lock``
    so backend locks are never acquired/released across different threads.
    """

    def __init__(
        self,
        *,
        speaker: Any,
        tts_lock: threading.Lock,
        segments: list[str],
        lang: str,
        engine: str,
        voice: Any = None,
    ) -> None:
        self._speaker = speaker
        self._tts_lock = tts_lock
        self._segments = list(segments)
        self._lang = lang
        self._engine = engine
        voice_text = str(voice or "").strip()
        self._voice = None if not voice_text or voice_text.lower() == "auto" else voice_text
        # Bound buffered PCM bytes (not chunk count) so tiny chunks do not
        # stall production, while large streams cannot grow memory unboundedly.
        self._queue: queue.Queue[Any] = queue.Queue()
        self._space = threading.Condition()
        self._queued_bytes = 0
        self._cancel = threading.Event()
        self._thread = threading.Thread(
            target=self._produce,
            name="lss-tts-stream",
            daemon=True,
        )
        self.first_chunk: tuple[bytes, int, int, int] | None = None

    @staticmethod
    def _item_bytes(item: Any) -> int:
        if isinstance(item, tuple) and item and isinstance(item[0], (bytes, bytearray)):
            return len(item[0])
        return 0

    def _next_item(self) -> Any:
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._cancel.is_set():
                    return _END
                continue
            size = self._item_bytes(item)
            if size:
                with self._space:
                    self._queued_bytes = max(0, self._queued_bytes - size)
                    self._space.notify_all()
            return item

    def start(self) -> tuple[bytes, int, int, int] | None:
        """Start producer thread and wait for the first audio chunk (raises on error)."""
        self._thread.start()
        item = self._next_item()
        if isinstance(item, BaseException):
            raise item
        if item is _END:
            return None
        self.first_chunk = item
        return item

    def _put(self, item: Any) -> bool:
        size = self._item_bytes(item)
        with self._space:
            if self._cancel.is_set():
                return False
            if size > 0 and self._queued_bytes + size > MAX_QUEUED_PCM_BYTES:
                return False
            self._queue.put_nowait(item)
            self._queued_bytes += size
        return True

    def _produce(self) -> None:
        try:
            with self._tts_lock:
                if self._cancel.is_set():
                    return
                for seg in self._segments:
                    if self._cancel.is_set():
                        return
                    for chunk in self._speaker.synthesize_stream(
                        seg, self._lang, voice=self._voice, engine=self._engine
                    ):
                        if self._cancel.is_set():
                            return
                        if not self._put(chunk):
                            if self._cancel.is_set():
                                return
                            raise RuntimeError(
                                "TTS stream exceeded the buffered audio limit for a slow consumer"
                            )
        except BaseException as exc:  # noqa: BLE001
            if not self._cancel.is_set():
                self._put(exc)
        finally:
            if not self._cancel.is_set():
                self._put(_END)

    def next_chunk(self) -> tuple[bytes, int, int, int] | None:
        """Fetch the next PCM chunk or ``None`` at end-of-stream (raises producer errors)."""
        item = self._next_item()
        if isinstance(item, BaseException):
            raise item
        if item is _END:
            return None
        return item

    def cancel(self) -> None:
        """Signal the producer thread to stop immediately and release the TTS lock."""
        self._cancel.set()
        with self._space:
            self._queued_bytes = 0
            self._space.notify_all()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break


__all__ = ["TtsPcmStream"]
