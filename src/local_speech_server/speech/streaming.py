"""Threaded PCM chunk streaming helper for low-latency TTS HTTP responses."""

from __future__ import annotations

import queue
import threading
from typing import Any

_END = object()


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
        max_queue: int = 4,
    ) -> None:
        self._speaker = speaker
        self._tts_lock = tts_lock
        self._segments = list(segments)
        self._lang = lang
        self._engine = engine
        self._voice = voice
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, max_queue))
        self._cancel = threading.Event()
        self._thread = threading.Thread(
            target=self._produce,
            name="lss-tts-stream",
            daemon=True,
        )
        self.first_chunk: tuple[bytes, int, int, int] | None = None

    def start(self) -> tuple[bytes, int, int, int] | None:
        """Start producer thread and wait for the first audio chunk (raises on error)."""
        self._thread.start()
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        if item is _END:
            return None
        self.first_chunk = item
        return item

    def _put(self, item: Any) -> bool:
        while not self._cancel.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self) -> None:
        try:
            with self._tts_lock:
                if self._cancel.is_set():
                    return
                if hasattr(self._speaker, "set_engine"):
                    self._speaker.set_engine(self._engine)
                if self._voice and self._voice != "auto" and hasattr(self._speaker, "set_voice"):
                    try:
                        self._speaker.set_voice(self._lang, str(self._voice))
                    except ValueError:
                        pass
                for seg in self._segments:
                    if self._cancel.is_set():
                        return
                    for chunk in self._speaker.synthesize_stream(
                        seg, self._lang, voice=self._voice, engine=self._engine
                    ):
                        if self._cancel.is_set():
                            return
                        if not self._put(chunk):
                            return
        except BaseException as exc:  # noqa: BLE001
            self._put(exc)
        finally:
            while True:
                try:
                    self._queue.put(_END, timeout=0.05)
                    break
                except queue.Full:
                    if self._cancel.is_set():
                        break

    def next_chunk(self) -> tuple[bytes, int, int, int] | None:
        """Fetch the next PCM chunk or ``None`` at end-of-stream (raises producer errors)."""
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        if item is _END:
            return None
        return item

    def cancel(self) -> None:
        """Signal the producer thread to stop immediately and release the TTS lock."""
        self._cancel.set()


__all__ = ["TtsPcmStream"]
