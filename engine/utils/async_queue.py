"""
Async-friendly queue wrapper.

Wraps thread-safe queue.Queue with:
  - Newest-frame-wins put (drops oldest on overflow)
  - Non-blocking async get with optional timeout

Used as the bridge between GstWorker threads and the asyncio consumer.
"""

from __future__ import annotations

import asyncio
import queue
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


class AsyncBridgeQueue(Generic[T]):
    """
    Thread-safe bounded queue with async-compatible accessor.

    The put side is called from worker threads; the get side is called from
    async coroutines.  asyncio.get_event_loop().run_in_executor() bridges the
    two worlds cleanly.
    """

    def __init__(self, maxsize: int = 10) -> None:
        self._q: queue.Queue[T] = queue.Queue(maxsize=maxsize)

    def put_dropping_oldest(self, item: T) -> None:
        """
        Put item into queue.  If full, drop the oldest entry first so the
        most recent frame always wins (prevents stale inference).
        """
        if self._q.full():
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
        try:
            self._q.put_nowait(item)
        except queue.Full:
            pass  # race guard

    def get_nowait(self) -> Optional[T]:
        """Non-blocking get.  Returns None if queue is empty."""
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None

    async def get_async(self, timeout: float = 0.1) -> Optional[T]:
        """
        Async-compatible blocking get with timeout.

        Uses run_in_executor so the event loop is not blocked during the wait.
        Returns None on timeout.
        """
        loop = asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(
                None, self._q.get, True, timeout
            )
        except queue.Empty:
            return None

    @property
    def qsize(self) -> int:
        return self._q.qsize()

    @property
    def is_empty(self) -> bool:
        return self._q.empty()
