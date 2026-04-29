"""
StreamManager — owns all per-camera GstWorker instances and bridges their
thread-side queues into the asyncio event loop.

Reconnect flow:
  1. GstWorker detects stream failure (EOS / error / read=False).
  2. GstWorker calls on_reconnect(camera_id) — a synchronous callback that
     puts camera_id onto a thread-safe Queue.
  3. The async _consume_loop drains that queue at the top of each sweep.
  4. For each signalled camera it calls _handle_reconnect() which:
       - resets the FrameSampler (so inference resumes immediately)
       - fires the registered async reconnect_callback (registered by main.py)
         which resets the tracker and force-closes stale events.

This keeps all async work in the event loop while the worker thread only
needs to post a message, avoiding asyncio thread-safety issues entirely.
"""

from __future__ import annotations

import asyncio
import logging
import queue
from typing import Awaitable, Callable, Optional

from ..core.types import CameraConfig
from .gst_worker import GstWorker
from .frame_packet import FramePacket, FrameSampler
from ..app.config import settings

logger = logging.getLogger(__name__)

ProcessCallback   = Callable[[FramePacket], Awaitable[None]]
ReconnectCallback = Callable[[str], Awaitable[None]]


class StreamManager:
    """Manages the full lifecycle of all camera RTSP workers."""

    def __init__(self) -> None:
        self._cameras:  dict[str, CameraConfig] = {}
        self._workers:  dict[str, GstWorker]    = {}
        self._queues:   dict[str, queue.Queue]  = {}
        self._samplers: dict[str, FrameSampler] = {}

        self._process_cb:   Optional[ProcessCallback]   = None
        self._reconnect_cb: Optional[ReconnectCallback] = None

        # Thread-safe queue used by worker threads to signal reconnects
        # to the async consumer loop (avoids asyncio thread-safety concerns)
        self._reconnect_signals: queue.Queue = queue.Queue()

        self._running = False
        self._consumer_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------
    # Callback registration
    # ------------------------------------------------------------------

    def set_process_callback(self, cb: ProcessCallback) -> None:
        """Register the async coroutine that receives every sampled frame."""
        self._process_cb = cb

    def set_reconnect_callback(self, cb: ReconnectCallback) -> None:
        """
        Register an async callback fired when a camera stream reconnects.

        The callback should reset tracker state and force-close stale events
        for the given camera_id so they are not left open indefinitely.
        """
        self._reconnect_cb = cb

    # ------------------------------------------------------------------
    # Camera management
    # ------------------------------------------------------------------

    def add_camera(self, config: CameraConfig) -> None:
        if config.camera_id in self._cameras:
            self._stop_worker(config.camera_id)

        self._cameras[config.camera_id] = config

        if config.enabled:
            self._start_worker(config)
            logger.info("Camera %s registered and started", config.camera_id)
        else:
            logger.info("Camera %s registered (disabled)", config.camera_id)

    def remove_camera(self, camera_id: str) -> None:
        self._stop_worker(camera_id)
        self._cameras.pop(camera_id, None)
        logger.info("Camera %s removed", camera_id)

    def update_camera(self, config: CameraConfig) -> None:
        self.add_camera(config)

    def get_cameras(self) -> list[CameraConfig]:
        return list(self._cameras.values())

    def get_camera(self, camera_id: str) -> Optional[CameraConfig]:
        return self._cameras.get(camera_id)

    @property
    def active_cameras(self) -> list[str]:
        return [cid for cid, w in self._workers.items() if w.is_alive()]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._running = True
        self._consumer_task = asyncio.create_task(
            self._consume_loop(), name="stream-consumer"
        )
        logger.info("StreamManager started")

    async def stop(self) -> None:
        self._running = False
        for cam_id in list(self._workers):
            self._stop_worker(cam_id)
        if self._consumer_task:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass
        logger.info("StreamManager stopped")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _start_worker(self, config: CameraConfig) -> None:
        q       = queue.Queue(maxsize=settings.max_queue_size)
        sampler = FrameSampler(target_fps=config.inference_fps)
        worker  = GstWorker(
            camera_id            = config.camera_id,
            rtsp_url             = config.rtsp_url,
            frame_queue          = q,
            reconnect_interval_s = settings.reconnect_interval_s,
            # Worker calls this (synchronously from its thread) when the
            # stream dies; we just enqueue the signal for the async loop
            on_reconnect         = self._reconnect_signals.put_nowait,
        )
        self._queues[config.camera_id]   = q
        self._samplers[config.camera_id] = sampler
        self._workers[config.camera_id]  = worker
        worker.start()

    def _stop_worker(self, camera_id: str) -> None:
        worker = self._workers.pop(camera_id, None)
        if worker:
            worker.stop()
        self._queues.pop(camera_id, None)
        self._samplers.pop(camera_id, None)

    async def _handle_reconnect(self, camera_id: str) -> None:
        """
        Called from the async loop when a camera stream reconnects.

        Resets the FrameSampler so inference resumes immediately, then fires
        the registered reconnect_callback (main.py) to purge tracker and
        event state for this camera.
        """
        logger.info("[%s] Stream reconnect — resetting runtime state", camera_id)

        sampler = self._samplers.get(camera_id)
        if sampler:
            sampler.reset()

        if self._reconnect_cb is not None:
            try:
                await self._reconnect_cb(camera_id)
            except Exception as exc:
                logger.error(
                    "[%s] reconnect_callback error: %s", camera_id, exc, exc_info=True
                )

    async def _consume_loop(self) -> None:
        """
        Round-robin poll all camera queues and dispatch sampled frames.

        At the top of each sweep we drain the reconnect signal queue so state
        is always reset before new frames from a reconnected stream are processed.
        """
        while self._running:
            # --- Drain reconnect signals first ---------------------------
            while True:
                try:
                    cam_id = self._reconnect_signals.get_nowait()
                    await self._handle_reconnect(cam_id)
                except queue.Empty:
                    break

            # --- Process one frame per camera per sweep ------------------
            dispatched = 0

            for cam_id in list(self._queues):
                q       = self._queues.get(cam_id)
                sampler = self._samplers.get(cam_id)
                if q is None or sampler is None:
                    continue

                try:
                    frame: FramePacket = q.get_nowait()
                except queue.Empty:
                    continue

                if not sampler.should_emit(frame.pts_ms):
                    continue

                if self._process_cb is not None:
                    try:
                        await self._process_cb(frame)
                        dispatched += 1
                    except Exception as exc:
                        logger.error(
                            "[%s] process_frame error: %s", cam_id, exc, exc_info=True
                        )

            await asyncio.sleep(0 if dispatched else 0.005)
