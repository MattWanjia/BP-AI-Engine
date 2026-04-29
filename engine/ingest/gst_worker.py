"""
Per-camera RTSP ingest worker.

Architecture decision — GStreamer vs OpenCV:
  GStreamer is preferred because it provides the buffer PTS directly from the
  network stream, which lets the Qt app synchronise bounding boxes with its own
  rendered frames.  OpenCV VideoCapture (FFmpeg backend) does not expose PTS so
  we fall back to wall-clock time, which introduces small synchronisation error.

  If GStreamer Python bindings (PyGObject) are not installed the worker
  automatically falls back to OpenCV.  The rest of the pipeline is unaffected
  because both paths produce identical FramePacket objects.

Reconnect signalling:
  When a stream dies (pipeline error, EOS, or network drop) the worker calls
  the optional on_reconnect(camera_id) callback BEFORE sleeping and restarting.
  StreamManager registers this callback to trigger tracker reset and event
  force-close so stale state is purged before the new stream comes up.

Bounded queue / newest-frame-wins:
  The queue between the worker thread and the async consumer is bounded to
  max_queue_size frames.  When inference is slower than ingest, old frames are
  dropped and the most recent frame is always at the front.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

from .frame_packet import FramePacket

logger = logging.getLogger(__name__)

ReconnectCallback = Callable[[str], None]

# ---------------------------------------------------------------------------
# Probe for GStreamer Python bindings at import time
# ---------------------------------------------------------------------------
_GST_AVAILABLE = False
try:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst, GLib  # noqa: F401
    Gst.init(None)
    _GST_AVAILABLE = True
    logger.info("GStreamer Python bindings available")
except Exception as _gst_err:
    logger.warning(
        "GStreamer bindings unavailable (%s) — falling back to OpenCV VideoCapture. "
        "PTS will be wall-clock time; bbox synchronisation accuracy is reduced.",
        _gst_err,
    )

import cv2  # noqa: E402


class GstWorker(threading.Thread):
    """
    Daemon thread that ingests one RTSP stream and populates a bounded queue
    with FramePacket objects.

    Reconnect loop:
      If the pipeline/capture fails for any reason the worker fires
      on_reconnect(camera_id), sleeps reconnect_interval_s, then restarts.
      The callback lets StreamManager reset tracker and event state so
      stale tracks/events are purged before the fresh stream arrives.
    """

    def __init__(
        self,
        camera_id:            str,
        rtsp_url:             str,
        frame_queue:          queue.Queue,
        reconnect_interval_s: float = 5.0,
        on_reconnect:         Optional[ReconnectCallback] = None,
    ) -> None:
        super().__init__(daemon=True, name=f"gst-{camera_id}")
        self.camera_id            = camera_id
        self.rtsp_url             = rtsp_url
        self.frame_queue          = frame_queue
        self.reconnect_interval_s = reconnect_interval_s
        self.on_reconnect         = on_reconnect

        self._stop_event = threading.Event()
        self._frame_id   = 0

    # ------------------------------------------------------------------
    # Public control
    # ------------------------------------------------------------------

    def stop(self) -> None:
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Thread entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        first_run = True
        while not self._stop_event.is_set():
            try:
                if _GST_AVAILABLE:
                    self._run_gst()
                else:
                    self._run_opencv()
            except Exception as exc:
                logger.error("[%s] Worker crashed: %s", self.camera_id, exc, exc_info=True)

            if self._stop_event.is_set():
                break

            # Stream died (or was never opened) — fire reconnect signal so
            # the pipeline can purge stale tracks/events before we reconnect.
            # Skip on first_run because there is nothing to purge yet.
            if not first_run and self.on_reconnect is not None:
                try:
                    self.on_reconnect(self.camera_id)
                except Exception as exc:
                    logger.warning(
                        "[%s] on_reconnect callback raised: %s", self.camera_id, exc
                    )

            first_run = False
            logger.info(
                "[%s] Reconnecting in %.1fs …",
                self.camera_id,
                self.reconnect_interval_s,
            )
            self._stop_event.wait(self.reconnect_interval_s)

    # ------------------------------------------------------------------
    # Frame delivery
    # ------------------------------------------------------------------

    def _deliver(self, image: np.ndarray, pts_ms: int, source_fps: float) -> None:
        """
        Wrap the numpy frame in a FramePacket and push to the bounded queue.

        Newest-frame-wins: if the queue is full we drop the oldest entry so
        the consumer always processes the most recent frame.
        """
        h, w = image.shape[:2]
        packet = FramePacket(
            camera_id  = self.camera_id,
            frame_id   = self._frame_id,
            pts_ms     = pts_ms,
            width      = w,
            height     = h,
            image      = image,
            source_fps = source_fps,
        )
        self._frame_id += 1

        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass

        try:
            self.frame_queue.put_nowait(packet)
        except queue.Full:
            pass

    # ------------------------------------------------------------------
    # GStreamer path
    # ------------------------------------------------------------------

    def _run_gst(self) -> None:
        """
        Build a GStreamer pipeline programmatically so the RTSP URL is set as
        a GObject property (handles URLs with credentials / special characters).
        """
        pipeline = Gst.Pipeline.new(f"pipeline-{self.camera_id}")

        src     = Gst.ElementFactory.make("rtspsrc",      "src")
        depay   = Gst.ElementFactory.make("rtph264depay", "depay")
        parse   = Gst.ElementFactory.make("h264parse",    "parse")
        decode  = Gst.ElementFactory.make("avdec_h264",   "decode")
        convert = Gst.ElementFactory.make("videoconvert", "convert")
        sink    = Gst.ElementFactory.make("appsink",      "sink")

        src.set_property("location", self.rtsp_url)
        src.set_property("latency",  100)
        src.set_property("protocols", 4)   # TCP

        sink.set_property("emit-signals", False)
        sink.set_property("max-buffers",  1)
        sink.set_property("drop",         True)
        sink.set_property("sync",         False)
        sink.set_property("caps", Gst.Caps.from_string("video/x-raw,format=BGR"))

        for el in (src, depay, parse, decode, convert, sink):
            pipeline.add(el)

        depay.link(parse)
        parse.link(decode)
        decode.link(convert)
        convert.link(sink)

        def _on_pad_added(_src, pad: Gst.Pad) -> None:
            sink_pad = depay.get_static_pad("sink")
            if not sink_pad.is_linked():
                pad.link(sink_pad)

        src.connect("pad-added", _on_pad_added)

        bus = pipeline.get_bus()
        pipeline.set_state(Gst.State.PLAYING)
        logger.info("[%s] GStreamer pipeline started", self.camera_id)

        frame_count = 0
        start_time  = time.monotonic()

        try:
            while not self._stop_event.is_set():
                msg = bus.timed_pop_filtered(
                    0,
                    Gst.MessageType.EOS | Gst.MessageType.ERROR,
                )
                if msg is not None:
                    if msg.type == Gst.MessageType.ERROR:
                        err, dbg = msg.parse_error()
                        logger.error("[%s] GST error: %s (%s)", self.camera_id, err, dbg)
                    else:
                        logger.info("[%s] GST EOS received", self.camera_id)
                    break

                sample = sink.emit("try-pull-sample", int(0.1 * Gst.SECOND))
                if sample is None:
                    continue

                buf  = sample.get_buffer()
                caps = sample.get_caps()

                pts_ms = (
                    buf.pts // 1_000_000
                    if buf.pts != Gst.CLOCK_TIME_NONE
                    else int(time.time() * 1000)
                )

                structure = caps.get_structure(0)
                width  = structure.get_int("width").value
                height = structure.get_int("height").value

                ok, map_info = buf.map(Gst.MapFlags.READ)
                if not ok:
                    continue
                try:
                    image = np.ndarray(
                        shape=(height, width, 3),
                        dtype=np.uint8,
                        buffer=map_info.data,
                    ).copy()
                finally:
                    buf.unmap(map_info)

                frame_count += 1
                elapsed    = max(time.monotonic() - start_time, 1e-6)
                source_fps = frame_count / elapsed

                self._deliver(image, pts_ms, source_fps)

        finally:
            pipeline.set_state(Gst.State.NULL)
            logger.info("[%s] GStreamer pipeline stopped", self.camera_id)

    # ------------------------------------------------------------------
    # OpenCV fallback path
    # ------------------------------------------------------------------

    def _run_opencv(self) -> None:
        """OpenCV VideoCapture fallback.  PTS is wall-clock time."""
        logger.info("[%s] Starting OpenCV capture: %s", self.camera_id, self.rtsp_url)

        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            logger.error("[%s] VideoCapture failed to open stream", self.camera_id)
            return

        source_fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = 0
        start_time  = time.monotonic()

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    logger.warning("[%s] VideoCapture read returned False", self.camera_id)
                    break

                pts_ms = int(time.time() * 1000)
                frame_count += 1
                elapsed    = max(time.monotonic() - start_time, 1e-6)
                source_fps = frame_count / elapsed

                self._deliver(frame, pts_ms, source_fps)
        finally:
            cap.release()
            logger.info("[%s] OpenCV capture released", self.camera_id)
