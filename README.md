# AI Vision Engine

A **headless, stateless, real-time inference engine** for BPCameraApp.

Independently connects to RTSP streams, runs YOLO detection + tracking, and forwards **metadata only** to BPCameraApp over WebSocket and REST.  
No video forwarding. No persistent storage. Fully runtime-oriented.

---

## Design philosophy

```
Camera ──┬──► BPCameraApp       (renders video, stores events, system of record)
         └──► AI Vision Engine  (inference only — stateless)
                      │
                      └─ metadata / events only ──► BPCameraApp
```

### BPCameraApp is the system of record

The engine owns **nothing** beyond the current moment:

| Owned by engine (runtime only) | Owned by BPCameraApp (persistent) |
|---|---|
| Active camera workers | Camera configurations |
| In-memory tracks | Event history |
| Open events | User settings |
| Ephemeral snapshots (temp dir, TTL-cleaned) | Long-term artifact storage |

The engine is designed to be **orchestrated** by BPCameraApp:
- BPCameraApp registers cameras at runtime via `POST /cameras`
- BPCameraApp consumes the WebSocket stream and persists what it needs
- If the engine restarts, BPCameraApp re-registers cameras; no state is lost

### Metadata-only output

The Qt renderer in BPCameraApp ingests RTSP directly for the lowest possible
display latency. The engine connects to the **same** RTSP stream independently,
performs inference, and sends **only** bounding boxes, track IDs, and events —
never raw frames.

---

## Architecture

```
RTSP Source
  → GstWorker (per-camera thread)
       │  reconnect signal
       ▼
  → StreamManager (async consumer loop)
       │  reconnect: reset tracker + force-close events
       ▼
  → FrameSampler (inference FPS gate)
       ▼
  → YOLODetector
       ▼
  → TrackerManager / IOUTracker
       ▼
  → EventManager
       ├─ detection_update ──► WebSocket ──► BPCameraApp
       └─ event_update (+ snapshot_ref) ──► WebSocket ──► BPCameraApp
            │
            ├─ [Phase 2] _segmentation_trigger hook
            └─ [Phase 3] _vlm_trigger hook
```

### Reconnect flow

When a stream drops and reconnects:
1. GstWorker signals the async consumer loop (via thread-safe queue)
2. Tracker is **reset** — stale LOST tracks are purged
3. All open events for that camera are **force-closed** — BPCameraApp receives
   explicit `event_update (status=closed)` messages instead of silent gaps

### WebSocket initial state

On every new WebSocket connection the engine immediately sends a
`state_snapshot` message containing the current cameras, active tracks, and
open events. BPCameraApp can initialise its overlay without waiting for the
next detection frame.

---

## Phase status

| Phase | Feature | Status |
|-------|---------|--------|
| 1 | RTSP ingest (GStreamer + OpenCV fallback) | ✅ |
| 1 | YOLO detection | ✅ |
| 1 | IOU tracking | ✅ |
| 1 | Event lifecycle (open / update / close) | ✅ |
| 1 | Reconnect: tracker reset + event force-close | ✅ |
| 1 | WebSocket state snapshot on connect | ✅ |
| 1 | Ephemeral snapshot on event open | ✅ |
| 1 | FastAPI REST + WebSocket | ✅ |
| 2 | Segmentation trigger hook | ✅ (stub in `_segmentation_trigger`) |
| 2 | YOLOv8-seg / SAM2 backends | 🔲 stub |
| 3 | VLM analysis trigger hook | ✅ (stub in `_vlm_trigger`) |
| 3 | Qwen-VL / Ollama backends | 🔲 stub |

---

## Project structure

```
engine/
  app/
    main.py          # Orchestration, hooks, WebSocket, lifespan
    config.py        # pydantic-settings, reads from .env
    log_config.py    # Logging setup
    context.py       # Global runtime singletons

  core/
    types.py         # Canonical models: FramePacket, Detection, Track, Event …
    enums.py         # TrackState, EventStatus, EventSeverity
    clock.py         # now_ms()

  ingest/
    frame_packet.py  # FramePacket + FrameSampler
    gst_worker.py    # Per-camera GStreamer thread (OpenCV fallback)
                     # Fires on_reconnect(camera_id) on stream failure
    stream_manager.py# Multi-camera lifecycle, reconnect signalling, async consumer

  detection/
    detector_base.py # Abstract interface
    yolo_detector.py # Ultralytics YOLO backend
    postprocess.py   # iou(), clip_bbox(), filter_detections()

  tracking/
    tracker_base.py  # Abstract interface
    track_state.py   # Mutable TrackRecord (internal)
    iou_tracker.py   # Phase 1 greedy IOU tracker
    tracker_manager.py # Per-camera tracker instances + reset()

  events/
    rules.py         # Class → event type + severity maps
    dedupe.py        # Cooldown tracker
    event_manager.py # Event open / update / close + force_close_all_for_camera()

  segmentation/      # Phase 2 (stubs)
    segmenter_base.py
    yolo_segmenter.py
    sam2_segmenter.py

  analysis/          # Phase 3 (stubs)
    vlm_base.py
    qwen_vlm.py
    prompts.py
    parser.py

  api/
    schemas.py       # Request/response + WebSocket message models
    ws.py            # ConnectionManager (broadcast + initial state)
    routes.py        # REST endpoints

  storage/
    artifact_store.py  # Ephemeral snapshots/crops/masks (temp dir, TTL cleanup)
    event_store.py     # [DISABLED] Optional debug-only SQLite sink

  utils/
    image.py         # BGR↔RGB, resize, encode
    async_queue.py   # Thread→asyncio queue bridge

  tests/
    test_tracker.py
    test_events.py
```

---

## Quickstart

### 1. System dependencies

**Ubuntu/Debian** (GStreamer — recommended for accurate PTS):
```bash
sudo apt install \
  gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
  gstreamer1.0-plugins-ugly gstreamer1.0-libav \
  python3-gi python3-gi-cairo gir1.2-gstreamer-1.0
```

> Without GStreamer the engine falls back to OpenCV VideoCapture automatically.
> PTS will be wall-clock time rather than stream PTS.

### 2. Python environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
# Key settings:
#   DEVICE=cuda:0           (GPU acceleration)
#   YOLO_MODEL_PATH=yolov8n.pt
#   SNAPSHOT_ON_EVENT_OPEN=true
#   ARTIFACTS_DIR=          (empty = OS temp dir)
```

### 4. Run

```bash
uvicorn engine.app.main:app --host 0.0.0.0 --port 8000
# or:
python -m engine.app.main
```

### 5. Register a camera (BPCameraApp does this at runtime)

```bash
curl -s -X POST http://localhost:8000/cameras \
  -H "Content-Type: application/json" \
  -d '{
    "camera_id": "cam_01",
    "rtsp_url":  "rtsp://admin:pass@192.168.1.100:554/stream1",
    "enabled":   true,
    "inference_fps": 5.0,
    "confidence_threshold": 0.5,
    "target_classes": ["person", "car"]
  }'
```

### 6. Connect a WebSocket consumer

```python
import asyncio, websockets, json

async def listen():
    async with websockets.connect("ws://localhost:8000/ws/live") as ws:
        async for raw in ws:
            msg = json.loads(raw)
            print(msg["type"], msg.get("camera_id"))

asyncio.run(listen())
```

First message received is always `state_snapshot` with the current engine state.

### 7. Run tests

```bash
pytest engine/tests/ -v
```

---

## REST API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Status, camera count, WS clients, detector state |
| GET | `/cameras` | Active cameras |
| POST | `/cameras` | Register a camera and start its worker |
| PATCH | `/cameras/{id}` | Update config and hot-reload worker |
| DELETE | `/cameras/{id}` | Stop worker and remove camera |
| GET | `/tracks/{camera_id}` | Current active tracks |
| GET | `/events` | In-memory events (filter: camera_id, status) |
| GET | `/events/{id}` | Single event detail |
| POST | `/analysis/{id}/run` | [Phase 3 stub] Trigger VLM analysis |

Interactive docs: `http://localhost:8000/docs`

---

## WebSocket messages

### `state_snapshot` — sent once on connect

```json
{
  "type": "state_snapshot",
  "cameras": [...],
  "tracks_by_camera": { "cam_01": [...] },
  "open_events": [...]
}
```

### `detection_update` — every processed frame

```json
{
  "type": "detection_update",
  "camera_id": "cam_01",
  "frame_id": 128839,
  "pts_ms": 1742720112456,
  "objects": [
    { "track_id": 27, "class_name": "person", "confidence": 0.94,
      "bbox_xyxy": [412.0, 133.0, 618.0, 701.0] }
  ]
}
```

### `event_update` — on event open or close

```json
{
  "type": "event_update",
  "camera_id": "cam_01",
  "event": {
    "event_id": "evt_cam_01_000027",
    "type": "person_detected",
    "severity": "warning",
    "status": "open",
    "start_pts_ms": 1742720112456,
    "last_update_pts_ms": 1742720112456,
    "track_ids": [27],
    "summary": "New person detected (track #27)"
  },
  "snapshot_ref": "/tmp/ai-engine/snapshots/cam_01/evt_cam_01_000027.jpg"
}
```

`snapshot_ref` is present only on `status=open`.  
BPCameraApp should copy the file immediately — it will be cleaned up by the engine's TTL task.

---

## Implementing Phase 2 — Segmentation

1. Implement `YOLOSegmenter.segment()` or `SAM2Segmenter.segment()` in `engine/segmentation/`.
2. Fill in `_segmentation_trigger()` in `engine/app/main.py`:
   ```python
   async def _segmentation_trigger(frame, event, snapshot_ref):
       track = tracker_manager.get_tracks(frame.camera_id)[0]  # or by track_id
       result = await loop.run_in_executor(None, segmenter.segment, frame, track)
       if result:
           await ws_manager.broadcast_json({
               "type": "segmentation_update", ...
           })
   ```
3. `ArtifactStore.save_mask()` handles file persistence.

## Implementing Phase 3 — VLM Analysis

1. Implement `QwenVLM.analyze_event()` in `engine/analysis/qwen_vlm.py`.
2. Fill in `_vlm_trigger()` in `engine/app/main.py`:
   ```python
   async def _vlm_trigger(event, context):
       result = await vlm.analyze_event(event, context)
       await ws_manager.broadcast_json({
           "type": "analysis_update", ...
       })
   ```
3. The `POST /analysis/{event_id}/run` route is the manual trigger point.
