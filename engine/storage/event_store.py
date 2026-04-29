"""
[DISABLED — debug-only, not wired into the active pipeline]

EventStore — optional SQLite persistence for closed events.

This module is intentionally NOT imported by context.py or main.py.
BPCameraApp is the system of record.  The engine is runtime-only and
does not own event history.

To re-enable for local debugging:
  1. Import EventStore in engine/app/context.py and instantiate it.
  2. Call event_store.initialize() in the lifespan startup block.
  3. Call event_store.upsert(event) for each closed event in process_frame().
  4. Call event_store.close() in the lifespan shutdown block.

This file is kept in the repo only so the schema and the integration path
are not lost.  Do NOT add database persistence back into the primary
processing pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from typing import Optional

from ..core.types import Event

logger = logging.getLogger(__name__)

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS events (
    event_id           TEXT PRIMARY KEY,
    camera_id          TEXT    NOT NULL,
    type               TEXT    NOT NULL,
    severity           TEXT    NOT NULL,
    status             TEXT    NOT NULL,
    start_pts_ms       INTEGER NOT NULL,
    last_update_pts_ms INTEGER NOT NULL,
    track_ids          TEXT    NOT NULL,
    summary            TEXT,
    created_at         INTEGER DEFAULT (CAST(strftime('%s','now') AS INTEGER) * 1000)
)
"""

_UPSERT = """
INSERT OR REPLACE INTO events
    (event_id, camera_id, type, severity, status,
     start_pts_ms, last_update_pts_ms, track_ids, summary)
VALUES (?,?,?,?,?,?,?,?,?)
"""


class EventStore:
    """Optional SQLite event sink for local debugging only."""

    def __init__(self, db_path: str = "engine_debug.db") -> None:
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None

    def initialize(self) -> None:
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_CREATE_TABLE)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_camera ON events(camera_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_status ON events(status)"
        )
        self._conn.commit()
        logger.warning(
            "EventStore (debug) initialised: %s — "
            "NOT for production use; BPCameraApp is the system of record.",
            self.db_path,
        )

    def upsert(self, event: Event) -> None:
        if self._conn is None:
            return
        try:
            self._conn.execute(
                _UPSERT,
                (
                    event.event_id, event.camera_id, event.type,
                    event.severity, event.status,
                    event.start_pts_ms, event.last_update_pts_ms,
                    json.dumps(event.track_ids), event.summary,
                ),
            )
            self._conn.commit()
        except Exception as exc:
            logger.error("EventStore.upsert failed for %s: %s", event.event_id, exc)

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
