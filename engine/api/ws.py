"""
WebSocket connection manager.

Maintains the list of active WebSocket clients and provides a single
broadcast_json() method used by the processing pipeline.

Design choices:
  - Dead connections are detected during broadcast (send throws) and pruned
    in the same pass.  This avoids a separate heartbeat goroutine and keeps
    the connection list accurate without overhead.
  - broadcast_json() is async so it integrates naturally with the asyncio
    event loop.  Under high client counts the sequential sends could become
    a bottleneck; replace with asyncio.gather() if that becomes necessary.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manages all active /ws/live WebSocket connections."""

    def __init__(self) -> None:
        self._connections: list[WebSocket] = []

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.append(websocket)
        logger.info(
            "WS client connected — total clients: %d", len(self._connections)
        )

    def disconnect(self, websocket: WebSocket) -> None:
        try:
            self._connections.remove(websocket)
        except ValueError:
            pass
        logger.info(
            "WS client disconnected — remaining: %d", len(self._connections)
        )

    # ------------------------------------------------------------------
    # Broadcasting
    # ------------------------------------------------------------------

    async def broadcast_json(self, message: dict[str, Any]) -> None:
        """
        Send a JSON message to every connected client.

        Connections that throw during send are marked dead and removed.
        """
        dead: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(message)
            except Exception as exc:
                logger.debug("WS send failed (pruning client): %s", exc)
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def connection_count(self) -> int:
        return len(self._connections)
