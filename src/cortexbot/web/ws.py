"""WebSocket hub -- broadcast real-time events naar verbonden clients."""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING, Any, Callable, Coroutine

import aiohttp
from aiohttp import web
from loguru import logger

if TYPE_CHECKING:
    pass

# Type voor de chat message callback
ChatCallback = Callable[[str, str, str], Coroutine[Any, Any, None]]

# Channels die throttled worden (max N events per seconde)
_THROTTLE_CHANNELS: dict[str, int] = {
    "tokens": 20,  # max 20 token events/s per client
}


class WebSocketHub:
    """Beheert WebSocket verbindingen en broadcast events per channel."""

    def __init__(self) -> None:
        self._clients: set[web.WebSocketResponse] = set()
        # Per-client channel subscriptions (None = alle channels)
        self._subscriptions: dict[web.WebSocketResponse, set[str] | None] = {}
        # Throttle state per client per channel
        self._throttle: dict[tuple[int, str], float] = {}
        # Chat message callback (gezet door DashboardServer)
        self._on_chat: ChatCallback | None = None

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        """WebSocket handler voor /ws endpoint."""
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)

        self._clients.add(ws)
        self._subscriptions[ws] = None  # default: alle channels
        logger.debug("Dashboard WS client verbonden (totaal: {})", len(self._clients))

        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await self._handle_client_message(ws, msg.data)
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.debug("WS error: {}", ws.exception())
        finally:
            self._clients.discard(ws)
            self._subscriptions.pop(ws, None)
            # Cleanup throttle entries
            ws_id = id(ws)
            self._throttle = {k: v for k, v in self._throttle.items() if k[0] != ws_id}
            logger.debug("Dashboard WS client disconnected (totaal: {})", len(self._clients))

        return ws

    async def _handle_client_message(self, ws: web.WebSocketResponse, data: str) -> None:
        """Verwerk client berichten (subscribe/unsubscribe/chat)."""
        try:
            msg = json.loads(data)
        except json.JSONDecodeError:
            return

        action = msg.get("action")
        if action == "subscribe":
            channels = msg.get("channels")
            if isinstance(channels, list):
                self._subscriptions[ws] = set(channels)
        elif action == "unsubscribe":
            self._subscriptions[ws] = None  # terug naar alle channels
        elif action == "chat":
            await self._handle_chat(ws, msg)

    def broadcast(self, channel: str, data: Any) -> None:
        """Broadcast een event naar alle gesubscribede clients.

        Fire-and-forget: errors worden gelogd maar stoppen de caller niet.
        """
        if not self._clients:
            return

        frame = json.dumps(
            {"channel": channel, "data": data, "ts": time.time()},
            default=str,
        )

        now = time.monotonic()
        max_rate = _THROTTLE_CHANNELS.get(channel)

        for ws in list(self._clients):
            # Channel filter
            subs = self._subscriptions.get(ws)
            if subs is not None and channel not in subs:
                continue

            # Throttle check
            if max_rate:
                key = (id(ws), channel)
                last = self._throttle.get(key, 0)
                if now - last < 1.0 / max_rate:
                    continue
                self._throttle[key] = now

            try:
                asyncio.get_event_loop().call_soon(
                    lambda w=ws, f=frame: asyncio.ensure_future(self._safe_send(w, f))
                )
            except Exception:
                pass

    async def _safe_send(self, ws: web.WebSocketResponse, data: str) -> None:
        """Stuur data, verwijder client bij fout."""
        try:
            await ws.send_str(data)
        except (ConnectionResetError, RuntimeError):
            self._clients.discard(ws)
            self._subscriptions.pop(ws, None)

    async def _handle_chat(self, ws: web.WebSocketResponse, msg: dict[str, Any]) -> None:
        """Forward een chatbericht naar de WebAdapter via de callback."""
        if not self._on_chat:
            logger.debug("Chat bericht ontvangen maar geen handler geregistreerd")
            return

        content = msg.get("content", "")
        session_id = msg.get("session_id", "")
        client_id = str(id(ws))

        if not content or not session_id:
            return

        try:
            await self._on_chat(client_id, content, session_id)
        except Exception as e:
            logger.error("Chat handler fout: {}", e)

    async def close_all(self) -> None:
        """Sluit alle verbindingen."""
        for ws in list(self._clients):
            try:
                await ws.close()
            except Exception:
                pass
        self._clients.clear()
        self._subscriptions.clear()
