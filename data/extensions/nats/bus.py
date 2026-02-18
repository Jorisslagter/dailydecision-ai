"""NatsBus -- async NATS verbinding + pub/sub + request/reply."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from loguru import logger

_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

import _nats_state as nats_state


class NatsBus:
    """Beheert de NATS verbinding voor een node.

    Subjects:
        cortex.mesh.heartbeat.{node_id}  -- periodieke status (elke 30s)
        cortex.mesh.online.{node_id}     -- node is online gekomen
        cortex.mesh.offline.{node_id}    -- node gaat offline
        cortex.task.{node_id}            -- inkomende taak (request/reply)
        cortex.broadcast                 -- broadcast aan alle nodes
    """

    def __init__(
        self,
        node_id: str,
        nats_url: str,
        heartbeat_interval: int = 30,
        heartbeat_data_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._node_id = node_id
        self._nats_url = nats_url
        self._heartbeat_interval = heartbeat_interval
        self._heartbeat_data_fn = heartbeat_data_fn
        self._nc: Any = None  # nats.aio.client.Client
        self._subs: list[Any] = []
        self._heartbeat_task: asyncio.Task | None = None
        self._task_handlers: dict[str, Callable] = {}
        self._broadcast_handlers: dict[str, list[Callable]] = {}

    # ------------------------------------------------------------------ connect

    async def connect(self) -> None:
        """Verbind met NATS en start heartbeat + subscriptions."""
        import nats

        self._nc = await nats.connect(
            self._nats_url,
            error_cb=self._on_error,
            reconnected_cb=self._on_reconnect,
            disconnected_cb=self._on_disconnect,
        )

        # Subscribe op inkomende taken voor deze node
        sub = await self._nc.subscribe(
            f"cortex.task.{self._node_id}", cb=self._handle_task
        )
        self._subs.append(sub)

        # Subscribe op broadcast
        sub = await self._nc.subscribe("cortex.broadcast", cb=self._handle_broadcast)
        self._subs.append(sub)

        # Subscribe op heartbeats van alle nodes → update known_nodes
        sub = await self._nc.subscribe("cortex.mesh.heartbeat.*", cb=self._handle_heartbeat)
        self._subs.append(sub)

        # Subscribe op online/offline events
        sub = await self._nc.subscribe("cortex.mesh.online.*", cb=self._handle_online)
        self._subs.append(sub)
        sub = await self._nc.subscribe("cortex.mesh.offline.*", cb=self._handle_offline)
        self._subs.append(sub)

        # Meld online
        await self._publish_raw(f"cortex.mesh.online.{self._node_id}", {"status": "online"})

        # Start heartbeat loop
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        logger.info("NATS verbonden: {} als '{}'", self._nats_url, self._node_id)

    # ------------------------------------------------------------------ publish

    async def publish(self, subject: str, payload: Any) -> None:
        """Publiceer een event op een subject."""
        await self._publish_raw(subject, payload)

    async def broadcast(self, payload: Any) -> None:
        """Stuur een bericht naar alle nodes."""
        await self._publish_raw("cortex.broadcast", payload)

    async def _publish_raw(self, subject: str, payload: Any) -> None:
        if not self._nc or not self._nc.is_connected:
            logger.warning("NATS niet verbonden, publish overgeslagen: {}", subject)
            return
        data = json.dumps({
            "from": self._node_id,
            "ts": time.time(),
            "payload": payload,
        }).encode()
        await self._nc.publish(subject, data)

    # ------------------------------------------------------------------ request

    async def request(
        self, target_node_id: str, payload: Any, timeout: float | None = None
    ) -> dict[str, Any]:
        """Stuur een taak-request naar een specifieke node en wacht op antwoord."""
        import nats.errors

        if not self._nc or not self._nc.is_connected:
            raise RuntimeError("NATS niet verbonden")

        timeout = timeout or nats_state.task_timeout
        data = json.dumps({
            "from": self._node_id,
            "ts": time.time(),
            "payload": payload,
        }).encode()

        try:
            msg = await self._nc.request(
                f"cortex.task.{target_node_id}", data, timeout=float(timeout)
            )
            return json.loads(msg.data)
        except nats.errors.NoRespondersError:
            raise RuntimeError(f"Node '{target_node_id}' niet bereikbaar (geen responders)")
        except asyncio.TimeoutError:
            raise RuntimeError(f"Timeout na {timeout}s wachten op '{target_node_id}'")

    # ------------------------------------------------------------------ close

    async def close(self) -> None:
        """Meld offline, annuleer heartbeat en sluit verbinding."""
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass

        if self._nc and self._nc.is_connected:
            try:
                await self._publish_raw(
                    f"cortex.mesh.offline.{self._node_id}", {"status": "offline"}
                )
                await asyncio.sleep(0.1)  # Geef NATS tijd om te flushen
                await self._nc.drain()
            except Exception as e:
                logger.debug("NATS close fout (genegeerd): {}", e)

        self._nc = None
        logger.info("NATS verbinding gesloten voor '{}'", self._node_id)

    # ------------------------------------------------------------------ task handlers

    def register_task_handler(self, tool_name: str, handler: Callable) -> None:
        """Registreer een handler voor inkomende taakrequests."""
        self._task_handlers[tool_name] = handler

    def register_broadcast_handler(self, event_type: str, handler: Callable) -> None:
        """Registreer een handler voor broadcasts met een specifiek type."""
        self._broadcast_handlers.setdefault(event_type, []).append(handler)

    # ------------------------------------------------------------------ internal

    async def _heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            data: dict[str, Any] = {"status": "online"}
            if self._heartbeat_data_fn:
                try:
                    extra = self._heartbeat_data_fn()
                    if extra:
                        data.update(extra)
                except Exception:
                    pass
            try:
                await self._publish_raw(f"cortex.mesh.heartbeat.{self._node_id}", data)
            except Exception as e:
                logger.debug("Heartbeat fout: {}", e)

    async def _handle_task(self, msg: Any) -> None:
        """Verwerk een inkomende taak en stuur antwoord terug."""
        try:
            envelope = json.loads(msg.data)
            payload = envelope.get("payload", {})
            tool_name = payload.get("tool", "")
            args = payload.get("args", {})
            sender = envelope.get("from", "?")

            logger.info("NATS taak van '{}': tool={}", sender, tool_name)

            handler = self._task_handlers.get(tool_name)
            if not handler:
                reply = {"success": False, "error": f"Tool '{tool_name}' niet beschikbaar"}
            else:
                result = await handler(**args) if asyncio.iscoroutinefunction(handler) else handler(**args)
                reply = {"success": True, "result": result}

        except Exception as e:
            logger.exception("Fout bij verwerken NATS taak")
            reply = {"success": False, "error": str(e)}

        if msg.reply:
            await msg.respond(json.dumps(reply).encode())

    async def _handle_broadcast(self, msg: Any) -> None:
        try:
            envelope = json.loads(msg.data)
            sender = envelope.get("from", "?")
            payload = envelope.get("payload", {})
            if sender == self._node_id:
                return  # Eigen broadcast overslaan
            event_type = payload.get("type", "")
            logger.debug("NATS broadcast van '{}': type={}", sender, event_type or "(geen type)")
            handlers = self._broadcast_handlers.get(event_type, [])
            for handler in handlers:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(**payload)
                    else:
                        handler(**payload)
                except Exception as e:
                    logger.warning("Broadcast handler fout (type={}): {}", event_type, e)
        except Exception:
            pass

    async def _handle_heartbeat(self, msg: Any) -> None:
        try:
            envelope = json.loads(msg.data)
            sender = envelope.get("from", "?")
            if sender and sender != self._node_id:
                nats_state.known_nodes[sender] = {
                    **envelope.get("payload", {}),
                    "_last_seen": time.time(),
                    "_from": sender,
                }
        except Exception:
            pass

    async def _handle_online(self, msg: Any) -> None:
        try:
            envelope = json.loads(msg.data)
            sender = envelope.get("from", "?")
            if sender and sender != self._node_id:
                logger.info("NATS: node '{}' is online", sender)
                nats_state.known_nodes.setdefault(sender, {})["_last_seen"] = time.time()
                nats_state.known_nodes[sender]["status"] = "online"
        except Exception:
            pass

    async def _handle_offline(self, msg: Any) -> None:
        try:
            envelope = json.loads(msg.data)
            sender = envelope.get("from", "?")
            if sender and sender != self._node_id:
                logger.info("NATS: node '{}' is offline gegaan", sender)
                if sender in nats_state.known_nodes:
                    nats_state.known_nodes[sender]["status"] = "offline"
        except Exception:
            pass

    # ------------------------------------------------------------------ callbacks

    async def _on_error(self, exc: Exception) -> None:
        logger.warning("NATS fout: {}", exc)

    async def _on_reconnect(self) -> None:
        logger.info("NATS herverbonden: {}", self._nats_url)
        await self._publish_raw(f"cortex.mesh.online.{self._node_id}", {"status": "online"})

    async def _on_disconnect(self) -> None:
        logger.warning("NATS verbinding verbroken")
