"""Server management tools."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.bus.queue import MessageBus
    from cortexbot.store.database import Database

# Maximale lengte en toegestane karakters voor de reden-parameter
_MAX_REASON_LENGTH = 200
_MAX_DELAY_SECONDS = 300
_REASON_PATTERN = re.compile(r"^[\w\s\-.,!?:;()/]+$", re.UNICODE)


class RestartServer(Tool):
    name = "restart_server"
    description = (
        "Herstart de CortexBot server. Gebruik dit na code-wijzigingen of "
        "configuratie-updates. De conversatiecontext wordt bewaard via een "
        "samenvatting die na herstart wordt geladen."
    )
    required_permission = PermissionLevel.ADMIN

    def __init__(
        self,
        restart_event: asyncio.Event,
        db: Database | None = None,
    ) -> None:
        self._restart_event = restart_event
        self._db = db

    async def execute(self, reason: str = "", message: str = "", **kwargs: Any) -> str:
        # Valideer en sanitize de reden
        reason = reason.strip()
        if reason:
            if len(reason) > _MAX_REASON_LENGTH:
                reason = reason[:_MAX_REASON_LENGTH]
            if not _REASON_PATTERN.match(reason):
                reason = ""

        # Sla restart context op zodat de volgende instantie het kan laden
        ctx = self.ctx
        session_id = ctx.session_id if ctx else ""
        source = ctx.source if ctx else ""
        if self._db and session_id:
            # Haal compaction samenvatting op als rijke context
            compaction_summary = ""
            try:
                row = await self._db.fetch_one(
                    "SELECT summary FROM compaction_summaries "
                    "WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
                    (session_id,),
                )
                if row:
                    compaction_summary = row["summary"]
            except Exception:
                pass

            # Bouw samenvatting: expliciete prompt > compaction > reason > fallback
            if message and message.strip():
                summary = message.strip()
            elif compaction_summary:
                summary = compaction_summary
            else:
                summary = reason or "Server herstart"

            try:
                await self._db.insert("restart_context", {
                    "session_id": session_id,
                    "reason": reason or "onbekend",
                    "summary": summary,
                    "source": source,
                    "consumed": 0,
                })
                logger.info("Restart context opgeslagen voor sessie {}", session_id)
            except Exception as e:
                logger.warning("Kon restart context niet opslaan: {}", e)

        self._restart_event.set()
        return (
            f"Server herstart geinitieerd{': ' + reason if reason else ''}. "
            "Even geduld, ik sluit alles netjes af en start opnieuw op. "
            "Dit duurt een paar seconden."
        )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Reden voor de herstart (optioneel, voor logging).",
                    "maxLength": _MAX_REASON_LENGTH,
                },
                "message": {
                    "type": "string",
                    "description": "Bericht/context om door te geven na herstart.",
                },
            },
            "required": [],
        }


class ShutdownServer(Tool):
    """Graceful shutdown met countdown en broadcast naar alle connecties."""

    name = "shutdown_server"
    description = (
        "Sluit de CortexBot server netjes af na een optionele countdown. "
        "Broadcast een afscheids-bericht naar alle actieve connecties. "
        "De countdown is cancelleerbaar via cancel_shutdown. "
        "Alleen beschikbaar voor ADMIN gebruikers."
    )
    required_permission = PermissionLevel.ADMIN

    # Class-level state zodat cancel_shutdown de countdown kan stoppen
    _countdown_task: asyncio.Task[None] | None = None
    _is_shutting_down: bool = False

    def __init__(
        self,
        shutdown_event: asyncio.Event,
        bus: MessageBus,
        db: Database | None = None,
    ) -> None:
        self._shutdown_event = shutdown_event
        self._bus = bus
        self._db = db

    async def execute(
        self,
        reason: str = "",
        delay: int = 0,
        **kwargs: Any,
    ) -> str:
        # Voorkom dubbele shutdown
        if ShutdownServer._is_shutting_down:
            return "Er loopt al een shutdown. Gebruik cancel_shutdown om deze te annuleren."

        # Valideer reason
        reason = reason.strip()
        if reason:
            if len(reason) > _MAX_REASON_LENGTH:
                reason = reason[:_MAX_REASON_LENGTH]
            if not _REASON_PATTERN.match(reason):
                return (
                    f"Ongeldige reden: alleen letters, cijfers, spaties en "
                    f"basis-leestekens zijn toegestaan (max {_MAX_REASON_LENGTH} tekens)."
                )

        # Valideer delay
        if not isinstance(delay, int):
            try:
                delay = int(delay)
            except (ValueError, TypeError):
                return "Ongeldige delay: geef een geheel getal in seconden (0-300)."
        delay = max(0, min(delay, _MAX_DELAY_SECONDS))

        ShutdownServer._is_shutting_down = True
        reason_text = reason or "geen reden opgegeven"

        if delay > 0:
            # Start countdown als async task
            ShutdownServer._countdown_task = asyncio.create_task(
                self._countdown(delay, reason_text)
            )
            logger.info("Shutdown countdown gestart: {}s (reden: {})", delay, reason_text)
            return (
                f"Shutdown gestart met {delay}s countdown (reden: {reason_text}). "
                f"Gebruik cancel_shutdown om te annuleren."
            )
        else:
            # Direct shutdown
            await self._broadcast(
                f"CortexBot wordt nu afgesloten. Reden: {reason_text}"
            )
            logger.info("Directe shutdown (reden: {})", reason_text)
            self._shutdown_event.set()
            return f"Server wordt afgesloten. Reden: {reason_text}"

    async def _countdown(self, delay: int, reason: str) -> None:
        """Voer de countdown uit met broadcast-updates."""
        try:
            # Initieel broadcast
            await self._broadcast(
                f"CortexBot shutdown over {delay} seconden. Reden: {reason}"
            )

            remaining = delay
            # Broadcast bij specifieke intervallen
            broadcast_at = {60, 30, 10, 5, 3, 2, 1}

            while remaining > 0:
                await asyncio.sleep(1)
                remaining -= 1
                if remaining in broadcast_at:
                    await self._broadcast(
                        f"Shutdown over {remaining} seconde{'n' if remaining != 1 else ''}..."
                    )

            # Definitieve shutdown
            await self._broadcast("CortexBot wordt nu afgesloten. Tot ziens!")
            self._shutdown_event.set()

        except asyncio.CancelledError:
            ShutdownServer._is_shutting_down = False
            ShutdownServer._countdown_task = None
            await self._broadcast("Shutdown is geannuleerd.")
            logger.info("Shutdown countdown geannuleerd")

    async def _broadcast(self, message: str) -> None:
        """Stuur een bericht naar alle geregistreerde adapter queues."""
        from cortexbot.bus.events import OutboundMessage

        for adapter_id in list(self._bus._adapter_queues.keys()):
            msg = OutboundMessage(
                content=message,
                source=adapter_id,
                notification_type="system_info",
            )
            await self._bus.publish_outbound(msg)
        logger.debug("Broadcast: {}", message)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Reden voor de shutdown.",
                    "maxLength": _MAX_REASON_LENGTH,
                },
                "delay": {
                    "type": "integer",
                    "description": "Countdown in seconden voor de shutdown (0-300, default 0 = direct).",
                    "minimum": 0,
                    "maximum": _MAX_DELAY_SECONDS,
                },
            },
            "required": [],
        }


class CancelShutdown(Tool):
    """Annuleer een lopende shutdown countdown."""

    name = "cancel_shutdown"
    description = (
        "Annuleer een actieve shutdown countdown. Werkt alleen als er een "
        "shutdown met delay loopt. Alleen beschikbaar voor ADMIN gebruikers."
    )
    required_permission = PermissionLevel.ADMIN

    async def execute(self, **kwargs: Any) -> str:
        if not ShutdownServer._is_shutting_down:
            return "Er is geen actieve shutdown om te annuleren."

        task = ShutdownServer._countdown_task
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            # Reset state hier ook voor het geval de task's handler niet draaide
            ShutdownServer._is_shutting_down = False
            ShutdownServer._countdown_task = None
            return "Shutdown countdown is geannuleerd."

        # Shutdown was direct (geen countdown), kan niet meer geannuleerd worden
        return "De shutdown is al in gang gezet en kan niet meer geannuleerd worden."

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "required": [],
        }
