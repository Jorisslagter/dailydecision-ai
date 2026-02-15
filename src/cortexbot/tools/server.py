"""Server management tools."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.store.database import Database

# Maximale lengte en toegestane karakters voor de reden-parameter
_MAX_REASON_LENGTH = 200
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
        # Wordt gezet door Cortex voor restart context
        self.active_session_id: str = ""
        self.active_source: str = ""

    async def execute(self, reason: str = "", message: str = "", **kwargs: Any) -> str:
        # Valideer en sanitize de reden
        reason = reason.strip()
        if reason:
            if len(reason) > _MAX_REASON_LENGTH:
                reason = reason[:_MAX_REASON_LENGTH]
            if not _REASON_PATTERN.match(reason):
                reason = ""

        # Sla restart context op zodat de volgende instantie het kan laden
        if self._db and self.active_session_id:
            summary = message.strip() if message else reason or "Server herstart"
            try:
                await self._db.insert("restart_context", {
                    "session_id": self.active_session_id,
                    "reason": reason or "onbekend",
                    "summary": summary,
                    "source": self.active_source,
                    "consumed": 0,
                })
                logger.info("Restart context opgeslagen voor sessie {}", self.active_session_id)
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
