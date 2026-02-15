"""Session management tool -- laat de agent sessies beheren."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.brain.llm import LLMClient
    from cortexbot.brain.session_manager import SessionManager

# Validatie constanten (zelfde patroon als RestartServer)
_MAX_REASON_LENGTH = 200
_REASON_PATTERN = re.compile(r"^[\w\s\-.,!?:;()/]+$", re.UNICODE)


class ManageSession(Tool):
    name = "manage_session"
    description = (
        "Beheer de huidige sessie. Gebruik 'end_session' om het gesprek af te "
        "sluiten met een samenvatting (hard close). Gebruik 'reset_context' om "
        "de context te resetten maar het gesprek voort te zetten (soft reset). "
        "Handig bij onderwerp-wisselingen of als de context te groot wordt."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(self, session_manager: SessionManager, llm: LLMClient) -> None:
        self._session_manager = session_manager
        self._llm = llm
        # Wordt gezet door Cortex per bericht
        self.active_session_id: str = ""

    async def execute(self, action: str, reason: str = "", **kwargs: Any) -> str:
        if not self.active_session_id:
            return "Geen actieve sessie gevonden."

        # Valideer action
        if action not in ("end_session", "reset_context"):
            return f"Onbekende actie: {action}. Gebruik 'end_session' of 'reset_context'."

        # Valideer en sanitize reason
        reason = reason.strip()
        if reason:
            if len(reason) > _MAX_REASON_LENGTH:
                reason = reason[:_MAX_REASON_LENGTH]
            if not _REASON_PATTERN.match(reason):
                reason = ""

        session_id = self.active_session_id

        if action == "end_session":
            logger.info("Sessie {} wordt afgesloten (reden: {})", session_id, reason or "geen")
            return await self._session_manager.end_session(session_id, reason, self._llm)

        # action == "reset_context"
        logger.info("Context reset voor sessie {} (reden: {})", session_id, reason or "geen")
        return await self._session_manager.reset_context(session_id, reason, self._llm)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["end_session", "reset_context"],
                    "description": (
                        "De actie: 'end_session' sluit het gesprek af (nieuwe sessie "
                        "bij volgend bericht), 'reset_context' wist de context maar "
                        "houdt de sessie actief."
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": "Optionele reden voor de actie.",
                    "maxLength": _MAX_REASON_LENGTH,
                },
            },
            "required": ["action"],
        }
