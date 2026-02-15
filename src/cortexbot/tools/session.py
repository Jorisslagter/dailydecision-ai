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
    from cortexbot.store.database import Database

# Validatie constanten (zelfde patroon als RestartServer)
_MAX_REASON_LENGTH = 200
_REASON_PATTERN = re.compile(r"^[\w\s\-.,!?:;()/]+$", re.UNICODE)


class ManageSession(Tool):
    name = "manage_session"
    description = (
        "Beheer sessies. Acties: 'end_session' sluit het huidige gesprek af, "
        "'reset_context' reset de context maar houdt de sessie actief, "
        "'clear_all' verwijdert ALLE sessies en conversatiegeschiedenis (clean slate)."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(self, session_manager: SessionManager, llm: LLMClient, db: Database | None = None) -> None:
        self._session_manager = session_manager
        self._llm = llm
        self._db = db
        # Wordt gezet door Cortex per bericht
        self.active_session_id: str = ""

    async def execute(self, action: str, reason: str = "", **kwargs: Any) -> str:
        # Valideer action
        valid_actions = ("end_session", "reset_context", "clear_all")
        if action not in valid_actions:
            return f"Onbekende actie: {action}. Gebruik een van: {', '.join(valid_actions)}."

        # Valideer en sanitize reason
        reason = reason.strip()
        if reason:
            if len(reason) > _MAX_REASON_LENGTH:
                reason = reason[:_MAX_REASON_LENGTH]
            if not _REASON_PATTERN.match(reason):
                reason = ""

        if action == "clear_all":
            return await self._clear_all_sessions(reason)

        if not self.active_session_id:
            return "Geen actieve sessie gevonden."

        session_id = self.active_session_id

        if action == "end_session":
            logger.info("Sessie {} wordt afgesloten (reden: {})", session_id, reason or "geen")
            return await self._session_manager.end_session(session_id, reason, self._llm)

        # action == "reset_context"
        logger.info("Context reset voor sessie {} (reden: {})", session_id, reason or "geen")
        return await self._session_manager.reset_context(session_id, reason, self._llm)

    async def _clear_all_sessions(self, reason: str) -> str:
        """Verwijder alle sessies, conversatiegeschiedenis en summaries."""
        if not self._db:
            return "Error: database niet beschikbaar voor clear_all."

        # Cancel lopende compaction tasks
        await self._session_manager.cancel_pending_compactions()

        # Tel bestaande sessies voor feedback
        session_count = await self._db.count("sessions")
        message_count = await self._db.count("conversation_history")

        if session_count == 0:
            return "Er zijn geen sessies om te verwijderen."

        # Verwijder alle sessie-gerelateerde data
        await self._db.execute("DELETE FROM conversation_history")
        await self._db.execute("DELETE FROM compaction_summaries")
        await self._db.execute("DELETE FROM session_summaries")
        await self._db.execute("DELETE FROM sessions")

        logger.info(
            "Alle sessies gewist: {} sessies, {} berichten (reden: {})",
            session_count, message_count, reason or "geen",
        )
        return (
            f"Alle sessies gewist: {session_count} sessie(s) en "
            f"{message_count} bericht(en) verwijderd. Clean slate."
        )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["end_session", "reset_context", "clear_all"],
                    "description": (
                        "De actie: 'end_session' sluit het gesprek af, "
                        "'reset_context' wist de context maar houdt de sessie actief, "
                        "'clear_all' verwijdert ALLE sessies en berichten."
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
