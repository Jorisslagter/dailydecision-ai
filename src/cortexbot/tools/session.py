"""Session management tool -- laat de agent sessies beheren."""

from __future__ import annotations

import json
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

# Maximale berichten bij view_session om context window te beschermen
_MAX_VIEW_MESSAGES = 30


class ManageSession(Tool):
    name = "manage_session"
    description = (
        "Beheer en bekijk sessies. Acties: "
        "'list_sessions' toont alle actieve sessies (ook van andere connections), "
        "'view_session' bekijk recente berichten van een specifieke sessie (session_id vereist), "
        "'end_session' sluit het huidige gesprek af, "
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

    async def execute(self, action: str, reason: str = "", session_id: str = "", limit: int = 20, **kwargs: Any) -> str:
        # Valideer action
        valid_actions = ("end_session", "reset_context", "clear_all", "list_sessions", "view_session")
        if action not in valid_actions:
            return f"Onbekende actie: {action}. Gebruik een van: {', '.join(valid_actions)}."

        # Read-only acties
        if action == "list_sessions":
            return await self._list_sessions()

        if action == "view_session":
            if not session_id:
                return "session_id is vereist voor view_session."
            return await self._view_session(session_id, min(limit, _MAX_VIEW_MESSAGES))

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

        active_id = self.active_session_id

        if action == "end_session":
            logger.info("Sessie {} wordt afgesloten (reden: {})", active_id, reason or "geen")
            return await self._session_manager.end_session(active_id, reason, self._llm)

        # action == "reset_context"
        logger.info("Context reset voor sessie {} (reden: {})", active_id, reason or "geen")
        return await self._session_manager.reset_context(active_id, reason, self._llm)

    async def _list_sessions(self) -> str:
        """Toon alle actieve sessies met bron en recente activiteit."""
        if not self._db:
            return "Error: database niet beschikbaar."

        rows = await self._db.query(
            "sessions",
            where="status = 'active'",
            order_by="last_active DESC",
            limit=20,
        )
        if not rows:
            return "Geen actieve sessies gevonden."

        lines = [f"Actieve sessies ({len(rows)}):"]
        for r in rows:
            meta = {}
            if r.get("metadata"):
                try:
                    meta = json.loads(r["metadata"])
                except (json.JSONDecodeError, TypeError):
                    pass
            reply_to = meta.get("reply_to", "")
            source_label = r.get("source", "?")
            if reply_to:
                source_label += f"/{reply_to}"
            lines.append(
                f"  - {r['id']} | {source_label} | user={r.get('user_id', '?')} | "
                f"{r.get('message_count', 0)} berichten | laatst actief: {r.get('last_active', '?')}"
            )
        return "\n".join(lines)

    async def _view_session(self, session_id: str, limit: int) -> str:
        """Bekijk recente berichten van een sessie."""
        if not self._db:
            return "Error: database niet beschikbaar."

        # Haal sessie-info op
        session = await self._db.fetch_one(
            "SELECT id, source, user_id, status, last_active FROM sessions WHERE id = ?",
            (session_id,),
        )
        if not session:
            return f"Sessie '{session_id}' niet gevonden. Gebruik list_sessions om beschikbare sessies te zien."

        # Haal recente berichten op (alleen user/assistant, geen tool-resultaten)
        cursor = await self._db.db.execute(
            "SELECT role, content, created_at FROM conversation_history "
            "WHERE session_id = ? AND is_compacted = 0 AND role IN ('user', 'assistant') "
            "ORDER BY created_at DESC LIMIT ?",
            (session_id, limit),
        )
        rows = [dict(r) for r in await cursor.fetchall()]
        rows.reverse()  # chronologische volgorde

        header = (
            f"Sessie {session['id']} ({session.get('source', '?')}) | "
            f"status={session.get('status', '?')} | laatst actief: {session.get('last_active', '?')}"
        )

        if not rows:
            return f"{header}\nGeen berichten gevonden."

        lines = [header, ""]
        for r in rows:
            role = r["role"].upper()
            content = r["content"] or ""
            # Truncate lange berichten
            if len(content) > 500:
                content = content[:500] + "... [afgekapt]"
            lines.append(f"[{r.get('created_at', '?')}] {role}: {content}")

        return "\n".join(lines)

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
                    "enum": ["list_sessions", "view_session", "end_session", "reset_context", "clear_all"],
                    "description": (
                        "De actie: 'list_sessions' toont alle actieve sessies, "
                        "'view_session' bekijk berichten van een sessie (session_id vereist), "
                        "'end_session' sluit het gesprek af, "
                        "'reset_context' wist de context maar houdt de sessie actief, "
                        "'clear_all' verwijdert ALLE sessies en berichten."
                    ),
                },
                "session_id": {
                    "type": "string",
                    "description": "Sessie-ID voor view_session. Gebruik list_sessions om IDs te vinden.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Aantal berichten om te tonen bij view_session (standaard 20, max 30).",
                    "default": 20,
                },
                "reason": {
                    "type": "string",
                    "description": "Optionele reden voor end_session, reset_context of clear_all.",
                    "maxLength": _MAX_REASON_LENGTH,
                },
            },
            "required": ["action"],
        }
