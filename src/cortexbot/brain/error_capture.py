"""ErrorCapture -- lichtgewicht error logging met deduplicatie en retentie."""

from __future__ import annotations

import json
import re
import traceback
from typing import Any

from loguru import logger

from cortexbot.store.database import Database

# Patronen die gemaskeerd worden in context en stack traces
_SENSITIVE_PATTERNS = re.compile(
    r"(api[_-]?key|token|password|secret|authorization|credential|private[_-]?key)"
    r"\s*[=:]\s*\S+",
    re.IGNORECASE,
)

# Maximaal aantal rijen in error_log
_MAX_ROWS = 1000
_RETENTION_DAYS = 30


class ErrorCapture:
    """Vangt errors op, dedupliceert, en slaat ze op voor cerebellum reflectie."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def capture(
        self,
        subsystem: str,
        error: Exception,
        task_id: str = "",
        context: dict[str, Any] | None = None,
    ) -> None:
        """Sla een error op met deduplicatie op subsystem + error_type (24u window).

        Als dezelfde combinatie al bestaat binnen 24 uur, wordt occurrence_count verhoogd.
        """
        error_type = type(error).__name__
        message = str(error)[:1000]
        stack = traceback.format_exception(type(error), error, error.__traceback__)
        stack_trace = "".join(stack[-5:])  # Laatste 5 frames

        # Sanitize gevoelige data
        safe_context = self._sanitize(json.dumps(context or {}))
        safe_stack = self._sanitize(stack_trace)
        safe_message = self._sanitize(message)

        try:
            # Deduplicatie: check bestaande error met zelfde subsystem + type (24u)
            existing = await self._db.fetch_one(
                "SELECT id, occurrence_count FROM error_log "
                "WHERE subsystem = ? AND error_type = ? AND resolved = 0 "
                "AND timestamp > datetime('now', '-1 day') "
                "ORDER BY timestamp DESC LIMIT 1",
                (subsystem, error_type),
            )

            if existing:
                await self._db.execute(
                    "UPDATE error_log SET occurrence_count = occurrence_count + 1, "
                    "timestamp = datetime('now'), message = ?, stack_trace = ? "
                    "WHERE id = ?",
                    (safe_message, safe_stack, existing["id"]),
                )
                logger.debug(
                    "Error dedup: {}:{} (count={})",
                    subsystem, error_type, existing["occurrence_count"] + 1,
                )
            else:
                await self._db.insert("error_log", {
                    "subsystem": subsystem,
                    "error_type": error_type,
                    "message": safe_message,
                    "task_id": task_id,
                    "context": safe_context,
                    "stack_trace": safe_stack,
                    "resolved": 0,
                    "occurrence_count": 1,
                })
                logger.debug("Error captured: {}:{}", subsystem, error_type)

            # Retentiebeleid: verwijder oude entries als limiet bereikt
            await self._enforce_retention()

        except Exception as e:
            # Error capture mag nooit de hoofdflow breken
            logger.warning("Error capture zelf gefaald: {}", e)

    async def get_unresolved(self, limit: int = 5) -> list[dict[str, Any]]:
        """Haal de frequentste onopgeloste errors op."""
        return await self._db.query(
            "error_log",
            where="resolved = 0",
            order_by="occurrence_count DESC, timestamp DESC",
            limit=limit,
        )

    async def mark_resolved(self, error_id: int, insight_id: str = "") -> None:
        """Markeer een error als opgelost na cerebellum reflectie."""
        await self._db.execute(
            "UPDATE error_log SET resolved = 1, insight_id = ? WHERE id = ?",
            (insight_id, error_id),
        )

    async def _enforce_retention(self) -> None:
        """Verwijder oude en overtollige errors."""
        # Verwijder errors ouder dan retentieperiode
        await self._db.execute(
            "DELETE FROM error_log WHERE timestamp < datetime('now', ?)",
            (f"-{_RETENTION_DAYS} days",),
        )
        # Houd maximaal _MAX_ROWS rijen (verwijder oudste resolved eerst)
        count = await self._db.count("error_log")
        if count > _MAX_ROWS:
            excess = count - _MAX_ROWS
            await self._db.execute(
                "DELETE FROM error_log WHERE id IN ("
                "  SELECT id FROM error_log ORDER BY resolved DESC, timestamp ASC LIMIT ?"
                ")",
                (excess,),
            )

    @staticmethod
    def _sanitize(text: str) -> str:
        """Maskeer gevoelige waarden in tekst."""
        return _SENSITIVE_PATTERNS.sub(
            lambda m: m.group().split("=")[0].split(":")[0] + "=***REDACTED***",
            text,
        )
