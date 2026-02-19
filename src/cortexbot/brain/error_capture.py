"""ErrorCapture -- lichtgewicht error logging met deduplicatie en retentie."""

from __future__ import annotations

import json
import re
import traceback
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from loguru import logger

from cortexbot.store.database import Database

# Maximaal aantal warnings in de in-memory buffer
_MAX_WARNING_BUFFER = 200

# Alleen warnings van deze module-prefixes meenemen (voorkomt ruis van externe libs)
_CAPTURE_PREFIXES = ("cortexbot.",)


@dataclass
class _BufferedWarning:
    subsystem: str
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class WarningBuffer:
    """In-memory circulaire buffer voor recente logger.warning() aanroepen.

    Wordt als loguru sink geregistreerd zodat alle subsystemen automatisch
    worden gemonitord door de healer -- zonder dat subsystemen iets hoeven
    te weten van ErrorCapture.
    """

    def __init__(self, maxlen: int = _MAX_WARNING_BUFFER) -> None:
        # deque is thread-safe voor append/pop op CPython
        self._buffer: deque[_BufferedWarning] = deque(maxlen=maxlen)

    def __call__(self, message: Any) -> None:
        """Loguru sink interface -- aangeroepen voor elke WARNING+ log."""
        record = message.record
        module: str = record["name"] or ""
        # Filter op cortexbot modules om externe-lib ruis te vermijden
        if not any(module.startswith(p) for p in _CAPTURE_PREFIXES):
            return
        subsystem = module.split(".")[-1]
        self._buffer.append(_BufferedWarning(
            subsystem=subsystem,
            message=record["message"][:500],
        ))

    def get_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Recente warnings als dicts compatible met error_log schema."""
        recent = list(self._buffer)[-limit:]
        return [
            {
                "id": -(i + 1),  # Negatieve ID om te onderscheiden van DB entries
                "subsystem": w.subsystem,
                "error_type": "Warning",
                "message": w.message,
                "occurrence_count": 1,
                "resolved": 0,
                "timestamp": w.timestamp,
            }
            for i, w in enumerate(reversed(recent))
        ]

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
        self._warning_buffer: WarningBuffer | None = None

    def attach_warning_buffer(self, buf: WarningBuffer) -> None:
        """Koppel een WarningBuffer zodat get_unresolved() ook warnings bevat."""
        self._warning_buffer = buf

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
        """Haal de frequentste onopgeloste errors + recente subsysteem-warnings op."""
        db_errors = await self._db.query(
            "error_log",
            where="resolved = 0",
            order_by="occurrence_count DESC, timestamp DESC",
            limit=limit,
        )
        if self._warning_buffer:
            # Voeg recente warnings toe die nog niet in DB zitten
            db_messages = {e["message"] for e in db_errors}
            buffered = [
                w for w in self._warning_buffer.get_recent(limit=limit)
                if w["message"] not in db_messages
            ]
            combined = db_errors + buffered
            return combined[:limit]
        return db_errors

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
