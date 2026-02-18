"""Known failures registry -- voorkomt herhaalde pogingen naar bekende falende tools.

Write-through cache: SQLite is de source of truth, in-memory cache voor snelheid.
Na 3 failures wordt een tool+target combinatie als 'known failure' gemarkeerd.
TTL: 7 dagen, daarna automatisch verlopen.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from cortexbot.store.database import Database

_TTL_DAYS = 7
_FAILURE_THRESHOLD = 3


class FailureRegistry:
    """Registreert en checkt known failures voor tool calls."""

    def __init__(self, db: Database, max_cache_size: int = 500) -> None:
        self._db = db
        self._cache: dict[str, tuple[str, int]] = {}  # pattern -> (error_summary, count)
        self._max_cache_size = max_cache_size
        self._loaded = False

    async def _ensure_loaded(self) -> None:
        """Laad cache vanuit SQLite (eenmalig, lazy)."""
        if self._loaded:
            return
        cutoff = (datetime.now(timezone.utc) - timedelta(days=_TTL_DAYS)).isoformat()
        rows = await self._db.query(
            "known_failures",
            where="last_failed > ?",
            params=(cutoff,),
        )
        for row in rows:
            self._cache[row["pattern"]] = (row["error_summary"], row["failure_count"])
        self._loaded = True

    async def check(self, tool_name: str, arguments: dict[str, Any]) -> str | None:
        """Return warning string als known failure, of None."""
        await self._ensure_loaded()
        pattern = self._make_pattern(tool_name, arguments)
        entry = self._cache.get(pattern)
        if entry and entry[1] >= _FAILURE_THRESHOLD:
            return (
                f"KNOWN FAILURE ({entry[1]}x eerder mislukt): {entry[0]}. "
                "Overweeg een andere aanpak."
            )
        return None

    async def record_failure(self, tool_name: str, arguments: dict[str, Any], error: str) -> None:
        """Registreer een failure. Na threshold wordt het known."""
        await self._ensure_loaded()
        pattern = self._make_pattern(tool_name, arguments)
        error_summary = error[:200]

        # Update cache
        existing = self._cache.get(pattern)
        new_count = (existing[1] + 1) if existing else 1
        self._cache[pattern] = (error_summary, new_count)

        # Evict oldest entries als cache te groot wordt
        if len(self._cache) > self._max_cache_size:
            # Verwijder entries met laagste count
            sorted_entries = sorted(self._cache.items(), key=lambda x: x[1][1])
            for key, _ in sorted_entries[: len(self._cache) - self._max_cache_size]:
                del self._cache[key]

        # Write-through naar SQLite
        now = datetime.now(timezone.utc).isoformat()
        await self._db.execute(
            "INSERT INTO known_failures (pattern, error_summary, failure_count, last_failed) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(pattern) DO UPDATE SET "
            "error_summary = excluded.error_summary, "
            "failure_count = failure_count + 1, "
            "last_failed = excluded.last_failed",
            (pattern, error_summary, 1, now),
        )

        if new_count == _FAILURE_THRESHOLD:
            logger.info("Known failure geregistreerd: {} ({}x)", pattern, new_count)

    async def clear_failure(self, tool_name: str, arguments: dict[str, Any]) -> None:
        """Verwijder known failure bij succesvolle executie."""
        pattern = self._make_pattern(tool_name, arguments)
        if pattern in self._cache:
            del self._cache[pattern]
            await self._db.execute(
                "DELETE FROM known_failures WHERE pattern = ?", (pattern,),
            )
            logger.debug("Known failure gewist: {}", pattern)

    @staticmethod
    def _make_pattern(tool_name: str, arguments: dict[str, Any]) -> str:
        """Maak een pattern van tool+target (hergebruikt ProgressTracker logica)."""
        target = (
            arguments.get("path")
            or arguments.get("url", "")[:80]
            or arguments.get("command", "")[:60]
        )
        if not target:
            target = arguments.get("query", "")[:60]
        if not target:
            action = arguments.get("action", "")
            name = arguments.get("name") or arguments.get("id") or arguments.get("subject", "")
            if action:
                target = f"{action}:{name[:30]}" if name else action
        if not target:
            target = "_"
        return f"{tool_name}:{target}"
