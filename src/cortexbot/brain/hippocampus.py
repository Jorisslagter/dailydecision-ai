"""Hippocampus -- 3-laags geheugen systeem met librarian promotie."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from typing import Any

from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.types import Memory
from cortexbot.store.database import Database


class Hippocampus:
    """Geheugen beheer: working (dict), short_term (SQLite+TTL), long_term (SQLite)."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self._settings = settings
        self._db = db
        self._working: dict[str, Any] = {}

    # --- Working Memory (vluchtig, per sessie) ---

    def working_set(self, key: str, value: Any) -> None:
        self._working[key] = value

    def working_get(self, key: str, default: Any = None) -> Any:
        return self._working.get(key, default)

    def working_clear(self) -> None:
        self._working.clear()

    # --- Short-term Memory ---

    async def store_short_term(
        self,
        content: str,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Sla een herinnering op in short-term geheugen met TTL."""
        memory_id = uuid.uuid4().hex[:12]
        expires_at = datetime.now() + timedelta(hours=self._settings.short_term_ttl_hours)

        await self._db.insert("memories", {
            "id": memory_id,
            "content": content,
            "layer": "short_term",
            "importance": importance,
            "access_count": 0,
            "expires_at": expires_at.isoformat(),
            "metadata": json.dumps(metadata or {}),
        })
        logger.debug("Short-term memory opgeslagen: {}", memory_id)
        return memory_id

    async def store_long_term(
        self,
        content: str,
        importance: float = 0.8,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Sla een herinnering op in long-term geheugen (permanent)."""
        memory_id = uuid.uuid4().hex[:12]

        await self._db.insert("memories", {
            "id": memory_id,
            "content": content,
            "layer": "long_term",
            "importance": importance,
            "access_count": 0,
            "expires_at": None,
            "metadata": json.dumps(metadata or {}),
        })
        logger.debug("Long-term memory opgeslagen: {}", memory_id)
        return memory_id

    # --- Recall ---

    async def recall(self, query: str, limit: int = 5) -> list[Memory]:
        """Zoek relevante herinneringen (simpele keyword search)."""
        # Verwijder eerst verlopen short-term memories
        await self._cleanup_expired()

        # Zoek in beide lagen met LIKE matching
        keywords = query.lower().split()
        if not keywords:
            return []

        # Bouw WHERE clause met OR voor elke keyword
        conditions = " OR ".join("LOWER(content) LIKE ?" for _ in keywords)
        params = tuple(f"%{kw}%" for kw in keywords)

        rows = await self._db.query(
            "memories",
            where=f"({conditions})",
            params=params,
            order_by="importance DESC, access_count DESC",
            limit=limit,
        )

        memories = []
        for row in rows:
            memory = Memory(
                id=row["id"],
                content=row["content"],
                layer=row["layer"],
                importance=row["importance"],
                access_count=row["access_count"],
                metadata=json.loads(row.get("metadata", "{}")),
            )
            memories.append(memory)

        # Batch update access count
        if memories:
            ids = [m.id for m in memories]
            placeholders = ",".join("?" for _ in ids)
            await self._db.execute(
                f"UPDATE memories SET access_count = access_count + 1, "
                f"last_accessed = datetime('now') WHERE id IN ({placeholders})",
                tuple(ids),
            )

        return memories

    async def get_recent(self, limit: int = 10) -> list[Memory]:
        """Haal de meest recente herinneringen op."""
        rows = await self._db.query(
            "memories",
            order_by="created_at DESC",
            limit=limit,
        )
        return [
            Memory(
                id=r["id"],
                content=r["content"],
                layer=r["layer"],
                importance=r["importance"],
                access_count=r["access_count"],
            )
            for r in rows
        ]

    # --- Librarian (promotie regels) ---

    async def run_promotion_rules(self) -> int:
        """Promoveer short-term memories naar long-term als ze vaak genoeg zijn geraadpleegd."""
        threshold = self._settings.promotion_threshold
        rows = await self._db.query(
            "memories",
            where="layer = 'short_term' AND access_count >= ?",
            params=(threshold,),
        )

        promoted = 0
        for row in rows:
            await self._db.execute(
                "UPDATE memories SET layer = 'long_term', expires_at = NULL "
                "WHERE id = ?",
                (row["id"],),
            )
            promoted += 1
            logger.info(
                "Memory gepromoveerd naar long-term: {} (access_count={})",
                row["id"], row["access_count"],
            )

        return promoted

    async def get_stats(self) -> dict[str, int]:
        """Retourneer geheugen statistieken."""
        short_count = await self._db.count("memories", "layer = 'short_term'")
        long_count = await self._db.count("memories", "layer = 'long_term'")
        return {
            "working": len(self._working),
            "short_term": short_count,
            "long_term": long_count,
            "total": short_count + long_count + len(self._working),
        }

    # --- Delete ---

    async def delete(self, memory_id: str) -> bool:
        """Verwijder een memory op ID. Retourneer True als verwijderd."""
        cursor = await self._db.db.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        )
        await self._db.db.commit()
        deleted = cursor.rowcount > 0
        if deleted:
            logger.info("Memory verwijderd: {}", memory_id)
        return deleted

    # --- Cleanup ---

    async def _cleanup_expired(self) -> int:
        """Verwijder verlopen short-term memories."""
        now = datetime.now().isoformat()
        cursor = await self._db.db.execute(
            "DELETE FROM memories WHERE layer = 'short_term' "
            "AND expires_at IS NOT NULL AND expires_at < ?",
            (now,),
        )
        await self._db.db.commit()
        deleted = cursor.rowcount
        if deleted:
            logger.debug("{} verlopen memories opgeruimd", deleted)
        return deleted
