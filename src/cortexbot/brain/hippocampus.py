"""Hippocampus -- 3-laags geheugen systeem met librarian promotie en semantic search."""

from __future__ import annotations

import json
import struct
import uuid
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.types import Memory
from cortexbot.store.database import Database

if TYPE_CHECKING:
    from cortexbot.brain.llm import LLMClient


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Bereken cosine similarity tussen twee vectoren."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _embedding_to_blob(embedding: list[float]) -> bytes:
    """Converteer een embedding vector naar een compact BLOB (float32 array)."""
    return struct.pack(f"{len(embedding)}f", *embedding)


def _blob_to_embedding(blob: bytes) -> list[float]:
    """Converteer een BLOB terug naar een embedding vector."""
    count = len(blob) // 4
    return list(struct.unpack(f"{count}f", blob))


class Hippocampus:
    """Geheugen beheer: working (dict), short_term (SQLite+TTL), long_term (SQLite).

    Ondersteunt semantic search via embeddings met keyword fallback.
    """

    def __init__(self, settings: Settings, db: Database, llm: LLMClient | None = None) -> None:
        self._settings = settings
        self._db = db
        self._llm = llm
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
        """Sla een herinnering op in short-term geheugen met TTL.

        Deduplicatie: als een vergelijkbare memory al bestaat (>0.9 similarity), update die.
        """
        # Deduplicatie check
        existing_id = await self._find_duplicate(content)
        if existing_id:
            logger.debug("Duplicate memory gedetecteerd, update {}", existing_id)
            await self._db.execute(
                "UPDATE memories SET access_count = access_count + 1, "
                "last_accessed = datetime('now') WHERE id = ?",
                (existing_id,),
            )
            return existing_id

        memory_id = uuid.uuid4().hex[:12]
        expires_at = datetime.now() + timedelta(hours=self._settings.short_term_ttl_hours)

        # Genereer embedding (best-effort)
        embedding_blob = await self._generate_embedding(content)

        data: dict[str, Any] = {
            "id": memory_id,
            "content": content,
            "layer": "short_term",
            "importance": importance,
            "access_count": 0,
            "expires_at": expires_at.isoformat(),
            "metadata": json.dumps(metadata or {}),
        }
        if embedding_blob is not None:
            data["embedding"] = embedding_blob

        await self._db.insert("memories", data)
        logger.debug("Short-term memory opgeslagen: {}", memory_id)
        return memory_id

    async def store_long_term(
        self,
        content: str,
        importance: float = 0.8,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Sla een herinnering op in long-term geheugen (permanent).

        Deduplicatie: als een vergelijkbare memory al bestaat (>0.9 similarity), update die.
        """
        # Deduplicatie check
        existing_id = await self._find_duplicate(content)
        if existing_id:
            logger.debug("Duplicate memory gedetecteerd, update {}", existing_id)
            await self._db.execute(
                "UPDATE memories SET layer = 'long_term', expires_at = NULL, "
                "access_count = access_count + 1, last_accessed = datetime('now') "
                "WHERE id = ?",
                (existing_id,),
            )
            return existing_id

        memory_id = uuid.uuid4().hex[:12]

        # Genereer embedding (best-effort)
        embedding_blob = await self._generate_embedding(content)

        data: dict[str, Any] = {
            "id": memory_id,
            "content": content,
            "layer": "long_term",
            "importance": importance,
            "access_count": 0,
            "expires_at": None,
            "metadata": json.dumps(metadata or {}),
        }
        if embedding_blob is not None:
            data["embedding"] = embedding_blob

        await self._db.insert("memories", data)
        logger.debug("Long-term memory opgeslagen: {}", memory_id)
        return memory_id

    # --- Recall ---

    async def recall(self, query: str, limit: int = 5) -> list[Memory]:
        """Zoek relevante herinneringen via semantic search met keyword fallback.

        Strategie:
        1. Probeer embedding-based semantic search (cosine similarity)
        2. Fallback naar keyword search als embeddings niet beschikbaar zijn
        3. Combineer en dedupliceer resultaten
        """
        await self._cleanup_expired()

        if not query.strip():
            return []

        memories: list[Memory] = []

        # Poging 1: Semantic search via embeddings
        semantic_results = await self._semantic_recall(query, limit)
        if semantic_results:
            memories.extend(semantic_results)

        # Poging 2: Keyword search (altijd, als aanvulling/fallback)
        keyword_results = await self._keyword_recall(query, limit)

        # Dedupliceer en merge (semantic resultaten krijgen voorrang)
        seen_ids = {m.id for m in memories}
        for mem in keyword_results:
            if mem.id not in seen_ids:
                memories.append(mem)
                seen_ids.add(mem.id)

        # Beperk tot limit
        memories = memories[:limit]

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

    async def _semantic_recall(self, query: str, limit: int) -> list[Memory]:
        """Zoek memories via embedding cosine similarity."""
        if not self._llm:
            return []

        query_embedding = await self._llm.embed(query)
        if not query_embedding:
            return []

        # Haal alle memories met embeddings op
        rows = await self._db.query("memories", where="embedding IS NOT NULL")
        if not rows:
            return []

        # Bereken similarity scores
        scored: list[tuple[float, dict]] = []
        for row in rows:
            try:
                mem_embedding = _blob_to_embedding(row["embedding"])
                score = _cosine_similarity(query_embedding, mem_embedding)
                scored.append((score, row))
            except (struct.error, ValueError):
                continue

        # Sorteer op score (hoogste eerst), filter op minimum threshold
        scored.sort(key=lambda x: x[0], reverse=True)
        threshold = 0.3

        memories = []
        for score, row in scored[:limit]:
            if score < threshold:
                break
            memories.append(Memory(
                id=row["id"],
                content=row["content"],
                layer=row["layer"],
                importance=row["importance"],
                access_count=row["access_count"],
                metadata=json.loads(row.get("metadata", "{}")),
            ))

        return memories

    async def _keyword_recall(self, query: str, limit: int) -> list[Memory]:
        """Oorspronkelijke keyword-based search."""
        keywords = query.lower().split()
        if not keywords:
            return []

        conditions = " OR ".join("LOWER(content) LIKE ?" for _ in keywords)
        params = tuple(f"%{kw}%" for kw in keywords)

        rows = await self._db.query(
            "memories",
            where=f"({conditions})",
            params=params,
            order_by="importance DESC, access_count DESC",
            limit=limit,
        )

        return [
            Memory(
                id=row["id"],
                content=row["content"],
                layer=row["layer"],
                importance=row["importance"],
                access_count=row["access_count"],
                metadata=json.loads(row.get("metadata", "{}")),
            )
            for row in rows
        ]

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

    # --- Embedding helpers ---

    async def _generate_embedding(self, text: str) -> bytes | None:
        """Genereer een embedding BLOB voor tekst. Retourneert None bij fouten."""
        if not self._llm:
            return None
        embedding = await self._llm.embed(text)
        if embedding:
            return _embedding_to_blob(embedding)
        return None

    async def _find_duplicate(self, content: str, threshold: float = 0.92) -> str | None:
        """Zoek een bestaande memory die sterk lijkt op content.

        Gebruikt embeddings voor semantic dedup, met exact-match fallback.
        """
        # Snelle check: exacte match
        row = await self._db.fetch_one(
            "SELECT id FROM memories WHERE content = ? LIMIT 1",
            (content,),
        )
        if row:
            return row["id"]

        # Semantic dedup via embeddings
        if not self._llm:
            return None

        query_embedding = await self._llm.embed(content)
        if not query_embedding:
            return None

        rows = await self._db.query("memories", where="embedding IS NOT NULL")
        for row in rows:
            try:
                mem_embedding = _blob_to_embedding(row["embedding"])
                if _cosine_similarity(query_embedding, mem_embedding) >= threshold:
                    return row["id"]
            except (struct.error, ValueError):
                continue

        return None
