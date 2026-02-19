"""Hippocampus -- 3-laags geheugen systeem met librarian promotie en semantic search."""

from __future__ import annotations

import json
import struct
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.context import get_current_context
from cortexbot.models.types import Memory
from cortexbot.store.database import Database

if TYPE_CHECKING:
    from cortexbot.brain.llm import LLMClient

# Configuratie voor search_history
_HISTORY_SEARCH_DAYS = 90        # Zoekvenster in dagen
_HISTORY_SEARCH_ROWS = 500       # Max rijen ophalen vóór similarity check (performance)
_HISTORY_SIMILARITY_THRESHOLD = 0.55  # Minimum cosine similarity (hoog genoeg om gerelateerde-maar-andere taken te filteren)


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
        # Session-scoped working memory: session_id -> {key: value}
        self._working: dict[str, dict[str, Any]] = {}

    # --- Working Memory (vluchtig, per sessie) ---

    def _resolve_session_id(self, session_id: str | None = None) -> str:
        """Resolve session_id: expliciet meegegeven, of uit ExecutionContext, of '_global'."""
        if session_id:
            return session_id
        ctx = get_current_context()
        return ctx.session_id if ctx else "_global"

    def working_set(self, key: str, value: Any, session_id: str | None = None) -> None:
        sid = self._resolve_session_id(session_id)
        if sid not in self._working:
            self._working[sid] = {}
        self._working[sid][key] = value

    def working_get(self, key: str, default: Any = None, session_id: str | None = None) -> Any:
        sid = self._resolve_session_id(session_id)
        return self._working.get(sid, {}).get(key, default)

    def working_clear(self, session_id: str | None = None) -> None:
        sid = self._resolve_session_id(session_id)
        self._working.pop(sid, None)

    def clear_session(self, session_id: str) -> None:
        """Ruim working memory op voor een specifieke sessie."""
        self._working.pop(session_id, None)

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

    async def recall(
        self,
        query: str,
        limit: int = 5,
        embedding: list[float] | None = None,
    ) -> list[Memory]:
        """Zoek relevante herinneringen via semantic search met keyword fallback.

        Strategie:
        1. Probeer embedding-based semantic search (cosine similarity)
        2. Fallback naar keyword search als embeddings niet beschikbaar zijn
        3. Combineer en dedupliceer resultaten

        Args:
            embedding: Voorberekende embedding om te hergebruiken (optioneel).
        """
        await self._cleanup_expired()

        if not query.strip():
            return []

        memories: list[Memory] = []

        # Poging 1: Semantic search via embeddings
        semantic_results = await self._semantic_recall(query, limit, precomputed_embedding=embedding)
        if semantic_results:
            memories.extend(semantic_results)

        # Poging 2: Keyword search (altijd, als aanvulling/fallback)
        keyword_results = await self._keyword_recall(query, limit)

        # Poging 3: File-based knowledge (.md bestanden)
        file_results = self._file_recall(query, limit=2)

        # Dedupliceer en merge
        # File results krijgen voorrang (gereserveerde plekken), daarna DB results
        seen_ids = {m.id for m in memories}
        for mem in file_results + keyword_results:
            if mem.id not in seen_ids:
                memories.append(mem)
                seen_ids.add(mem.id)

        # Beperk tot limit (file results tellen mee maar krijgen voorrang)
        memories = memories[:limit + len([m for m in memories if m.layer == "file"])]

        # Batch update access count (skip file-based memories)
        db_memories = [m for m in memories if m.layer != "file"]
        if db_memories:
            ids = [m.id for m in db_memories]
            placeholders = ",".join("?" for _ in ids)
            await self._db.execute(
                f"UPDATE memories SET access_count = access_count + 1, "
                f"last_accessed = datetime('now') WHERE id IN ({placeholders})",
                tuple(ids),
            )

        return memories

    async def _semantic_recall(
        self,
        query: str,
        limit: int,
        precomputed_embedding: list[float] | None = None,
    ) -> list[Memory]:
        """Zoek memories via embedding cosine similarity."""
        if not self._llm:
            return []

        query_embedding = precomputed_embedding or await self._llm.embed(query)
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
        keywords = query.lower().split()[:50]  # SQLite expression tree limit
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

    def _file_recall(self, query: str, limit: int = 2) -> list[Memory]:
        """Zoek relevante kennis in .md bestanden.

        Scant twee bronnen:
        1. data/knowledge/ (recursief) -- kennisbestanden
        2. workspace root (alleen top-level) -- project docs zoals CLAUDE.md, README.md

        Gebruikt keyword matching op bestandsnaam en inhoud.
        Retourneert relevante secties (niet hele bestanden).
        """
        keywords = [kw for kw in query.lower().split() if len(kw) > 2]
        if not keywords:
            return []

        scored: list[tuple[int, str, str]] = []  # (score, file_id, content)

        # Verzamel .md bestanden uit alle bronnen
        md_files: list[tuple[Path, Path]] = []  # (file, base_dir)

        # Bron 1: knowledge directory (recursief)
        knowledge_dir = Path(self._settings.knowledge_dir)
        if knowledge_dir.exists():
            for f in knowledge_dir.rglob("*.md"):
                md_files.append((f, knowledge_dir))

        # Bron 2: workspace root (alleen top-level .md bestanden)
        workspace_dir = Path(self._settings.workspace_dir)
        if workspace_dir.exists():
            for f in workspace_dir.glob("*.md"):
                md_files.append((f, workspace_dir))

        for md_file, base_dir in md_files:
            try:
                text = md_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            if not text.strip():
                continue

            # Score: tel keyword hits in bestandsnaam + inhoud
            name_lower = md_file.stem.lower()
            text_lower = text.lower()
            score = 0
            for kw in keywords:
                if kw in name_lower:
                    score += 3  # Bestandsnaam match telt zwaarder
                score += text_lower.count(kw)

            if score == 0:
                continue

            # Neem relevante secties (max 500 chars)
            rel_path = md_file.relative_to(base_dir)
            content = self._extract_relevant_section(text, keywords, max_chars=500)
            file_id = f"file:{rel_path}"
            scored.append((score, file_id, f"[{rel_path}] {content}"))

        # Sorteer op score, pak top results
        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            Memory(
                id=file_id,
                content=content,
                layer="file",
                importance=0.7,
                access_count=0,
            )
            for _, file_id, content in scored[:limit]
        ]

    @staticmethod
    def _extract_relevant_section(text: str, keywords: list[str], max_chars: int = 500) -> str:
        """Extraheer het meest relevante deel van een tekst rond keyword matches."""
        text_lower = text.lower()

        # Vind de positie met de meeste keyword hits in een venster
        best_pos = 0
        best_score = 0
        window = max_chars

        for i in range(0, len(text), 50):
            chunk = text_lower[i:i + window]
            score = sum(chunk.count(kw) for kw in keywords)
            if score > best_score:
                best_score = score
                best_pos = i

        # Extraheer het venster, probeer op een regelgrens te beginnen
        start = max(0, text.rfind("\n", max(0, best_pos - 50), best_pos) + 1)
        end = min(len(text), start + max_chars)

        # Probeer op een regelgrens te eindigen
        newline_pos = text.rfind("\n", start, end)
        if newline_pos > start + max_chars // 2:
            end = newline_pos

        section = text[start:end].strip()
        if start > 0:
            section = "..." + section
        if end < len(text):
            section = section + "..."

        return section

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
        working_count = sum(len(v) for v in self._working.values())
        return {
            "working": working_count,
            "short_term": short_count,
            "long_term": long_count,
            "total": short_count + long_count + working_count,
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

    # --- Conversatiehistorie vectorisatie ---

    async def embed_query(self, query: str) -> list[float] | None:
        """Wrapper rond LLM embed -- encapsuleert embed-aanroepen voor callers."""
        if not self._llm or not query.strip():
            return None
        try:
            return await self._llm.embed(query)
        except Exception as e:
            logger.warning("embed_query mislukt: {}", e)
            return None

    async def index_message(self, row_id: int, content: str) -> None:
        """Vectoriseer een conversation_history bericht en sla embedding op.

        Bedoeld als achtergrondtaak via asyncio.create_task -- nooit raising.
        """
        if not self._llm:
            return
        try:
            embedding = await self._llm.embed(content)
            if not embedding:
                return
            blob = _embedding_to_blob(embedding)
            await self._db.execute(
                "UPDATE conversation_history SET embedding = ? WHERE id = ?",
                (blob, row_id),
            )
            logger.debug("Embedding opgeslagen voor conversation_history row {}", row_id)
        except Exception as e:
            logger.warning("index_message mislukt voor row {}: {}", row_id, e)

    async def search_history(
        self,
        query: str,
        limit: int = 5,
        exclude_session_id: str | None = None,
        embedding: list[float] | None = None,
    ) -> list[dict]:
        """Doorzoek conversation_history semantisch via cosine similarity.

        Args:
            query: Zoekterm.
            limit: Max aantal resultaten.
            exclude_session_id: Huidige sessie overslaan (zelfde gesprek).
            embedding: Voorberekende embedding om te hergebruiken.

        Returns:
            Lijst van dicts met role, content, session_id, created_at, similarity.
        """
        if not self._llm:
            return []

        try:
            query_emb = embedding or await self._llm.embed(query)
            if not query_emb:
                return []

            # Begrens tot de laatste _HISTORY_SEARCH_ROWS rijen voor performance
            rows = await self._db.execute_raw(
                "SELECT id, role, content, session_id, created_at, embedding "
                "FROM conversation_history "
                "WHERE embedding IS NOT NULL "
                "  AND role IN ('user', 'assistant') "
                "  AND created_at > datetime('now', ?) "
                "ORDER BY id DESC "
                "LIMIT ?",
                (f"-{_HISTORY_SEARCH_DAYS} days", _HISTORY_SEARCH_ROWS),
            )
            if not rows:
                return []

            scored: list[tuple[float, dict]] = []
            for row in rows:
                if exclude_session_id and row["session_id"] == exclude_session_id:
                    continue
                try:
                    row_emb = _blob_to_embedding(row["embedding"])
                    if len(query_emb) != len(row_emb):
                        continue  # model-mismatch
                    score = _cosine_similarity(query_emb, row_emb)
                    if score >= _HISTORY_SIMILARITY_THRESHOLD:
                        scored.append((score, row))
                except (struct.error, ValueError):
                    continue

            scored.sort(key=lambda x: x[0], reverse=True)
            return [
                {
                    "role": r["role"],
                    "content": r["content"],
                    "session_id": r["session_id"],
                    "created_at": r["created_at"],
                    "similarity": score,
                }
                for score, r in scored[:limit]
            ]
        except Exception as e:
            logger.warning("search_history mislukt: {}", e)
            return []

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
