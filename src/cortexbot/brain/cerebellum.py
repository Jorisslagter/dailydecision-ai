"""Cerebellum -- learning loop met reflectie en insight management."""

from __future__ import annotations

import json
import math
import struct
import uuid
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.models.types import CycleResult, Insight
from cortexbot.store.database import Database

if TYPE_CHECKING:
    from cortexbot.brain.llm import LLMClient


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Bereken cosine similarity tussen twee vectoren.

    Retourneert 0.0 bij lege of ongelijke vectoren.
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _pack_embedding(embedding: list[float]) -> bytes:
    """Pack een embedding list naar float32 BLOB."""
    return struct.pack(f"{len(embedding)}f", *embedding)


def _unpack_embedding(blob: bytes) -> list[float]:
    """Unpack een float32 BLOB naar embedding list."""
    count = len(blob) // 4
    return list(struct.unpack(f"{count}f", blob))

REFLECT_SYSTEM = "Je bent een reflectie-assistent. Je analyseert taakuitvoeringen en genereert beknopte inzichten in JSON formaat. Antwoord ALTIJD met valide JSON."

REFLECT_PROMPT = """Analyseer deze taakuitvoering en genereer PRECIES EEN insight.

Taak: {task_description}
Strategie: {strategy}
Succes: {success}
Iteraties: {iterations}
Tokens: {tokens_used}
Antwoord (eerste 300 chars): {response_preview}
Errors tijdens uitvoering: {errors}

Regels:
- Schrijf de insight als een beknopte les (1-2 zinnen) die nuttig is voor toekomstige taken.
- Als de taak succesvol was: wat maakte het effectief?
- Als de taak faalde: wat ging er mis en hoe kan het beter?
- Als er errors waren: wat kan er gedaan worden om deze te voorkomen?
- Kies een categorie: "efficiency" (tokens/iteraties), "quality" (antwoordkwaliteit), "strategy" (aanpak), "tools" (tool gebruik), "communication" (toon/stijl), "error_prevention" (foutpreventie).

Eerder geleerde lessen:
{existing_insights}

Genereer ALLEEN een nieuwe insight als deze wezenlijk anders is dan bovenstaande.
Als er niets nieuws te leren valt, antwoord dan met: {{"skip": true}}

Antwoord in dit JSON formaat, NIETS anders:
{{"insight": "de geleerde les", "category": "categorie", "importance": 0.5}}

importance: 0.3 (triviaal) tot 0.9 (cruciaal). Standaard 0.5."""

ERROR_REFLECT_SYSTEM = "Je bent een error-analyse assistent. Je analyseert terugkerende fouten en genereert preventie-inzichten in JSON formaat. Antwoord ALTIJD met valide JSON."

ERROR_REFLECT_PROMPT = """Analyseer deze terugkerende error en genereer een preventie-insight.

Subsysteem: {subsystem}
Error type: {error_type}
Bericht: {message}
Aantal keer voorgekomen: {occurrence_count}
Context: {context}

Regels:
- Schrijf een beknopte les (1-2 zinnen) over hoe deze error in de toekomst voorkomen kan worden.
- Focus op de root cause, niet op het symptoom.
- Wees specifiek en actionable.

Antwoord in dit JSON formaat, NIETS anders:
{{"insight": "de preventie-les", "category": "error_prevention", "importance": 0.7}}

importance: 0.5 (incidenteel) tot 0.9 (kritiek, komt vaak voor). Standaard 0.7."""


class Cerebellum:
    """Learning loop: reflecteert op taken, bouwt insights op, injecteert bij nieuwe taken."""

    def __init__(self, db: Database, llm: LLMClient, model: str) -> None:
        self._db = db
        self._llm = llm
        self._model = model

    async def reflect(self, result: CycleResult, task_description: str) -> Insight | None:
        """Reflecteer op een taakresultaat en genereer een insight.

        Gebruikt het lichtste model om kosten laag te houden.
        Retourneert None als reflectie niet nuttig is (triviale taken).
        """
        # Skip reflectie voor triviale interacties
        if result.tokens_used < 500 or result.iterations < 1:
            return None
        # Simpele single-turn zonder tool gebruik: niets te leren
        if result.iterations == 1 and not result.errors:
            return None

        # Haal bestaande insights op om mee te sturen in prompt
        recent_rows = await self._db.query(
            "insights",
            order_by="created_at DESC",
            limit=5,
        )
        existing = "\n".join(
            f"- [{r['category']}] {r['content']}" for r in recent_rows
        ) if recent_rows else "(geen eerdere lessen)"

        prompt = REFLECT_PROMPT.format(
            task_description=task_description[:200],
            strategy=result.strategy,
            success="ja" if result.success else "nee",
            iterations=result.iterations,
            tokens_used=result.tokens_used,
            response_preview=result.response[:300],
            errors=", ".join(result.errors) if result.errors else "geen",
            existing_insights=existing,
        )

        try:
            messages = [
                {"role": "system", "content": REFLECT_SYSTEM},
                {"role": "user", "content": prompt},
            ]
            response = await self._llm.chat(
                messages,
                model=self._model,
                temperature=0.3,
                max_tokens=256,
            )
            raw = response.content.strip()
            if not raw:
                # Retry eenmalig met hogere temperature
                logger.debug("Cerebellum: leeg antwoord, retry met temperature=0.5")
                response = await self._llm.chat(
                    messages,
                    model=self._model,
                    temperature=0.5,
                    max_tokens=256,
                )
                raw = response.content.strip()
            if not raw:
                logger.warning("Cerebellum: leeg antwoord na retry, skip reflectie")
                return None
            data = json.loads(raw)
            if data.get("skip"):
                logger.debug("Cerebellum: geen nieuwe insight nodig (skip)")
                return None
            insight = Insight(
                content=data["insight"],
                category=data.get("category", "general"),
                source_task_id=result.task_id,
                importance=min(0.9, max(0.1, data.get("importance", 0.5))),
            )
            await self._store_insight(insight)
            logger.info("Insight gegenereerd: [{}] {}", insight.category, insight.content[:80])
            return insight
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Reflectie parse fout: {} (raw={!r})", e, response.content[:200])
            return None
        except Exception as e:
            logger.error("Reflectie fout: {}", e)
            return None

    async def reflect_on_error(self, error_data: dict) -> Insight | None:
        """Reflecteer op een terugkerende error en genereer een preventie-insight.

        Args:
            error_data: Dict met subsystem, error_type, message, occurrence_count, context.

        Returns:
            Insight of None bij parse fouten.
        """
        prompt = ERROR_REFLECT_PROMPT.format(
            subsystem=error_data.get("subsystem", "onbekend"),
            error_type=error_data.get("error_type", "onbekend"),
            message=str(error_data.get("message", ""))[:300],
            occurrence_count=error_data.get("occurrence_count", 1),
            context=str(error_data.get("context", "{}"))[:200],
        )

        try:
            response = await self._llm.chat(
                [
                    {"role": "system", "content": ERROR_REFLECT_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                model=self._model,
                temperature=0.3,
                max_tokens=256,
            )
            data = json.loads(response.content.strip())
            insight = Insight(
                content=data["insight"],
                category=data.get("category", "error_prevention"),
                source_task_id=error_data.get("task_id", ""),
                importance=min(0.9, max(0.1, data.get("importance", 0.7))),
            )
            await self._store_insight(insight)
            logger.info(
                "Error insight gegenereerd: [{}] {}",
                insight.category, insight.content[:80],
            )
            return insight
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Error reflectie parse fout: {}", e)
            return None
        except Exception as e:
            logger.error("Error reflectie fout: {}", e)
            return None

    async def get_relevant_insights(self, task_description: str, limit: int = 3) -> list[Insight]:
        """Haal relevante insights op via embedding-based cosine similarity.

        Genereert een embedding voor de taakbeschrijving en vergelijkt met
        opgeslagen insight embeddings. Valt terug op keyword matching als
        de embedding API niet beschikbaar is.
        """
        task_description = task_description[:500].strip()
        if not task_description:
            return []

        # Probeer embedding-based retrieval
        task_embedding = await self._llm.embed(task_description)
        if task_embedding is not None:
            insights = await self._get_insights_by_embedding(task_embedding, limit)
            if insights:
                return insights

        # Fallback: keyword matching (als embed() None retourneert of geen resultaten)
        return await self._get_insights_by_keywords(task_description, limit)

    async def _get_insights_by_embedding(
        self, task_embedding: list[float], limit: int,
    ) -> list[Insight]:
        """Haal insights op via cosine similarity met task embedding."""
        rows = await self._db.query(
            "insights",
            where="embedding IS NOT NULL",
            order_by="created_at DESC",
            limit=200,
        )
        if not rows:
            return []

        # Score: similarity * importance
        scored: list[tuple[float, dict]] = []
        for row in rows:
            emb = _unpack_embedding(row["embedding"])
            similarity = _cosine_similarity(task_embedding, emb)
            if similarity > 0.3:
                score = similarity * row["importance"]
                scored.append((score, row))

        scored.sort(key=lambda x: x[0], reverse=True)

        insights = []
        for _score, row in scored[:limit]:
            insights.append(self._row_to_insight(row))
            await self._db.execute(
                "UPDATE insights SET access_count = access_count + 1, "
                "last_accessed = datetime('now') WHERE id = ?",
                (row["id"],),
            )
        return insights

    async def _get_insights_by_keywords(self, task_description: str, limit: int) -> list[Insight]:
        """Fallback: keyword-based insight retrieval."""
        keywords = task_description.lower().split()
        if not keywords:
            return []

        conditions = " OR ".join("LOWER(content) LIKE ?" for _ in keywords[:5])
        params = tuple(f"%{kw}%" for kw in keywords[:5])

        rows = await self._db.query(
            "insights",
            where=f"({conditions})",
            params=params,
            order_by="importance DESC, access_count DESC",
            limit=limit,
        )

        if not rows:
            rows = await self._db.query(
                "insights",
                where="importance >= 0.6",
                order_by="created_at DESC",
                limit=limit,
            )

        insights = []
        for row in rows:
            insights.append(self._row_to_insight(row))
            await self._db.execute(
                "UPDATE insights SET access_count = access_count + 1, "
                "last_accessed = datetime('now') WHERE id = ?",
                (row["id"],),
            )
        return insights

    @staticmethod
    def _row_to_insight(row: dict) -> Insight:
        """Converteer een database row naar een Insight object."""
        return Insight(
            id=row["id"],
            content=row["content"],
            category=row["category"],
            source_task_id=row.get("source_task_id", ""),
            importance=row["importance"],
            access_count=row["access_count"],
            applied_count=row.get("applied_count", 0),
        )

    async def update_applied(self, insight_ids: list[str], success: bool) -> None:
        """Update applied_count en importance voor geïnjecteerde insights.

        Bij succes: increment applied_count, boost importance (+0.02, max 0.95).
        Bij falen: decay importance (-0.01, min 0.1).
        """
        if not insight_ids:
            return
        for iid in insight_ids:
            if success:
                await self._db.execute(
                    "UPDATE insights SET applied_count = applied_count + 1, "
                    "importance = MIN(0.95, importance + 0.02) "
                    "WHERE id = ?",
                    (iid,),
                )
            else:
                await self._db.execute(
                    "UPDATE insights SET "
                    "importance = MAX(0.1, importance - 0.01) "
                    "WHERE id = ?",
                    (iid,),
                )

    async def record_feedback(self, task_id: str, rating: int, comment: str = "", session_id: str = "") -> None:
        """Sla gebruikersfeedback op voor een taak."""
        await self._db.insert("feedback", {
            "task_id": task_id,
            "session_id": session_id,
            "rating": max(-1, min(1, rating)),
            "comment": comment,
        })
        logger.info("Feedback opgeslagen voor taak {}: rating={}", task_id, rating)

    async def get_stats(self) -> dict[str, Any]:
        """Retourneer learning loop statistieken."""
        total_insights = await self._db.count("insights")
        total_feedback = await self._db.count("feedback")
        positive = await self._db.count("feedback", "rating = 1")
        negative = await self._db.count("feedback", "rating = -1")

        # Top categorieen
        rows = await self._db.query("insights", order_by="access_count DESC", limit=5)
        top_insights = [r["content"][:60] for r in rows]

        return {
            "insights": total_insights,
            "feedback_total": total_feedback,
            "feedback_positive": positive,
            "feedback_negative": negative,
            "top_insights": top_insights,
        }

    async def cleanup_low_value(self, min_importance: float = 0.3, max_age_days: int = 30) -> int:
        """Verwijder oude, laag-waarde insights."""
        cursor = await self._db.db.execute(
            "DELETE FROM insights WHERE importance < ? "
            "AND access_count = 0 "
            "AND created_at < datetime('now', ?)",
            (min_importance, f"-{max_age_days} days"),
        )
        await self._db.db.commit()
        deleted = cursor.rowcount
        if deleted:
            logger.info("{} low-value insights opgeruimd", deleted)
        return deleted

    async def _store_insight(self, insight: Insight) -> None:
        """Sla een insight op, tenzij een semantisch vergelijkbare al bestaat.

        Gebruikt embeddings voor cosine similarity check. Als de embedding
        API niet beschikbaar is, slaat de insight op zonder deduplicatie.
        """
        embedding = await self._llm.embed(insight.content)

        # Deduplicatie: vergelijk met recente insights die een embedding hebben
        if embedding is not None:
            rows = await self._db.query(
                "insights",
                where="embedding IS NOT NULL",
                order_by="created_at DESC",
                limit=50,
            )
            for row in rows:
                existing_emb = _unpack_embedding(row["embedding"])
                similarity = _cosine_similarity(embedding, existing_emb)
                if similarity > 0.85:
                    # Duplicaat gevonden: verhoog access_count van bestaande
                    await self._db.execute(
                        "UPDATE insights SET access_count = access_count + 1, "
                        "last_accessed = datetime('now') WHERE id = ?",
                        (row["id"],),
                    )
                    logger.debug(
                        "Insight dedup: {:.0%} overlap met '{}', skip",
                        similarity, row["content"][:50],
                    )
                    return

        data: dict[str, Any] = {
            "id": insight.id,
            "content": insight.content,
            "category": insight.category,
            "source_task_id": insight.source_task_id,
            "importance": insight.importance,
            "access_count": 0,
            "applied_count": 0,
            "metadata": json.dumps(insight.metadata),
            "embedding": _pack_embedding(embedding) if embedding else None,
        }
        await self._db.insert("insights", data)
