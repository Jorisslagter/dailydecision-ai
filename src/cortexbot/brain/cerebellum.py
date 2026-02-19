"""Cerebellum -- learning loop met reflectie en insight management."""

from __future__ import annotations

import json
import math
import random
import struct
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from loguru import logger

from cortexbot.models.types import CycleResult, Insight
from cortexbot.store.database import Database

if TYPE_CHECKING:
    from cortexbot.brain.cbs.registry import FlowRegistry
    from cortexbot.brain.llm import LLMClient

# Regex om markdown code fences te strippen (```json ... ``` of ``` ... ```)
import re
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", re.DOTALL)


def _strip_json_fences(text: str) -> str:
    """Strip markdown code fences van LLM JSON responses."""
    text = text.strip()
    m = _JSON_FENCE_RE.match(text)
    return m.group(1).strip() if m else text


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

REFLECT_PROMPT = """Analyseer deze taakuitvoering en genereer insights.

Taak: {task_description}
Strategie: {strategy}
Succes: {success}
Iteraties: {iterations}
Tokens: {tokens_used}
Tool calls: {tool_calls}
Antwoord (eerste 300 chars): {response_preview}
Errors tijdens uitvoering: {errors}

Regels:
- Schrijf elke insight als een beknopte les (1-2 zinnen) die nuttig is voor toekomstige taken.
- Genereer 1 tot 3 insights, afhankelijk van de complexiteit van de uitvoering.
- Bij weinig iteraties zonder problemen: 1 insight volstaat.
- Bij meerdere tool errors, omwegen of veel iteraties: genereer meerdere insights over verschillende aspecten.
- Elke insight moet een ANDER aspect belichten (niet herhalen).
- Als de taak succesvol was: wat maakte het effectief?
- Als de taak faalde: wat ging er mis en hoe kan het beter?
- Als er errors waren: wat kan er gedaan worden om deze te voorkomen?
- Categorieën: "efficiency" (tokens/iteraties), "quality" (antwoordkwaliteit), "strategy" (aanpak), "tools" (tool gebruik), "communication" (toon/stijl), "error_prevention" (foutpreventie).

Eerder geleerde lessen:
{existing_insights}

Genereer ALLEEN insights die wezenlijk anders zijn dan bovenstaande.
Als er niets nieuws te leren valt, antwoord dan met: {{"skip": true}}

Antwoord in dit JSON formaat, NIETS anders:
{{"insights": [{{"insight": "de geleerde les", "category": "categorie", "importance": 0.5}}]}}

importance: 0.3 (triviaal) tot 0.9 (cruciaal). Standaard 0.5."""

CURATOR_SYSTEM = "Je bent een insight curator. Je beoordeelt learned lessons op kwaliteit, relevantie en accuracy. Antwoord ALTIJD met valide JSON."

CURATOR_PROMPT = """Review deze insights en besluit voor elk: KEEP, IMPROVE, MERGE of DELETE.

DELETE wanneer:
- Insight is misleidend of contradiceert goede praktijken
- Verouderd door codewijzigingen
- Te vaag om actionable te zijn

IMPROVE wanneer:
- Formulering onduidelijk of te lang
- Importance verkeerd ingeschat (geef new_importance)
- Kan specifieker of actiebaarder

MERGE wanneer:
- Twee of meer insights uit deze lijst overlappen significant
- Samen vormen ze een completer inzicht
- MERGE mag ALLEEN met ID's uit deze lijst

KEEP wanneer:
- Insight is helder, specifiek en nuttig

Insights:
{insights_json}

Antwoord in dit JSON formaat, NIETS anders:
{{
  "actions": [
    {{"id": "...", "action": "KEEP"}},
    {{"id": "...", "action": "DELETE", "reason": "..."}},
    {{"id": "...", "action": "IMPROVE", "new_content": "...", "new_importance": 0.6, "reason": "..."}},
    {{"id": "...", "action": "MERGE", "merge_with": ["id2"], "merged_content": "...", "merged_importance": 0.7, "reason": "..."}}
  ]
}}"""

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


PROMOTE_SYSTEM = "Je bent een gedragsregel-evaluator. Je beoordeelt of een geleerde les geschikt is als permanente gedragsregel. Antwoord ALTIJD met valide JSON."

PROMOTE_PROMPT = """Beoordeel of deze geleerde les geschikt is als permanente gedragsregel voor een AI-agent.

Insight: {insight_content}
Categorie: {insight_category}
Keren toegepast: {applied_count}
Importance: {importance}

Bestaande permanente regels:
{existing_rules}

Criteria voor promotie:
- De les is breed toepasbaar (niet specifiek voor 1 soort taak)
- De les is concreet en actionable
- De les overlapt NIET significant met bestaande regels
- De les heeft bewezen waarde (veel keren toegepast met hoge importance)

Antwoord in dit JSON formaat, NIETS anders:
{{"approve": true/false, "rule_prompt": "de gedragsregel als instructie (alleen bij approve=true)", "reason": "korte motivatie"}}"""


class Cerebellum:
    """Learning loop: reflecteert op taken, bouwt insights op, injecteert bij nieuwe taken."""

    def __init__(self, db: Database, llm: LLMClient, model: str, fallback_model: str = "") -> None:
        self._db = db
        self._llm = llm
        self._model = model
        self._fallback_model = fallback_model or model
        # CBS context (gezet via set_cbs_context na constructie)
        self._cbs_dir: Path | None = None
        self._cbs_registry: FlowRegistry | None = None

    def set_cbs_context(self, cbs_dir: Path, cbs_registry: FlowRegistry) -> None:
        """Zet CBS directory en registry voor de promotie pipeline."""
        self._cbs_dir = cbs_dir
        self._cbs_registry = cbs_registry

    async def reflect(self, result: CycleResult, task_description: str) -> list[Insight]:
        """Reflecteer op een taakresultaat en genereer insights.

        Gebruikt het lichtste model om kosten laag te houden.
        Retourneert een lege lijst als reflectie niet nuttig is (triviale taken).
        Complexe cycles (veel iteraties, errors) kunnen meerdere insights opleveren.
        """
        # Skip reflectie voor triviale interacties
        if result.tokens_used < 500 or result.iterations < 1:
            return []
        # Simpele single-turn zonder tool gebruik: niets te leren
        if result.iterations == 1 and not result.errors:
            return []
        # CRUD-only taken zonder errors: geen leermoment
        if (
            result.tool_history
            and not result.errors
            and all(
                name.startswith("manage_") or name in ("send_message", "respond_to_user")
                for name, _ in result.tool_history
            )
        ):
            return []
        # Alleen respond_to_user: simpele Q&A zonder tool gebruik
        if (
            result.tool_history
            and all(name == "respond_to_user" for name, _ in result.tool_history)
        ):
            return []

        # Haal bestaande insights op om mee te sturen in prompt
        recent_rows = await self._db.query(
            "insights",
            order_by="created_at DESC",
            limit=5,
        )
        existing = "\n".join(
            f"- [{r['category']}] {r['content']}" for r in recent_rows
        ) if recent_rows else "(geen eerdere lessen)"

        # Formatteer tool history als leesbare samenvatting
        if result.tool_history:
            tool_lines = []
            for name, args in result.tool_history:
                args_preview = ", ".join(f"{k}={repr(v)[:40]}" for k, v in args.items())
                tool_lines.append(f"  {name}({args_preview})")
            tool_calls_str = "\n".join(tool_lines)
        else:
            tool_calls_str = "geen"

        prompt = REFLECT_PROMPT.format(
            task_description=task_description[:200],
            strategy=result.strategy,
            success="ja" if result.success else "nee",
            iterations=result.iterations,
            tokens_used=result.tokens_used,
            tool_calls=tool_calls_str,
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
                max_tokens=1024,
                caller="cerebellum",
            )
            raw = response.content.strip()
            if not raw:
                # Retry met fallback model (kan een ander, capabeler model zijn)
                retry_model = self._fallback_model if self._fallback_model != self._model else self._model
                logger.debug(
                    "Cerebellum: leeg antwoord van {} (finish_reason={}), retry met {}",
                    self._model, response.finish_reason, retry_model,
                )
                response = await self._llm.chat(
                    messages,
                    model=retry_model,
                    temperature=0.5,
                    max_tokens=1024,
                    caller="cerebellum",
                )
                raw = response.content.strip()
            if not raw:
                logger.warning(
                    "Cerebellum: leeg antwoord na retry (model={}, finish_reason={}), skip reflectie",
                    response.model or self._fallback_model, response.finish_reason,
                )
                return []
            data = json.loads(_strip_json_fences(raw))
            if data.get("skip"):
                logger.debug("Cerebellum: geen nieuwe insight nodig (skip)")
                return []

            # Parse meerdere insights (nieuw formaat) of single insight (backward compat)
            raw_insights: list[dict] = []
            if "insights" in data and isinstance(data["insights"], list):
                raw_insights = data["insights"]
            elif "insight" in data:
                raw_insights = [data]

            stored: list[Insight] = []
            for item in raw_insights[:3]:  # Max 3 per reflectie
                content = item.get("insight", "").strip()
                if not content:
                    continue
                insight = Insight(
                    content=content,
                    category=item.get("category", "general"),
                    source_task_id=result.task_id,
                    importance=min(0.9, max(0.1, item.get("importance", 0.5))),
                )
                await self._store_insight(insight)
                logger.info("Insight gegenereerd: [{}] {}", insight.category, insight.content[:80])
                stored.append(insight)
            return stored
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Reflectie parse fout: {} (raw={!r})", e, response.content[:200])
            return []
        except Exception as e:
            logger.error("Reflectie fout: {}", e)
            return []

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
                caller="cerebellum",
            )
            raw = _strip_json_fences(response.content.strip())
            if not raw:
                return None
            data = json.loads(raw)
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
        """Haal insights op via cosine similarity met diversiteits-slots.

        Slot 1: beste match overall
        Slot 2: beste match uit een ANDERE categorie dan slot 1
        Slot 3: random uit top-10 (wildcard, exclusief slot 1+2)
        """
        rows = await self._db.query(
            "insights",
            where="embedding IS NOT NULL AND promoted_to_cbs IS NULL",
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
        if not scored:
            return []

        selected: list[dict] = []
        selected_ids: set[str] = set()

        # Slot 1: beste match overall
        best = scored[0][1]
        selected.append(best)
        selected_ids.add(best["id"])

        if limit >= 2:
            # Slot 2: beste match uit andere categorie
            best_category = best["category"]
            for _score, row in scored[1:]:
                if row["id"] not in selected_ids and row["category"] != best_category:
                    selected.append(row)
                    selected_ids.add(row["id"])
                    break

            # Als geen andere categorie gevonden, pak gewoon de 2e beste
            if len(selected) < 2:
                for _score, row in scored[1:]:
                    if row["id"] not in selected_ids:
                        selected.append(row)
                        selected_ids.add(row["id"])
                        break

        if limit >= 3 and len(scored) > 2:
            # Slot 3: random uit top-10 (wildcard)
            candidates = [
                row for _score, row in scored[:10]
                if row["id"] not in selected_ids
            ]
            if candidates:
                wildcard = random.choice(candidates)
                selected.append(wildcard)
                selected_ids.add(wildcard["id"])

        insights = []
        for row in selected[:limit]:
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

    async def update_applied(self, insight_ids: list[str], success: bool, *, stall: bool = False) -> None:
        """Update applied_count en importance voor geïnjecteerde insights.

        Bij succes: increment applied_count, boost importance (+0.02, max 0.95).
        Bij falen: decay importance (-0.01, min 0.1).
        Bij stall: sterkere decay (-0.05) -- insights hielpen aantoonbaar niet.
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
                decay = 0.05 if stall else 0.01
                await self._db.execute(
                    "UPDATE insights SET "
                    "importance = MAX(0.1, importance - ?) "
                    "WHERE id = ?",
                    (decay, iid),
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

    async def curate_insights(self, batch_size: int = 15, max_batches: int = 5) -> dict[str, int]:
        """Review insights op kwaliteit via LLM en pas KEEP/IMPROVE/MERGE/DELETE toe.

        Returns:
            Dict met statistieken: kept, improved, merged, deleted, batches, tokens_used.
        """
        stats = {"kept": 0, "improved": 0, "merged": 0, "deleted": 0, "batches": 0, "tokens_used": 0}

        # Haal alle insights op, gesorteerd op review-prioriteit:
        # lage importance eerst, dan hoog access/laag applied ratio, dan oudste
        rows = await self._db.query(
            "insights",
            order_by="(access_count - applied_count) DESC, importance ASC, created_at ASC",
            limit=batch_size * max_batches,
        )
        if not rows:
            return stats

        # Verwerk in batches
        for batch_start in range(0, len(rows), batch_size):
            batch = rows[batch_start:batch_start + batch_size]
            if not batch:
                break

            batch_ids = {r["id"] for r in batch}
            insights_json = json.dumps([
                {
                    "id": r["id"],
                    "content": r["content"],
                    "category": r["category"],
                    "importance": r["importance"],
                    "access_count": r["access_count"],
                    "applied_count": r.get("applied_count", 0),
                }
                for r in batch
            ], ensure_ascii=False, indent=2)

            try:
                response = await self._llm.chat(
                    [
                        {"role": "system", "content": CURATOR_SYSTEM},
                        {"role": "user", "content": CURATOR_PROMPT.format(insights_json=insights_json)},
                    ],
                    model=self._model,
                    temperature=0.2,
                    max_tokens=2048,
                    caller="cerebellum",
                )
                stats["tokens_used"] += response.tokens_used
                raw = _strip_json_fences(response.content.strip())
                if not raw:
                    logger.warning("Curator: leeg antwoord van LLM, skip batch")
                    continue

                data = json.loads(raw)
                actions = data.get("actions", [])
                if not isinstance(actions, list):
                    logger.warning("Curator: 'actions' is geen lijst, skip batch")
                    continue

            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Curator: parse fout: {} (raw={!r})", e, response.content[:200])
                continue
            except Exception as e:
                logger.error("Curator: LLM fout: {}", e)
                continue

            # Verzamel alle content die nieuwe embeddings nodig heeft
            embed_tasks: list[tuple[str, str]] = []  # (action_type, new_content)
            validated_actions: list[dict] = []

            for action in actions:
                aid = action.get("id")
                act = action.get("action", "").upper()

                # Valideer dat ID in de huidige batch zit
                if aid not in batch_ids:
                    logger.debug("Curator: onbekend ID '{}', genegeerd", aid)
                    continue

                if act == "KEEP":
                    validated_actions.append(action)
                elif act == "DELETE":
                    validated_actions.append(action)
                elif act == "IMPROVE":
                    new_content = action.get("new_content", "").strip()
                    if not new_content:
                        logger.debug("Curator: IMPROVE zonder new_content voor '{}', skip", aid)
                        continue
                    embed_tasks.append(("IMPROVE", new_content))
                    validated_actions.append(action)
                elif act == "MERGE":
                    merge_with = action.get("merge_with", [])
                    merged_content = action.get("merged_content", "").strip()
                    if not merged_content or not merge_with:
                        logger.debug("Curator: MERGE zonder content/targets voor '{}', skip", aid)
                        continue
                    # Valideer dat alle merge targets in de batch zitten
                    invalid_targets = [t for t in merge_with if t not in batch_ids]
                    if invalid_targets:
                        logger.debug("Curator: MERGE targets {} niet in batch, skip", invalid_targets)
                        continue
                    embed_tasks.append(("MERGE", merged_content))
                    validated_actions.append(action)

            # Batch-genereer embeddings voor alle IMPROVE en MERGE content
            embeddings: dict[str, list[float] | None] = {}
            for _, content in embed_tasks:
                if content not in embeddings:
                    embeddings[content] = await self._llm.embed(content)

            # Verwerk gevalideerde acties
            for action in validated_actions:
                aid = action["id"]
                act = action["action"].upper()
                reason = action.get("reason", "")

                if act == "KEEP":
                    stats["kept"] += 1

                elif act == "DELETE":
                    await self._db.execute("DELETE FROM insights WHERE id = ?", (aid,))
                    logger.info("Curator DELETE: '{}' -- {}", aid, reason)
                    stats["deleted"] += 1

                elif act == "IMPROVE":
                    new_content = action["new_content"].strip()
                    new_importance = min(0.9, max(0.1, action.get("new_importance", 0.5)))
                    embedding = embeddings.get(new_content)
                    packed = _pack_embedding(embedding) if embedding else None
                    await self._db.execute(
                        "UPDATE insights SET content = ?, importance = ?, embedding = ? WHERE id = ?",
                        (new_content, new_importance, packed, aid),
                    )
                    logger.info("Curator IMPROVE: '{}' -- {}", aid, reason)
                    stats["improved"] += 1

                elif act == "MERGE":
                    merge_with = action["merge_with"]
                    merged_content = action["merged_content"].strip()
                    merged_importance = min(0.9, max(0.1, action.get("merged_importance", 0.5)))
                    all_ids = [aid] + merge_with

                    # Haal originelen op voor aggregatie
                    placeholders = ", ".join("?" for _ in all_ids)
                    cursor = await self._db.db.execute(
                        f"SELECT id, access_count, applied_count, created_at FROM insights "
                        f"WHERE id IN ({placeholders})",
                        tuple(all_ids),
                    )
                    originals = [dict(r) for r in await cursor.fetchall()]
                    if not originals:
                        continue

                    total_access = sum(r["access_count"] for r in originals)
                    total_applied = sum(r.get("applied_count", 0) for r in originals)
                    earliest_created = min(r["created_at"] for r in originals)

                    # Genereer embedding VOOR de delete
                    embedding = embeddings.get(merged_content)
                    packed = _pack_embedding(embedding) if embedding else None
                    new_id = uuid.uuid4().hex[:12]

                    # Transactie: insert nieuwe + delete originelen atomisch
                    try:
                        await self._db.db.execute(
                            "INSERT INTO insights (id, content, category, importance, "
                            "access_count, applied_count, created_at, embedding) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (new_id, merged_content, "general", merged_importance,
                             total_access, total_applied, earliest_created, packed),
                        )
                        await self._db.db.execute(
                            f"DELETE FROM insights WHERE id IN ({placeholders})",
                            tuple(all_ids),
                        )
                        await self._db.db.commit()
                    except Exception as e:
                        logger.error("Curator MERGE transactie mislukt: {}", e)
                        try:
                            await self._db.db.rollback()
                        except Exception:
                            pass
                        continue

                    logger.info("Curator MERGE: {} -> '{}' -- {}", all_ids, new_id, reason)
                    stats["merged"] += len(all_ids)

            stats["batches"] += 1

        logger.info(
            "Curator klaar: {} kept, {} improved, {} merged, {} deleted in {} batches ({} tokens)",
            stats["kept"], stats["improved"], stats["merged"], stats["deleted"],
            stats["batches"], stats["tokens_used"],
        )
        return stats

    async def _store_insight(self, insight: Insight) -> None:
        """Sla een insight op, met merge bij semantische overlap.

        Bij cosine similarity >0.85: merge -- neem formulering met hogere
        importance, combineer applied_counts, vernieuw embedding.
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
                    # Merge: neem betere formulering, combineer counts
                    if insight.importance > row["importance"]:
                        # Nieuwe formulering is beter: update content + embedding
                        await self._db.execute(
                            "UPDATE insights SET content = ?, importance = ?, "
                            "embedding = ?, access_count = access_count + 1, "
                            "applied_count = applied_count + ?, "
                            "last_accessed = datetime('now') WHERE id = ?",
                            (
                                insight.content,
                                insight.importance,
                                _pack_embedding(embedding),
                                insight.applied_count,
                                row["id"],
                            ),
                        )
                        logger.debug(
                            "Insight merge: {:.0%} overlap met '{}', nieuwe formulering overgenomen",
                            similarity, row["content"][:50],
                        )
                    else:
                        # Bestaande formulering is beter: alleen counts updaten
                        await self._db.execute(
                            "UPDATE insights SET access_count = access_count + 1, "
                            "applied_count = applied_count + ?, "
                            "last_accessed = datetime('now') WHERE id = ?",
                            (insight.applied_count, row["id"]),
                        )
                        logger.debug(
                            "Insight merge: {:.0%} overlap met '{}', counts gemerged",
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

    # --- Decay ---

    async def apply_decay(self) -> bool:
        """Pas importance decay toe op alle insights (max 1x per 24h).

        Retourneert True als decay is uitgevoerd, False als overgeslagen.
        Gebruikt system_settings.last_insight_decay voor idempotentie.
        """
        from datetime import datetime, timedelta

        last_decay = await self._db.get_setting("last_insight_decay")
        if last_decay:
            try:
                last_dt = datetime.fromisoformat(last_decay)
                if datetime.now() - last_dt < timedelta(hours=24):
                    return False
            except ValueError:
                pass

        await self._db.execute(
            "UPDATE insights SET importance = MAX(0.10, importance * 0.995) "
            "WHERE promoted_to_cbs IS NULL"
        )
        await self._db.set_setting("last_insight_decay", datetime.now().isoformat())
        logger.debug("Insight importance decay toegepast (factor 0.995)")
        return True

    # --- Promotie pipeline ---

    async def check_promotions(self) -> dict[str, int]:
        """Check en promoveer bewezen insights naar CBS permanent rules.

        Retourneert stats dict met promoted, rejected, cleaned.
        """
        stats = {"promoted": 0, "rejected": 0, "cleaned": 0, "tokens_used": 0}

        if not self._cbs_dir or not self._cbs_registry:
            logger.debug("CBS promotie: geen cbs_dir/registry geconfigureerd, skip")
            return stats

        # Query kandidaten
        candidates = await self._db.query(
            "insights",
            where="applied_count >= 15 AND importance >= 0.80 AND promoted_to_cbs IS NULL",
            order_by="applied_count DESC",
            limit=5,
        )
        if not candidates:
            return stats

        # Haal bestaande permanent rules op als context
        existing_rules = []
        for flow in self._cbs_registry.get_permanent_rules():
            if flow.steps:
                existing_rules.append(f"- {flow.name}: {flow.steps[0].prompt_injection[:100]}")
        rules_context = "\n".join(existing_rules) if existing_rules else "(geen bestaande regels)"

        promoted_dir = self._cbs_dir / "promoted"
        promoted_dir.mkdir(parents=True, exist_ok=True)

        for candidate in candidates:
            try:
                # LLM evaluatie
                response = await self._llm.chat(
                    [
                        {"role": "system", "content": PROMOTE_SYSTEM},
                        {"role": "user", "content": PROMOTE_PROMPT.format(
                            insight_content=candidate["content"],
                            insight_category=candidate["category"],
                            applied_count=candidate.get("applied_count", 0),
                            importance=candidate["importance"],
                            existing_rules=rules_context,
                        )},
                    ],
                    model=self._model,
                    temperature=0.2,
                    max_tokens=512,
                    caller="cerebellum",
                )
                stats["tokens_used"] += response.tokens_used
                data = json.loads(_strip_json_fences(response.content.strip()))

                if not data.get("approve"):
                    logger.info(
                        "CBS promotie afgewezen: '{}' -- {}",
                        candidate["content"][:60], data.get("reason", ""),
                    )
                    stats["rejected"] += 1
                    continue

                rule_prompt = data.get("rule_prompt", candidate["content"])
                rule_id = f"insight-{uuid.uuid4().hex[:8]}"

                # Genereer CBS YAML
                cbs_yaml = {
                    "id": rule_id,
                    "name": f"Promoted: {candidate['content'][:50]}",
                    "description": f"Gepromoveerd van insight {candidate['id']}",
                    "settings": {
                        "priority": 5,
                        "min_trust_level": "owner",
                        "permanent": True,
                    },
                    "steps": [
                        {
                            "id": "always",
                            "prompt_injection": rule_prompt,
                            "terminal": True,
                        },
                    ],
                }

                # Staged: schrijf YAML eerst, dan pas DB update
                yaml_path = promoted_dir / f"{rule_id}.yaml"
                yaml_path.write_text(
                    yaml.dump(cbs_yaml, default_flow_style=False, allow_unicode=True),
                    encoding="utf-8",
                )

                # Verifieer dat bestand geschreven is
                if not yaml_path.exists():
                    logger.error("CBS promotie: YAML niet geschreven voor {}", rule_id)
                    continue

                # Database updates na succesvolle file write
                await self._db.execute(
                    "UPDATE insights SET promoted_to_cbs = ? WHERE id = ?",
                    (rule_id, candidate["id"]),
                )
                await self._db.insert("insight_promotions", {
                    "id": uuid.uuid4().hex[:12],
                    "insight_id": candidate["id"],
                    "insight_content": candidate["content"],
                    "cbs_rule_id": rule_id,
                    "cbs_file_path": str(yaml_path),
                    "applied_count_at_promotion": candidate.get("applied_count", 0),
                    "importance_at_promotion": candidate["importance"],
                })

                logger.info(
                    "CBS promotie: '{}' -> {} ({})",
                    candidate["content"][:60], rule_id, yaml_path.name,
                )
                stats["promoted"] += 1

                # Update context voor volgende kandidaat
                existing_rules.append(f"- {cbs_yaml['name']}: {rule_prompt[:100]}")
                rules_context = "\n".join(existing_rules)

            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("CBS promotie parse fout: {}", e)
                stats["rejected"] += 1
            except Exception as e:
                logger.error("CBS promotie fout voor '{}': {}", candidate["id"], e)
                stats["rejected"] += 1

        # Cleanup semantische duplicaten van gepromoveerde insights
        if stats["promoted"] > 0:
            cleaned = await self._cleanup_promoted_duplicates()
            stats["cleaned"] = cleaned
            # Herlaad CBS registry
            self._cbs_registry.load()

        logger.info(
            "CBS promotie klaar: {} promoted, {} rejected, {} cleaned ({} tokens)",
            stats["promoted"], stats["rejected"], stats["cleaned"], stats["tokens_used"],
        )
        return stats

    async def _cleanup_promoted_duplicates(self) -> int:
        """Verwijder insights die semantisch overlappen met gepromoveerde insights."""
        promoted = await self._db.query(
            "insights",
            where="promoted_to_cbs IS NOT NULL AND embedding IS NOT NULL",
        )
        if not promoted:
            return 0

        non_promoted = await self._db.query(
            "insights",
            where="promoted_to_cbs IS NULL AND embedding IS NOT NULL",
        )

        to_delete: list[str] = []
        for np_row in non_promoted:
            np_emb = _unpack_embedding(np_row["embedding"])
            for p_row in promoted:
                p_emb = _unpack_embedding(p_row["embedding"])
                if _cosine_similarity(np_emb, p_emb) > 0.80:
                    to_delete.append(np_row["id"])
                    break

        for iid in to_delete:
            await self._db.execute("DELETE FROM insights WHERE id = ?", (iid,))

        if to_delete:
            logger.info("{} semantische duplicaten van gepromoveerde insights verwijderd", len(to_delete))
        return len(to_delete)
