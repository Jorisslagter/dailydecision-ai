"""Session lifecycle, conversation history en background compaction."""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, Awaitable, Callable, Coroutine

from loguru import logger

from cortexbot.config import Settings
from cortexbot.store.database import Database

# --- Compaction prompts ---

EXTRACT_FACTS_PROMPT = """Analyseer deze conversatie en extraheer alle belangrijke feiten.
Focus op: namen, beslissingen, technische details, voorkeuren, afspraken, en context die later relevant kan zijn.
Schrijf een beknopte lijst van feiten, maximaal 10 items. Geen inleiding, alleen de feiten.

CONVERSATIE:
{conversation}"""

SUMMARIZE_PROMPT = """Vat deze conversatie samen zodat een vervolggesprek naadloos kan doorgaan.
Maximaal {max_tokens} woorden.
{previous_summary_section}
BELANGRIJKE FEITEN (behoud deze):
{facts}

CONVERSATIE:
{conversation}

Structureer je samenvatting als volgt:
1. **Context**: Wat was het onderwerp en wat is er besproken/gedaan?
2. **Resultaten**: Wat is er bereikt, welke tools zijn gebruikt, wat waren de uitkomsten?
3. **Openstaand**: Welke verzoeken, vragen of taken zijn nog NIET afgerond? Wat wacht op een reactie van de user? Welke keuzes zijn aangeboden maar nog niet beantwoord?
4. **Recente interactie**: Wat waren de laatste 2-3 uitwisselingen (user + assistant) letterlijk?

Sectie 3 (Openstaand) en 4 (Recente interactie) zijn KRITIEK -- zonder deze verliest het vervolggesprek context.
Laat secties weg als ze leeg zijn."""


class SessionManager:
    """Beheert sessies, conversatiegeschiedenis en achtergrond-compactie."""

    def __init__(self, db: Database, settings: Settings, error_capture: Any = None) -> None:
        self._db = db
        self._settings = settings
        self._compaction_model = settings.model_compaction or settings.model_medium
        self._compaction_locks: dict[str, asyncio.Lock] = {}
        self._compaction_tasks: dict[str, asyncio.Task] = {}  # track running tasks
        self._error_capture = error_capture
        # Callback voor achtergrondnotificaties: (session_id, message) -> None
        self.on_background_complete: Callable[[str, str], Coroutine[Any, Any, None]] | None = None
        # Callback voor attachment cleanup bij session end
        self.on_session_end: Callable[[str], Any] | None = None
        # Callback voor embedding na bericht opslag: (row_id, content) -> None
        self._on_message_stored: Callable[[int, str], Awaitable[None]] | None = None

    # --- Session lifecycle ---

    async def get_or_create(
        self,
        source: str,
        reply_to: str = "",
        user_id: str | None = None,
    ) -> str:
        """Zoek bestaande sessie of maak een nieuwe aan. Retourneert session_id.

        Als de bestaande sessie status='closed' heeft, wordt een nieuwe sessie
        aangemaakt met de final summary als startcontext.
        """
        session_key = f"{source}:{reply_to}:{user_id or ''}"
        session_id = hashlib.sha256(session_key.encode()).hexdigest()[:12]

        existing = await self._db.fetch_one(
            "SELECT id, status FROM sessions WHERE id = ?", (session_id,)
        )
        if existing:
            if existing["status"] == "closed":
                # Sessie is afgesloten -- heropen met dezelfde ID
                # Laad final summary als startcontext voor de nieuwe conversatie
                old_summary = await self._db.fetch_one(
                    "SELECT summary FROM session_summaries "
                    "WHERE session_id = ? AND summary_type = 'final' "
                    "ORDER BY created_at DESC LIMIT 1",
                    (session_id,),
                )

                metadata = {"reply_to": reply_to}
                if old_summary:
                    metadata["previous_summary"] = old_summary["summary"]

                # Markeer oude berichten als gecompacteerd (bewaar voor analytics)
                await self._db.execute(
                    "UPDATE conversation_history SET is_compacted = 1 "
                    "WHERE session_id = ? AND is_compacted = 0",
                    (session_id,),
                )

                # Heropen sessie: reset counters, behoud zelfde ID
                await self._db.execute(
                    "UPDATE sessions SET status = 'active', message_count = 0, "
                    "token_count = 0, compaction_count = 0, "
                    "metadata = ?, last_active = datetime('now') WHERE id = ?",
                    (json.dumps(metadata), session_id),
                )
                logger.info(
                    "Sessie heropend: {} (source={}, user={})",
                    session_id, source, user_id,
                )
                return session_id

            await self.update_activity(session_id)
            return session_id

        await self._db.insert("sessions", {
            "id": session_id,
            "source": source,
            "user_id": user_id or "",
            "message_count": 0,
            "token_count": 0,
            "compaction_count": 0,
            "status": "active",
            "metadata": json.dumps({"reply_to": reply_to}),
        })
        logger.info("Nieuwe sessie aangemaakt: {} (source={}, user={})", session_id, source, user_id)
        return session_id

    async def update_activity(self, session_id: str) -> None:
        """Update last_active timestamp."""
        await self._db.execute(
            "UPDATE sessions SET last_active = datetime('now') WHERE id = ?",
            (session_id,),
        )

    async def update_metadata(self, session_id: str, updates: dict[str, Any]) -> None:
        """Merge updates in bestaande session metadata (atomisch via SELECT+UPDATE)."""
        row = await self._db.fetch_one(
            "SELECT metadata FROM sessions WHERE id = ?", (session_id,),
        )
        if not row:
            return
        try:
            current = json.loads(row["metadata"] or "{}")
        except (json.JSONDecodeError, TypeError):
            current = {}
        current.update(updates)
        await self._db.execute(
            "UPDATE sessions SET metadata = ? WHERE id = ?",
            (json.dumps(current), session_id),
        )

    async def get_metadata(self, session_id: str) -> dict[str, Any]:
        """Return parsed metadata dict voor een sessie."""
        row = await self._db.fetch_one(
            "SELECT metadata FROM sessions WHERE id = ?", (session_id,),
        )
        if not row:
            return {}
        try:
            return json.loads(row["metadata"] or "{}")
        except (json.JSONDecodeError, TypeError):
            return {}

    async def list_sessions(self, limit: int = 10) -> list[dict[str, Any]]:
        """Lijst van recente sessies."""
        return await self._db.query(
            "sessions",
            where="status = 'active'",
            order_by="last_active DESC",
            limit=limit,
        )

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Haal sessie-informatie op."""
        return await self._db.fetch_one(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        )

    async def get_active_session_by_source(
        self, source: str
    ) -> tuple[str, str, str] | None:
        """Zoek de meest recente actieve sessie voor een bepaalde source.

        Returns (session_id, reply_to, user_id) of None als er geen actieve sessie is.
        """
        row = await self._db.fetch_one(
            "SELECT id, user_id, metadata FROM sessions "
            "WHERE source = ? AND status = 'active' "
            "ORDER BY last_active DESC LIMIT 1",
            (source,),
        )
        if not row:
            return None
        meta: dict = {}
        if row["metadata"]:
            try:
                meta = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
            except (ValueError, TypeError):
                pass
        reply_to = str(meta.get("reply_to", ""))
        return (row["id"], reply_to, str(row["user_id"] or ""))

    # --- Session end / reset ---

    async def end_session(self, session_id: str, reason: str, llm: Any) -> str:
        """Sluit een sessie af: genereer samenvatting en zet status op 'closed'."""
        # Haal alle actieve berichten op
        cursor = await self._db.db.execute(
            "SELECT id, role, content FROM conversation_history "
            "WHERE session_id = ? AND is_compacted = 0 "
            "ORDER BY created_at ASC",
            (session_id,),
        )
        rows = await cursor.fetchall()
        rows = [dict(r) for r in rows]

        if not rows:
            await self._db.execute(
                "UPDATE sessions SET status = 'closed' WHERE id = ?",
                (session_id,),
            )
            return "Sessie afgesloten (geen berichten om samen te vatten)."

        # Genereer samenvatting via LLM
        conversation = "\n".join(
            f"{r['role'].upper()}: {r['content']}" for r in rows
        )
        summary_response = await llm.chat(
            [{"role": "user", "content": SUMMARIZE_PROMPT.format(
                facts="(extraheer zelf de belangrijkste feiten)",
                conversation=conversation,
                max_tokens=self._settings.compaction_summary_max_tokens,
                previous_summary_section="",
            )}],
            model=self._compaction_model,
            temperature=0.3,
            max_tokens=self._settings.compaction_summary_max_tokens,
            caller="compaction",
        )
        summary = summary_response.content

        # Sla samenvatting op
        await self._db.insert("session_summaries", {
            "session_id": session_id,
            "summary_type": "final",
            "summary": summary,
            "reason": reason,
            "messages_included": len(rows),
        })

        # Zet sessie op closed
        await self._db.execute(
            "UPDATE sessions SET status = 'closed' WHERE id = ?",
            (session_id,),
        )

        # Attachment cleanup (vertraagd: bestanden blijven 5 min beschikbaar)
        if self.on_session_end:
            try:
                asyncio.get_event_loop().call_later(
                    300, lambda sid=session_id: asyncio.ensure_future(self.on_session_end(sid))
                )
            except Exception as e:
                logger.warning("Attachment cleanup scheduling mislukt: {}", e)

        logger.info(
            "Sessie {} afgesloten: {} berichten samengevat, reden: {}",
            session_id, len(rows), reason,
        )
        return f"Sessie afgesloten. {len(rows)} berichten samengevat."

    async def reset_context(self, session_id: str, reason: str, llm: Any) -> str:
        """Reset de context: compacteer alle berichten maar houd sessie actief."""
        # Haal alle actieve berichten op
        cursor = await self._db.db.execute(
            "SELECT id, role, content, token_count FROM conversation_history "
            "WHERE session_id = ? AND is_compacted = 0 "
            "ORDER BY created_at ASC",
            (session_id,),
        )
        rows = await cursor.fetchall()
        rows = [dict(r) for r in rows]

        if not rows:
            return "Geen actieve berichten om te resetten."

        # Genereer samenvatting via LLM
        conversation = "\n".join(
            f"{r['role'].upper()}: {r['content']}" for r in rows
        )
        # Haal vorige samenvatting op voor cumulatieve context
        prev_summary = await self.get_latest_summary(session_id)
        prev_section = (
            f"\nEERDERE SAMENVATTING (integreer in nieuwe samenvatting):\n{prev_summary}\n"
            if prev_summary else ""
        )

        summary_response = await llm.chat(
            [{"role": "user", "content": SUMMARIZE_PROMPT.format(
                facts="(extraheer zelf de belangrijkste feiten)",
                conversation=conversation,
                max_tokens=self._settings.compaction_summary_max_tokens,
                previous_summary_section=prev_section,
            )}],
            model=self._compaction_model,
            temperature=0.3,
            max_tokens=self._settings.compaction_summary_max_tokens,
            caller="compaction",
        )
        summary = summary_response.content

        # Markeer alle berichten als gecompacteerd
        ids = [r["id"] for r in rows]
        placeholders = ",".join("?" for _ in ids)
        await self._db.execute(
            f"UPDATE conversation_history SET is_compacted = 1 "
            f"WHERE id IN ({placeholders})",
            tuple(ids),
        )

        # Sla samenvatting op in session_summaries
        await self._db.insert("session_summaries", {
            "session_id": session_id,
            "summary_type": "reset",
            "summary": summary,
            "reason": reason,
            "messages_included": len(rows),
        })

        # Verwijder compaction summaries zodat get_latest_summary() None retourneert
        # na een reset (clean slate). De session_summaries hierboven blijven voor audit.
        await self._db.execute(
            "DELETE FROM compaction_summaries WHERE session_id = ?",
            (session_id,),
        )

        logger.info(
            "Context reset voor sessie {}: {} berichten gecompacteerd, reden: {}",
            session_id, len(rows), reason,
        )
        return f"Context gereset. {len(rows)} berichten samengevat, sessie blijft actief."

    # --- Conversation history ---

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
        token_count: int | None = None,
    ) -> None:
        """Voeg een bericht toe aan de conversatiegeschiedenis."""
        tokens = token_count or self._estimate_tokens(content)
        cursor = await self._db.db.execute(
            "INSERT INTO conversation_history "
            "(session_id, role, content, tool_calls, tool_call_id, token_count, is_compacted) "
            "VALUES (?, ?, ?, ?, ?, ?, 0)",
            (
                session_id,
                role,
                content,
                json.dumps(tool_calls) if tool_calls else None,
                tool_call_id,
                tokens,
            ),
        )
        await self._db.db.commit()
        row_id = cursor.lastrowid
        await self._db.execute(
            "UPDATE sessions SET message_count = message_count + 1, "
            "token_count = token_count + ? WHERE id = ?",
            (tokens, session_id),
        )

        # Achtergrond embedding (alleen voor user/assistant berichten met inhoud)
        if self._on_message_stored and role in ("user", "assistant") and content.strip() and row_id:
            asyncio.create_task(self._on_message_stored(row_id, content))

    async def get_context(
        self, session_id: str, max_tokens: int
    ) -> tuple[list[dict[str, Any]], bool]:
        """Haal conversatiecontext op voor de LLM.

        Returns:
            (messages, needs_compaction) -- messages in chronologische volgorde,
            needs_compaction als totale actieve tokens > threshold.
        """
        cursor = await self._db.db.execute(
            "SELECT role, content, tool_calls, tool_call_id, token_count "
            "FROM conversation_history "
            "WHERE session_id = ? AND is_compacted = 0 "
            "ORDER BY created_at DESC, id DESC",
            (session_id,),
        )
        rows = await cursor.fetchall()

        # Tel tokens terug, stop wanneer max bereikt
        messages: list[dict[str, Any]] = []
        total_tokens = 0
        # Gebruik content-gebaseerde schatting voor compaction check (robuust tegen opgeblazen DB waarden)
        total_active_tokens = sum(self._estimate_tokens(r["content"]) for r in rows)

        for idx, row in enumerate(rows):
            row_tokens = row["token_count"] or self._estimate_tokens(row["content"])
            exceeds_budget = total_tokens + row_tokens > max_tokens
            beyond_minimum = idx >= self._settings.session_min_messages
            if exceeds_budget and messages and beyond_minimum:
                break
            msg: dict[str, Any] = {"role": row["role"], "content": row["content"]}
            if row["tool_calls"]:
                msg["tool_calls"] = json.loads(row["tool_calls"])
            if row["tool_call_id"]:
                msg["tool_call_id"] = row["tool_call_id"]
            messages.append(msg)
            total_tokens += row_tokens

        # Chronologische volgorde
        messages.reverse()

        # Sanitize: verwijder orphaned tool results/calls na truncatie
        messages = self._sanitize_tool_pairs(messages)

        needs_compaction = (
            total_active_tokens > self._settings.compaction_token_threshold
            or len(rows) > self._settings.compaction_message_threshold
        )

        return messages, needs_compaction

    async def get_latest_summary(self, session_id: str) -> str | None:
        """Haal de meest recente compaction samenvatting op."""
        result = await self._db.fetch_one(
            "SELECT summary FROM compaction_summaries "
            "WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
            (session_id,),
        )
        return result["summary"] if result else None

    # --- Background compaction ---

    async def maybe_compact(self, session_id: str, llm: Any) -> None:
        """Start compaction als achtergrondtaak als dat nodig is (non-blocking).

        Gebruikt task tracking om dubbele compaction te voorkomen.
        De _compact methode is idempotent: als er niets te compacten is, stopt hij.
        """
        existing = self._compaction_tasks.get(session_id)
        if existing and not existing.done():
            logger.debug("Compaction al actief voor sessie {}", session_id)
            return
        task = asyncio.create_task(self._compact(session_id, llm))
        self._compaction_tasks[session_id] = task
        task.add_done_callback(lambda _: self._compaction_tasks.pop(session_id, None))

    async def cancel_pending_compactions(self) -> None:
        """Cancel alle lopende compaction tasks en wacht tot ze klaar zijn."""
        tasks_to_cancel = []
        for sid, task in list(self._compaction_tasks.items()):
            if not task.done():
                task.cancel()
                tasks_to_cancel.append(task)
                logger.debug("Compaction gecanceld voor sessie {}", sid)
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
        self._compaction_tasks.clear()

    async def _compact(self, session_id: str, llm: Any) -> None:
        """Voer compaction uit: extraheer feiten, vat samen, markeer als gecompacteerd."""
        lock = self._compaction_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            try:
                await self._do_compact(session_id, llm)
            except asyncio.CancelledError:
                logger.info("Compaction gecanceld voor sessie {} (shutdown)", session_id)
            except Exception as e:
                logger.error("Compaction fout voor sessie {}: {!r}", session_id, e)
                if self._error_capture:
                    await self._error_capture.capture(
                        "session_manager", e, context={"session_id": session_id}
                    )
                self._compaction_locks.pop(session_id, None)

    async def _do_compact(self, session_id: str, llm: Any) -> None:
        """Interne compaction logica."""
        keep = self._settings.compaction_recent_keep

        # Haal alle actieve berichten op (inclusief tool_calls voor context)
        cursor = await self._db.db.execute(
            "SELECT id, role, content, tool_calls, tool_call_id, token_count "
            "FROM conversation_history "
            "WHERE session_id = ? AND is_compacted = 0 "
            "ORDER BY created_at ASC",
            (session_id,),
        )
        rows = await cursor.fetchall()
        rows = [dict(r) for r in rows]

        if len(rows) <= keep:
            return

        to_compact = rows[:-keep]
        tokens_before = sum(r["token_count"] or 0 for r in to_compact)

        # Bouw conversatietekst (inclusief tool call info)
        parts: list[str] = []
        for r in to_compact:
            line = f"{r['role'].upper()}: {r['content']}"
            if r.get("tool_calls"):
                try:
                    tc_data = json.loads(r["tool_calls"])
                    tc_names = [tc["function"]["name"] for tc in tc_data if "function" in tc]
                    if tc_names:
                        line += f" [tools: {', '.join(tc_names)}]"
                except (json.JSONDecodeError, KeyError, TypeError):
                    pass
            if r.get("tool_call_id"):
                line = f"TOOL_RESULT ({r['tool_call_id']}): {r['content']}"
            parts.append(line)
        conversation = "\n".join(parts)

        # Stap 1: Pre-compaction flush -- extraheer feiten
        logger.info("Compaction stap 1: feiten extraheren ({} berichten)", len(to_compact))
        facts_response = await llm.chat(
            [{"role": "user", "content": EXTRACT_FACTS_PROMPT.format(conversation=conversation)}],
            model=self._compaction_model,
            temperature=0.3,
            max_tokens=512,
            caller="compaction",
        )
        facts = facts_response.content

        # Stap 2: Samenvatten (cumulatief: vorige summary meenemen)
        logger.info("Compaction stap 2: samenvatten")
        prev_summary = await self.get_latest_summary(session_id)
        prev_section = (
            f"\nEERDERE SAMENVATTING (integreer in nieuwe samenvatting):\n{prev_summary}\n"
            if prev_summary else ""
        )
        summary_response = await llm.chat(
            [{"role": "user", "content": SUMMARIZE_PROMPT.format(
                facts=facts,
                conversation=conversation,
                max_tokens=self._settings.compaction_summary_max_tokens,
                previous_summary_section=prev_section,
            )}],
            model=self._compaction_model,
            temperature=0.4,
            max_tokens=self._settings.compaction_summary_max_tokens,
            caller="compaction",
        )
        summary = summary_response.content

        # Markeer oude berichten als gecompacteerd
        ids = [r["id"] for r in to_compact]
        placeholders = ",".join("?" for _ in ids)
        await self._db.execute(
            f"UPDATE conversation_history SET is_compacted = 1 WHERE id IN ({placeholders})",
            tuple(ids),
        )

        # Sla samenvatting op
        tokens_after = self._estimate_tokens(summary)
        await self._db.insert("compaction_summaries", {
            "session_id": session_id,
            "summary": summary,
            "messages_compacted": len(to_compact),
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
        })

        # Cleanup: behoud alleen de nieuwste summary (is cumulatief)
        await self._db.db.execute(
            "DELETE FROM compaction_summaries "
            "WHERE session_id = ? AND id != (SELECT MAX(id) FROM compaction_summaries WHERE session_id = ?)",
            (session_id, session_id),
        )
        await self._db.db.commit()

        # Update session stats
        await self._db.execute(
            "UPDATE sessions SET compaction_count = compaction_count + 1 WHERE id = ?",
            (session_id,),
        )

        logger.info(
            "Compaction voltooid: {} berichten, {} -> {} tokens",
            len(to_compact), tokens_before, tokens_after,
        )

        # Notificeer de gebruiker dat compaction klaar is
        if self.on_background_complete:
            try:
                await self.on_background_complete(
                    session_id,
                    f"Compaction klaar: {len(to_compact)} berichten samengevat "
                    f"({tokens_before} -> {tokens_after} tokens).",
                )
            except Exception as e:
                logger.warning("Achtergrondnotificatie mislukt: {}", e)

    # --- Helpers ---

    @staticmethod
    def _sanitize_tool_pairs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Verwijder orphaned tool results en tool calls zonder bijbehorend paar.

        Na token-truncatie kunnen tool results voorkomen zonder hun tool_call,
        of tool_calls zonder hun results. Dit veroorzaakt API errors bij
        providers die volledige paren vereisen.
        """
        # Verzamel alle tool_call IDs uit assistant berichten
        defined_call_ids: set[str] = set()
        for msg in messages:
            for tc in msg.get("tool_calls") or []:
                if tc_id := tc.get("id"):
                    defined_call_ids.add(tc_id)

        # Verzamel alle tool_call_ids die door tool results worden gerefereerd
        referenced_call_ids: set[str] = set()
        for msg in messages:
            if msg.get("tool_call_id"):
                referenced_call_ids.add(msg["tool_call_id"])

        # Orphaned results: tool_call_id verwijst naar een call die niet in context zit
        orphaned_result_ids = referenced_call_ids - defined_call_ids
        # Orphaned calls: tool_call zonder bijbehorend result
        orphaned_call_ids = defined_call_ids - referenced_call_ids

        if not orphaned_result_ids and not orphaned_call_ids:
            return messages

        if orphaned_result_ids:
            logger.debug("Orphaned tool results verwijderd: {}", orphaned_result_ids)
        if orphaned_call_ids:
            logger.debug("Orphaned tool calls gestript: {}", orphaned_call_ids)

        sanitized: list[dict[str, Any]] = []
        for msg in messages:
            # Skip orphaned tool results
            if msg.get("tool_call_id") and msg["tool_call_id"] in orphaned_result_ids:
                continue

            # Strip orphaned tool_calls uit assistant berichten
            if msg.get("tool_calls") and orphaned_call_ids:
                filtered = [
                    tc for tc in msg["tool_calls"]
                    if tc.get("id") not in orphaned_call_ids
                ]
                if filtered:
                    msg = {**msg, "tool_calls": filtered}
                else:
                    # Alle tool_calls waren orphaned -- verwijder key
                    msg = {k: v for k, v in msg.items() if k != "tool_calls"}

            sanitized.append(msg)

        return sanitized

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Schat het aantal tokens (simpele heuristiek: ~4 chars per token)."""
        return len(text) // 4
