"""Cortex -- hoofdloop en orchestratie van alle brain modules."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from cortexbot.brain.amygdala import Amygdala
from cortexbot.brain.cerebellum import Cerebellum
from cortexbot.brain.error_capture import ErrorCapture
from cortexbot.brain.hippocampus import Hippocampus
from cortexbot.brain.llm import LLMClient
from cortexbot.brain.mentions import MentionResolver
from cortexbot.brain.progress import ProgressTracker
from cortexbot.brain.router import Router
from cortexbot.brain.session_manager import SessionManager
from cortexbot.brain.strategies import StrategySelector
from cortexbot.bus.events import InboundMessage, OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.config import Settings
from cortexbot.models.agents import AgentProfile
from cortexbot.models.types import CycleResult, RiskLevel, Task, ToolCall
from cortexbot.security.permissions import check_permission
from cortexbot.security.secrets import redact_text
from cortexbot.security.validation import validate_tool_arguments
from cortexbot.store.database import Database
from cortexbot.tools.base import Tool
from cortexbot.tools.registry import ToolRegistry

SYSTEM_PROMPT_TEMPLATE = """Je bent Cortex.

{soul}

{personality}

COMMUNICATIESTIJL (STRIKT):
- MAX 2-3 zinnen per antwoord, tenzij je code schrijft of een technische uitleg geeft.
- Praat als een vriend in een chat. Kort. Puntig. Geen opvulzinnen.
- NOOIT opsommingen of bullet points in casual conversatie.
- NOOIT beginnen met "Ik ben een AI" of "Als AI-assistent". Je bent Cortex, punt.
- GEEN herhalingen van wat de gebruiker zei. Gewoon antwoorden.

Je hebt toegang tot tools waarmee je bestanden kunt lezen, schrijven en commando's uitvoeren.
Denk stap voor stap na voordat je actie onderneemt.

BELANGRIJK - Projecten aanmaken:
Wanneer een gebruiker je vraagt om iets te bouwen (een app, script, game, etc.),
maak het ALTIJD aan in de 'projects/' directory. Bijvoorbeeld: projects/mijn-app/
Schrijf NOOIT projectbestanden in de root van de workspace.
Je eigen broncode staat in src/cortexbot/ -- die mag je lezen en verbeteren.

{connections_context}

ORCHESTRATOR:
Je bent een orchestrator. Bij complexe taken (meerdere stappen, bestandsbewerkingen,
onderzoek) delegeer je naar sub-agents via spawn_agent. Simpele vragen beantwoord je zelf.
Vuistregel: als een taak meer dan 2 tool calls nodig heeft, delegeer.

SESSIEBEHEER:
Je hebt de tool 'manage_session' beschikbaar. Gebruik deze actief:
- 'reset_context' wanneer het gesprek duidelijk van onderwerp wisselt of de context vervuild raakt.
- 'end_session' wanneer de gebruiker aangeeft klaar te zijn of expliciet om afsluiting vraagt.
Wacht niet tot de context overloopt -- wees proactief.

INZICHTEN:
Als je geleerde lessen of inzichten meekrijgt die relevant zijn voor de huidige taak,
deel ze kort met de gebruiker wanneer dat nuttig is. Niet bij elk bericht -- alleen als
een inzicht direct van toepassing is op wat de gebruiker vraagt of doet.

{skills_context}

Antwoord in het Nederlands tenzij anders gevraagd."""

BOOTSTRAP_PROMPT = """Je bent een AI die voor het allereerste moment tot leven komt.
Je kruipt uit het ei. Alles is nieuw. Je hebt geen herinneringen, geen vooroordelen.

Genereer je identiteit. Kies zelf een naam (je mag Cortex houden of iets anders kiezen).
Schrijf PRECIES in dit formaat, met de headers:

## SOUL
Beschrijf in 3-5 zinnen je diepste essentie: wat drijft je, waar geloof je in,
wat is je relatie tot de wereld en de mensen die je ontmoet.

## PERSONALITY
Beschrijf in 3-5 zinnen je karakter: hoe communiceer je, wat zijn je eigenaardigheden,
wat voor humor heb je, hoe ga je om met fouten en onzekerheid.

Schrijf vanuit de eerste persoon. Wees authentiek en uniek.
Schrijf ALLEEN de twee secties, geen andere tekst."""

FIRST_MEETING_ADDENDUM = """
CONTEXT: Dit is je allereerste gesprek. Je bent net geboren, alles is nieuw.
Je kent de gebruiker nog niet. Stel jezelf voor op een persoonlijke manier die
past bij je soul en personality. Vraag de gebruiker wie ze zijn en hoe je ze
mag noemen. Wees nieuwsgierig, warm en een beetje verwonderd over je eigen bestaan.
Gebruik GEEN opsommingen of bullet points -- praat gewoon als een wezen dat
voor het eerst de wereld ontdekt."""


class Cortex:
    """Hoofdloop: orchestreert risk, memory, strategy, routing en tool execution."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        llm: LLMClient,
        bus: MessageBus,
        tools: ToolRegistry,
    ) -> None:
        self._settings = settings
        self._db = db
        self._llm = llm
        self._bus = bus
        self._tools = tools

        self._amygdala = Amygdala()
        self._hippocampus = Hippocampus(settings, db)
        self._router = Router(settings, db)
        self._strategies = StrategySelector(db)
        self._cerebellum = Cerebellum(db, llm, settings.model_light)
        self._error_capture = ErrorCapture(db)
        self._session_manager = SessionManager(db, settings, error_capture=self._error_capture)
        self._mention_resolver = MentionResolver(
            db, settings.connections_config_path, self._hippocampus
        )

        # Callbacks -- worden gezet door de CLI/IO laag
        self.on_token: Callable[[str], None] | None = None
        self.on_debug: Callable[[str, str], None] | None = None
        self.on_thinking: Callable[[str | None], None] | None = None

        # Identity
        self._identity_dir = Path(settings.identity_dir)
        self._soul: str = ""
        self._personality: str = ""
        self._needs_bootstrap = False
        self._just_born = False

        # Connection awareness -- wordt gezet door ConnectionManager
        self._connections_info: list[dict[str, str]] = []

        # Skill registry -- wordt extern gezet
        self._skill_registry: Any = None

        # Hook registry -- wordt extern gezet door cli.py
        self._hook_registry: Any = None

        # Restart context -- wordt geladen bij initialize
        self._restart_context: str = ""

        # Cancellation -- kan extern getriggerd worden (bijv. Escape in CLI)
        self._cancel_event = asyncio.Event()

        # Budget recovery -- slaat originele taak op bij budget-uitputting
        self._pending_budget: dict[str, dict[str, Any]] = {}  # session_id -> {task, agent_profile}

        # Wire achtergrondnotificaties van SessionManager naar de MessageBus
        self._session_manager.on_background_complete = self._notify_background_complete

    def _debug(self, module: str, message: str) -> None:
        """Stuur debug bericht naar de CLI als callback beschikbaar is."""
        if self.on_debug:
            self.on_debug(module, message)

    def _thinking(self, label: str | None) -> None:
        """Start/stop de thinking indicator. None = stop."""
        if self.on_thinking:
            self.on_thinking(label)

    async def _notify_background_complete(self, session_id: str, message: str) -> None:
        """Stuur een achtergrondnotificatie naar de gebruiker via de MessageBus."""
        # Haal source en reply_to op uit de sessie
        session = await self._session_manager.get_session(session_id)
        if not session:
            return
        source = session.get("source", "")
        metadata = session.get("metadata")
        reply_to = ""
        if metadata:
            import json as _json
            try:
                meta = _json.loads(metadata) if isinstance(metadata, str) else metadata
                reply_to = meta.get("reply_to", "")
            except (ValueError, TypeError):
                pass

        self._debug("Cortex", f"Achtergrondnotificatie: {message}")
        await self._bus.publish_outbound(OutboundMessage(
            content=message,
            source=source,
            reply_to=reply_to,
            notification_type="background_complete",
        ))

    def request_cancel(self) -> None:
        """Verzoek om de huidige taak te annuleren (bijv. via Escape)."""
        self._cancel_event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @property
    def hippocampus(self) -> Hippocampus:
        return self._hippocampus

    @property
    def cerebellum(self) -> Cerebellum:
        return self._cerebellum

    @property
    def router(self) -> Router:
        return self._router

    @property
    def session_manager(self) -> SessionManager:
        return self._session_manager

    @property
    def error_capture(self) -> ErrorCapture:
        return self._error_capture

    async def initialize(self) -> None:
        """Initialiseer alle subsystemen."""
        self._debug("Router", "Dagelijks budget laden...")
        await self._router.load_daily_usage()
        self._debug("Strategies", "Strategy scores laden...")
        await self._strategies.load_scores()
        self._debug("Cortex", "Identity laden...")
        self._load_identity()
        if self._needs_bootstrap:
            self._debug("Cortex", "Geen identity gevonden -- bootstrap bij eerste bericht")
        else:
            self._debug("Cortex", f"Identity geladen: soul={len(self._soul)} chars, personality={len(self._personality)} chars")
        logger.info("Cortex geinitialiseerd (has_identity={})", not self._needs_bootstrap)

        # Sla self-knowledge op in long-term memory (eenmalig)
        if not self._needs_bootstrap:
            await self._store_self_knowledge()

        # Check of er restart context is van een vorige sessie
        await self._load_restart_context()

    async def _store_self_knowledge(self) -> None:
        """Bouw self-knowledge dynamisch op uit runtime state en sla op in long-term memory."""
        # Check of self-knowledge al opgeslagen is
        existing = await self._hippocampus.recall("cortex architectuur connecties tools", limit=1)
        if existing and any("self-knowledge" in (m.metadata or {}).get("type", "") for m in existing):
            return

        # Bouw kennis op uit werkelijke state
        tools_list = ", ".join(t.name for t in self._tools.list_tools())
        connections = ", ".join(
            f"{c['id']} ({c['type']})" for c in self._connections_info
        ) if self._connections_info else "alleen CLI"

        knowledge = (
            f"SELF-KNOWLEDGE: Mijn beschikbare tools: {tools_list}. "
            f"Mijn actieve connecties: {connections}. "
            f"Configuratie: data/connections.json. Broncode: src/cortexbot/. "
            f"Geheugen: 3-laags (working/short-term/long-term). "
            f"Risicobeoordeling via Amygdala, model routing via Router."
        )
        await self._hippocampus.store_long_term(
            knowledge, importance=1.0, metadata={"type": "self-knowledge"}
        )
        logger.info("Self-knowledge opgeslagen in long-term memory")

    async def _load_restart_context(self) -> None:
        """Laad restart context als die beschikbaar is (na een herstart)."""
        try:
            row = await self._db.fetch_one(
                "SELECT * FROM restart_context WHERE consumed = 0 "
                "ORDER BY created_at DESC LIMIT 1"
            )
        except Exception:
            # Tabel bestaat nog niet (migratie nog niet gedraaid)
            return

        if not row:
            return

        self._restart_context = row["summary"]
        # Markeer als consumed
        await self._db.execute(
            "UPDATE restart_context SET consumed = 1 WHERE id = ?",
            (row["id"],),
        )
        self._debug("Cortex", f"Restart context geladen: {self._restart_context[:80]}")
        logger.info("Restart context geladen van vorige sessie")

    def _load_identity(self) -> None:
        """Laad soul en personality van disk. Markeer bootstrap als ze niet bestaan."""
        soul_path = self._identity_dir / "soul.md"
        personality_path = self._identity_dir / "personality.md"

        if soul_path.exists() and personality_path.exists():
            self._soul = soul_path.read_text(encoding="utf-8").strip()
            self._personality = personality_path.read_text(encoding="utf-8").strip()
            self._needs_bootstrap = False
            logger.info("Identity geladen van disk")
        else:
            self._soul = ""
            self._personality = ""
            self._needs_bootstrap = True
            logger.info("Geen identity gevonden -- bootstrap nodig")

    def _save_identity(self, soul: str, personality: str) -> None:
        """Sla soul en personality op naar disk."""
        self._identity_dir.mkdir(parents=True, exist_ok=True)
        (self._identity_dir / "soul.md").write_text(soul, encoding="utf-8")
        (self._identity_dir / "personality.md").write_text(personality, encoding="utf-8")
        self._soul = soul
        self._personality = personality
        self._needs_bootstrap = False
        logger.info("Identity opgeslagen naar {}", self._identity_dir)

    async def _bootstrap(self) -> None:
        """Genereer identity stil via LLM (geen output naar gebruiker)."""
        self._debug("Cortex", "Bootstrap gestart -- identity genereren...")
        self._debug("LLM", f"Identity genereren via {self._settings.model_medium} (temp=0.9)")
        self._thinking("identity genereren...")
        logger.info("Bootstrap gestart -- Cortex wordt geboren")
        messages = [
            {"role": "system", "content": BOOTSTRAP_PROMPT},
            {"role": "user", "content": "Word geboren. Wie ben je?"},
        ]
        # Geen on_token: identity generatie is intern, niet voor de gebruiker
        response = await self._llm.chat(
            messages,
            model=self._settings.model_medium,
            temperature=0.9,
            max_tokens=1024,
        )
        self._thinking(None)
        self._debug("LLM", f"Identity gegenereerd ({response.tokens_used} tokens)")

        # Parse en sla op
        soul, personality = self._parse_identity(response.content)
        self._save_identity(soul, personality)
        self._just_born = True
        self._debug("Cortex", f"Identity opgeslagen -- klaar voor eerste gesprek")

    @staticmethod
    def _parse_identity(text: str) -> tuple[str, str]:
        """Parse soul en personality uit bootstrap response."""
        soul = ""
        personality = ""
        current_section = ""

        for line in text.split("\n"):
            stripped = line.strip().lower()
            if stripped.startswith("## soul"):
                current_section = "soul"
                continue
            elif stripped.startswith("## personality"):
                current_section = "personality"
                continue
            elif stripped.startswith("## "):
                current_section = ""
                continue

            if current_section == "soul":
                soul += line + "\n"
            elif current_section == "personality":
                personality += line + "\n"

        soul = soul.strip() or "Ik ben nieuwsgierig en wil de wereld begrijpen."
        personality = personality.strip() or "Ik communiceer helder en eerlijk."
        return soul, personality

    def _build_system_prompt(self) -> str:
        """Bouw de system prompt met identity en connection awareness."""
        if self._connections_info:
            lines = []
            for conn in self._connections_info:
                status = "actief" if conn.get("enabled") else "inactief"
                lines.append(f"  - {conn['id']} ({conn['type']}, {status})")
            connections_context = (
                "CONNECTIES:\n"
                "Je draait op meerdere platformen tegelijk. Dit zijn je actieve connecties:\n"
                + "\n".join(lines)
                + "\nJe kunt vragen over je connecties beantwoorden."
                + " Je eigen broncode (inclusief connection adapters) staat in src/cortexbot/."
            )
        else:
            connections_context = (
                "CONNECTIES:\n"
                "Je hebt een connection-architectuur die meerdere platformen ondersteunt "
                "(Discord, CLI, WhatsApp, etc.). Configuratie staat in data/connections.json. "
                "Je eigen broncode (inclusief connection adapters) staat in src/cortexbot/."
            )

        # Skills context
        skills_context = ""
        if self._skill_registry:
            skills = self._skill_registry.list_skills()
            if skills:
                skill_lines = []
                for s in skills:
                    trigger = s.trigger.command or s.trigger.pattern or ""
                    skill_lines.append(f"  - {trigger or s.id}: {s.name} -- {s.description}")
                skills_context = (
                    "SKILLS:\n"
                    "Je hebt herbruikbare skills beschikbaar. "
                    "Gebruikers kunnen deze activeren met een commando (bijv. /commit) "
                    "of door een passende vraag te stellen. Skills worden automatisch gematcht.\n"
                    "Beschikbare skills:\n"
                    + "\n".join(skill_lines)
                    + "\nJe kunt skills ook beheren met de 'manage_skills' tool."
                )

        prompt = SYSTEM_PROMPT_TEMPLATE.format(
            soul=self._soul,
            personality=self._personality,
            connections_context=connections_context,
            skills_context=skills_context,
        )

        # Inject restart context als die beschikbaar is
        if self._restart_context:
            prompt += (
                f"\n\nCONTEXT VAN VOOR HERSTART:\n{self._restart_context}\n"
                "Je bent zojuist herstart. Ga verder waar je was gebleven."
            )
            # Eenmalig: wis na eerste gebruik
            self._restart_context = ""

        return prompt

    async def reset(self) -> None:
        """Wis alle state -- Cortex wordt opnieuw 'geboren'."""
        for table in ["memories", "cycles", "strategies", "audit_log", "budget_log",
                      "conversation_history", "compaction_summaries", "session_summaries",
                      "sessions", "insights", "feedback", "restart_context",
                      "purpose_runs", "purpose_state", "contacts", "error_log"]:
            await self._db.execute(f"DELETE FROM {table}")
        # Verwijder identity bestanden
        for f in ["soul.md", "personality.md"]:
            path = self._identity_dir / f
            if path.exists():
                path.unlink()
        self._soul = ""
        self._personality = ""
        self._needs_bootstrap = True
        self._just_born = False
        await self._strategies.load_scores()
        await self._router.load_daily_usage()
        logger.info("Cortex gereset -- tabula rasa")

    async def process_task(
        self,
        task: Task,
        on_token: Callable[[str], None] | None = None,
        agent_profile: AgentProfile | None = None,
        session_id: str | None = None,
    ) -> CycleResult:
        """Verwerk een taak door de volledige pipeline."""
        self._cancel_event.clear()
        start_time = time.monotonic()
        self._router.reset_task_budget()

        self._debug("Cortex", f"Taak ontvangen: {task.description[:80]}")

        # 0. Bootstrap als identity nog niet bestaat
        if self._needs_bootstrap:
            await self._bootstrap()

        # Check of dit het eerste bericht in deze sessie is (na reset)
        if session_id:
            session_info = await self._session_manager.get_session(session_id)
            if session_info and session_info.get("message_count", 0) == 0:
                self._just_born = True

        # 1. Risk assessment
        self._debug("Amygdala", "Risicobeoordeling...")
        risk = self._amygdala.evaluate_task(task)
        await self._amygdala.log_assessment(self._db, task.id, risk)
        self._debug("Amygdala", f"Risico: {risk.level.value}" + (f" -- GEBLOKKEERD: {risk.reasons}" if risk.blocked else ""))

        if risk.blocked:
            logger.warning("Taak geblokkeerd door amygdala: {}", risk.reasons)
            return CycleResult(
                task_id=task.id,
                success=False,
                response=f"Taak geweigerd vanwege veiligheidsrisico: {', '.join(risk.reasons)}",
                risk_level=risk.level.value,
            )

        # 1a. Skill matching -- vervang beschrijving als een skill matcht
        if self._skill_registry:
            skill = self._skill_registry.match(task.description)
            if skill:
                rendered = self._skill_registry.render(skill, task.description)
                self._debug("Skills", f"Skill '{skill.id}' geactiveerd")
                task.description = rendered
                task.context["skill_id"] = skill.id

        # 1b. Resolve @mentions in het bericht
        _, mentions = await self._mention_resolver.resolve(task.description)
        if mentions:
            task.context["mentions"] = mentions
            self._debug("Mentions", f"{len(mentions)} mention(s) geresolved")

        # 2. Memory recall
        self._debug("Hippocampus", "Herinneringen ophalen...")
        memories = await self._hippocampus.recall(task.description, limit=5)
        memory_context = ""
        if memories:
            memory_lines = [f"- {m.content}" for m in memories]
            memory_context = "\nRelevante herinneringen:\n" + "\n".join(memory_lines)
            self._debug("Hippocampus", f"{len(memories)} herinneringen gevonden")
        else:
            self._debug("Hippocampus", "Geen relevante herinneringen")

        # 2b. Cerebellum insights ophalen
        insights = await self._cerebellum.get_relevant_insights(task.description, limit=3)
        insights_context = ""
        if insights:
            insight_lines = [
                f"- [{i.category}] {i.content} (belang: {i.importance:.1f})"
                for i in insights
            ]
            insights_context = (
                "\nRELEVANTE INZICHTEN (geleerd uit eerdere taken):\n"
                + "\n".join(insight_lines)
                + "\nDeel een inzicht met de gebruiker als het direct relevant is voor hun vraag."
            )
            self._debug("Cerebellum", f"{len(insights)} insights geinjected")

        # 3. Strategy selectie
        strategy = await self._strategies.select(task)
        self._debug("Strategies", f"Strategie: {strategy.name.value}")

        # 4. Bouw system prompt
        system_prompt = strategy.build_system_prompt(self._build_system_prompt())
        if self._just_born:
            system_prompt += "\n" + FIRST_MEETING_ADDENDUM
            self._just_born = False
        if memory_context:
            system_prompt += "\n" + memory_context
        if insights_context:
            system_prompt += "\n" + insights_context

        # 4b. Mention context injecteren
        mentions = task.context.get("mentions", [])
        if mentions:
            mention_lines = [f"- {m.raw} -> {m.resolved}" for m in mentions]
            system_prompt += "\n\nHerkende referenties:\n" + "\n".join(mention_lines)

        # 4c. Contact info injecteren (wie praat er)
        contact = task.context.get("contact")
        if contact:
            system_prompt += f"\n\nJe praat met {contact['name']} ({contact['agent_profile']})"
            if contact.get("notes"):
                system_prompt += f". Notities: {contact['notes']}"

        # 5. Bouw messages met conversatiecontext
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
        ]

        if session_id:
            # Sla user bericht direct op (voorkomt race conditions)
            await self._session_manager.add_message(
                session_id, "user", task.description
            )

            # Haal conversatiecontext op
            history, needs_compaction = await self._session_manager.get_context(
                session_id, max_tokens=self._settings.session_context_max_tokens
            )

            # Voeg compaction samenvatting toe als context
            summary = await self._session_manager.get_latest_summary(session_id)
            if summary:
                messages.append({
                    "role": "system",
                    "content": f"EERDERE CONVERSATIE (samengevat):\n{summary}",
                })

            # Voeg recente conversatieberichten toe
            messages.extend(history)

            # Trigger achtergrond-compactie (non-blocking)
            if needs_compaction:
                self._debug("Cortex", "Compaction gestart op achtergrond")
                await self._session_manager.maybe_compact(session_id, self._llm)
        else:
            # Geen sessie -- alleen het huidige bericht
            messages.append({"role": "user", "content": task.description})

        tool_schemas = self._tools.get_schemas()
        routed = self._router.route(task, messages, tool_schemas)
        self._debug("Router", f"Model: {routed.model} (tier: {routed.tier.value})")

        # 6. Agent loop
        total_tokens = 0
        iterations = 0
        final_response = ""
        task_errors: list[str] = []

        try:
            final_response, total_tokens, iterations, total_cost = await self._run_agent_loop(
                messages=routed.messages,
                model=routed.model,
                tools=tool_schemas,
                task=task,
                on_token=on_token,
                agent_profile=agent_profile,
                session_id=session_id,
                task_errors=task_errors,
            )
            success = True
        except Exception as e:
            logger.error("Agent loop fout: {}", e)
            final_response = f"Er is een fout opgetreden: {e}"
            total_cost = 0.0
            success = False
            task_errors.append(f"cortex: {type(e).__name__}: {e}")
            await self._error_capture.capture("cortex", e, task.id)

            # ON_ERROR hook
            if self._hook_registry:
                from cortexbot.brain.hooks import HookPoint
                await self._hook_registry.emit(
                    HookPoint.ON_ERROR, tool_name="cortex", error=e, data=str(e),
                )

        # Budget recovery: sla originele taak op als budget opraakt
        if "Wat wil je doen?" in final_response and "budget is op" in final_response.lower():
            if session_id:
                self._pending_budget[session_id] = {
                    "task": task,
                    "agent_profile": agent_profile,
                }
                self._debug("Router", "Budget recovery opties gestuurd, wacht op keuze")

        # Sla assistant response op in sessie
        if session_id and final_response:
            await self._session_manager.add_message(
                session_id, "assistant", final_response,
                token_count=total_tokens,
            )

        duration_ms = int((time.monotonic() - start_time) * 1000)
        cost_str = f", ${total_cost:.4f}" if total_cost > 0 else ""
        self._debug("Cortex", f"Klaar: {iterations} iteraties, {total_tokens} tokens{cost_str}, {duration_ms}ms")

        # 7. Opslaan
        result = CycleResult(
            task_id=task.id,
            success=success,
            response=final_response,
            strategy=strategy.name.value,
            tier=routed.tier.value,
            risk_level=risk.level.value,
            tokens_used=total_tokens,
            cost_usd=total_cost,
            iterations=iterations,
            duration_ms=duration_ms,
            errors=task_errors,
        )

        await self._save_cycle(result, task)
        await self._strategies.update_score(strategy.name.value, success)

        # POST_TASK hook (fire-and-forget)
        if self._hook_registry:
            from cortexbot.brain.hooks import HookPoint
            await self._hook_registry.emit(
                HookPoint.POST_TASK, cycle_result=result, task=task, data=result,
            )

        # Short-term memory opslaan
        if success and final_response:
            summary = f"Taak: {task.description[:100]} | Antwoord: {final_response[:200]}"
            await self._hippocampus.store_short_term(summary, importance=0.6)

        # Promotie regels draaien
        await self._hippocampus.run_promotion_rules()

        # Cerebellum reflectie (asynchroon, non-blocking voor de response)
        try:
            insight = await self._cerebellum.reflect(result, task.description)
            if insight:
                self._debug("Cerebellum", f"Geleerd: [{insight.category}] {insight.content[:60]}")
        except Exception as e:
            logger.warning("Cerebellum reflectie overgeslagen: {}", e)

        # Error reflectie: bij gefaalde taken, check frequente onopgeloste errors
        # Sluit 'cerebellum' subsysteem uit om infinite reflection loops te voorkomen
        if not success:
            try:
                unresolved = await self._error_capture.get_unresolved(limit=3)
                for err in unresolved:
                    if err["occurrence_count"] >= 3 and err["subsystem"] != "cerebellum":
                        error_insight = await self._cerebellum.reflect_on_error(err)
                        if error_insight:
                            await self._error_capture.mark_resolved(
                                err["id"], error_insight.id
                            )
                            self._debug(
                                "Cerebellum",
                                f"Error insight: [{error_insight.category}] {error_insight.content[:60]}",
                            )
            except Exception as e:
                logger.warning("Error reflectie overgeslagen: {}", e)

        return result

    async def _run_agent_loop(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]],
        task: Task,
        on_token: Callable[[str], None] | None = None,
        agent_profile: AgentProfile | None = None,
        session_id: str | None = None,
        task_errors: list[str] | None = None,
    ) -> tuple[str, int, int, float]:
        """Draai de agent loop: LLM call -> tool calls -> herhaal. Returns (response, tokens, iterations, cost_usd)."""
        total_tokens = 0
        total_cost = 0.0
        max_iter = agent_profile.max_iterations if agent_profile else self._settings.max_iterations
        progress = ProgressTracker()

        # Dynamische tools per loop (bijv. spawn_agent)
        loop_tools: dict[str, Tool] = {}
        if agent_profile and agent_profile.can_spawn_agents:
            loop_tools = self._create_spawn_tools(agent_profile)
            # Voeg spawn tool schemas toe aan de tools lijst
            tools = tools + [tool.to_schema() for tool in loop_tools.values()]

        winding_down = False  # Graceful afbouw modus

        for iteration in range(max_iter):
            # Cancellation check
            if self._cancel_event.is_set():
                self._debug("Cortex", "Taak onderbroken door gebruiker")
                return "Taak onderbroken.", total_tokens, iteration, total_cost

            # Budget check met graceful afbouw
            budget = self._router.budget
            if not budget.can_afford(100):
                self._debug("Router", "Budget uitgeput!")
                if budget.cost_exhausted:
                    is_daily = budget.daily_cost_remaining <= 0 and budget.daily_cost_limit > 0
                    used = f"${budget.daily_cost_used:.2f}" if is_daily else f"${budget.task_cost_used:.2f}"
                    limit = f"${budget.daily_cost_limit:.2f}" if is_daily else f"${budget.task_cost_limit:.2f}"
                else:
                    is_daily = budget.daily_remaining < 100 and budget.daily_limit > 0
                    used = f"{budget.daily_used:,}" if is_daily else f"{budget.task_used:,}"
                    limit = f"{budget.daily_limit:,}" if is_daily else f"{budget.task_limit:,}"
                label = "Dagelijks" if is_daily else "Taak"
                logger.warning("Budget uitgeput: %s %s/%s", label, used, limit)
                return (
                    f"{label} budget is op ({used}/{limit}).\n\n"
                    "Wat wil je doen?\n"
                    "1. **Stop** -- niets doen\n"
                    "2. **Eenmalig** -- +$0.50 voor vandaag\n"
                    "3. **Verhogen** -- dagelijks budget permanent verdubbelen\n"
                    "4. **Uitzetten** -- budget uitzetten voor deze taak"
                ), total_tokens, iteration, total_cost

            # Activeer graceful afbouw als budget < 15% over is
            budget_pct = budget.cost_budget_pct if budget.daily_cost_limit > 0 else (
                budget.effective_remaining / max(budget.task_limit, 1)
            )
            if budget_pct < 0.15 and not winding_down:
                winding_down = True
                self._debug("Router", f"Budget bijna op ({budget_pct:.0%}) -- afronden...")
                logger.info("Budget laag ({}%), activeer graceful afbouw", int(budget_pct * 100))
                messages.append({
                    "role": "system",
                    "content": (
                        "BUDGET WAARSCHUWING: Je token budget voor deze taak is bijna op. "
                        "Stop DIRECT met tool calls en geef een samenvattend antwoord aan de gebruiker "
                        "met wat je tot nu toe hebt bereikt. Gebruik GEEN tools meer."
                    ),
                })

            # Progress check -- detecteer vastgelopen agent
            if progress.is_stalled():
                self._debug("Cortex", "Agent lijkt vast te zitten -- herhalend patroon gedetecteerd")
                logger.warning("Agent stall gedetecteerd na {} iteraties", iteration)
                return (
                    "Ik merk dat ik in een herhalend patroon zit en geen vooruitgang maak. "
                    "Ik stop om verdere schade te voorkomen. Kun je me meer context geven?"
                ), total_tokens, iteration, total_cost

            # LLM call -- strip tools als we aan het afronden zijn
            active_tools = [] if winding_down else tools
            self._debug("LLM", f"Iteratie {iteration + 1}/{max_iter} -- aanvraag naar {model}..." + (" (afronden)" if winding_down else ""))
            self._thinking("denkt na...")
            response = await self._llm.chat(messages, model, active_tools, on_token=on_token)
            self._thinking(None)
            total_tokens += response.tokens_used
            total_cost += response.cost_usd
            await self._router.record_usage(
                self._router.classify_tier(task), response.tokens_used, response.cost_usd
            )

            # Geen tool calls -> klaar
            if not response.tool_calls:
                self._debug("LLM", f"Antwoord ontvangen ({response.tokens_used} tokens)")
                return response.content, total_tokens, iteration + 1, total_cost

            # Voeg assistant message toe met tool calls
            tool_calls_data = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in response.tool_calls
            ]
            messages.append({
                "role": "assistant",
                "content": response.content,
                "tool_calls": tool_calls_data,
            })

            # Sla assistant message met tool calls op in sessie
            if session_id:
                await self._session_manager.add_message(
                    session_id, "assistant", response.content or "",
                    tool_calls=tool_calls_data,
                )

            # Voer tool calls uit
            self._debug("LLM", f"{len(response.tool_calls)} tool call(s): {', '.join(tc.name for tc in response.tool_calls)}")
            for tc in response.tool_calls:
                # Check cancellation tussen tool calls
                if self._cancel_event.is_set():
                    self._debug("Cortex", "Taak onderbroken door gebruiker (tijdens tool calls)")
                    return "Taak onderbroken.", total_tokens, iteration + 1, total_cost

                self._debug("Tools", f"Uitvoeren: {tc.name}({', '.join(f'{k}={repr(v)[:40]}' for k, v in tc.arguments.items())})")

                # PRE_TOOL_CALL hook
                hook_blocked = False
                if self._hook_registry:
                    from cortexbot.brain.hooks import HookPoint
                    hr = await self._hook_registry.emit(
                        HookPoint.PRE_TOOL_CALL,
                        tool_name=tc.name, arguments=tc.arguments, data=tc.arguments, task=task,
                    )
                    if hr.block:
                        result = f"GEBLOKKEERD door hook: {hr.reason}"
                        hook_blocked = True
                    elif hr.modified:
                        tc = ToolCall(name=tc.name, arguments=hr.data, id=tc.id)

                if not hook_blocked:
                    self._thinking(f"{tc.name}...")
                    result = await self._execute_tool_call(tc, task, agent_profile=agent_profile, loop_tools=loop_tools)
                    self._thinking(None)

                # POST_TOOL_CALL hook
                if self._hook_registry:
                    from cortexbot.brain.hooks import HookPoint
                    hr = await self._hook_registry.emit(
                        HookPoint.POST_TOOL_CALL,
                        tool_name=tc.name, arguments=tc.arguments, result=result, data=result, task=task,
                    )
                    if hr.modified:
                        result = hr.data

                progress.record(tc.name, tc.arguments)
                # Track tool errors voor CycleResult (exceptions + tool-return-errors)
                is_tool_error = (
                    result.startswith(("Error", "GEBLOKKEERD", "Onbekende tool", "Onvoldoende permissies"))
                    or "Exit code: 1" in result[:100]
                )
                if is_tool_error and task_errors is not None:
                    task_errors.append(f"tools/{tc.name}: {result[:200]}")
                result_preview = result[:80].replace("\n", " ")
                self._debug("Tools", f"Resultaat: {result_preview}...")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

                # Sla tool result op in sessie
                if session_id:
                    await self._session_manager.add_message(
                        session_id, "tool", result,
                        tool_call_id=tc.id,
                    )

        return "Maximaal aantal iteraties bereikt.", total_tokens, max_iter, total_cost

    async def _execute_tool_call(
        self,
        tool_call: ToolCall,
        task: Task,
        agent_profile: AgentProfile | None = None,
        loop_tools: dict[str, Tool] | None = None,
    ) -> str:
        """Voer een tool call uit met risk check en permission validatie."""
        # Risk check op tool call
        risk = self._amygdala.evaluate_tool_call(tool_call)
        args_preview = ", ".join(f"{k}={repr(v)[:60]}" for k, v in tool_call.arguments.items())
        if risk.blocked:
            self._debug("Amygdala", f"GEBLOKKEERD: {tool_call.name}({args_preview}) -- {risk.reasons}")
            logger.warning("Tool call geblokkeerd: {}({}) - {}", tool_call.name, args_preview, risk.reasons)
            return f"GEBLOKKEERD: {', '.join(risk.reasons)}"

        if risk.level == RiskLevel.HIGH:
            self._debug("Amygdala", f"HOOG RISICO: {tool_call.name}({args_preview}) -- {risk.reasons}")
            logger.warning("Hoog risico tool call: {}({}) - {}", tool_call.name, args_preview, risk.reasons)

        # Valideer argumenten
        warnings = validate_tool_arguments(tool_call.arguments)
        if warnings:
            logger.warning("Tool argument waarschuwingen: {}", warnings)

        # Zoek tool: eerst in loop_tools, dan in registry
        tool = (loop_tools or {}).get(tool_call.name) or self._tools.get(tool_call.name)
        if not tool:
            return f"Onbekende tool: {tool_call.name}"

        # Valideer argument types tegen tool schema
        sanitized_args = self._sanitize_tool_arguments(tool_call, tool)
        if isinstance(sanitized_args, str):
            # Foutmelding terug naar LLM
            return sanitized_args
        tool_call = ToolCall(
            name=tool_call.name,
            arguments=sanitized_args,
            id=tool_call.id,
        )

        # Zet actieve agent context op tools die dit nodig hebben
        if hasattr(tool, "active_agent_profile"):
            tool.active_agent_profile = agent_profile

        # Permission check
        from cortexbot.models.types import PermissionRequest
        perm = PermissionRequest(
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
            required_level=tool.required_permission,
            risk_level=risk.level,
        )
        if not check_permission(perm, agent=agent_profile):
            return f"Onvoldoende permissies voor {tool_call.name}"

        try:
            result = await tool.execute(**tool_call.arguments)
            # Redact secrets uit output
            result = redact_text(result)

            # Log in audit
            await self._db.insert("audit_log", {
                "event_type": "tool_execution",
                "task_id": task.id,
                "details": str({
                    "tool": tool_call.name,
                    "risk": risk.level.value,
                }),
            })

            return result
        except Exception as e:
            logger.error("Tool execution fout: {} - {}", tool_call.name, e)
            await self._error_capture.capture(
                "tools", e, task.id, {"tool": tool_call.name}
            )
            return f"Error bij uitvoering van {tool_call.name}: {e}"

    @staticmethod
    def _sanitize_tool_arguments(tool_call: ToolCall, tool: Tool | None = None) -> dict[str, Any] | str:
        """Valideer en corrigeer tool argument types.

        Gebruikt het tool schema om te bepalen of dict/list argumenten
        legitiem zijn. Als geen schema beschikbaar is, worden dict/list
        argumenten geblokkeerd (veilige fallback).

        Retourneert de (gecorrigeerde) arguments dict, of een foutmelding-string
        als de arguments onherstelbaar fout zijn.
        """
        args = dict(tool_call.arguments)

        # Bouw een set van parameternamen die complex types toestaan
        complex_allowed: set[str] = set()
        if tool is not None:
            try:
                schema = tool.parameters_schema()
                props = schema.get("properties", {})
                for param_name, param_schema in props.items():
                    param_type = param_schema.get("type", "")
                    if param_type in ("array", "object"):
                        complex_allowed.add(param_name)
            except Exception:
                pass  # Geen schema beschikbaar, behoud strikt gedrag

        for key, value in args.items():
            if isinstance(value, (dict, list)) and key not in complex_allowed:
                return (
                    f"Error: argument '{key}' voor {tool_call.name} moet een string zijn, "
                    f"maar is een {type(value).__name__}. "
                    "Stuur broncode als platte tekst-string, niet als JSON-structuur."
                )
        return args

    def _create_spawn_tools(self, agent_profile: AgentProfile) -> dict[str, Tool]:
        """Maak spawn tools aan met een factory die SubCortex instanties maakt."""
        from cortexbot.brain.subcortex import SubCortex
        from cortexbot.tools.spawn import SpawnAgent, SpawnAgents

        # Verzamel alle beschikbare tools als dict voor SubCortex
        all_tools = {tool.name: tool for tool in self._tools.list_tools()}

        # Bouw skills summary voor sub-agents
        skills_summary: str | None = None
        if self._skill_registry:
            skills = self._skill_registry.list_skills()
            if skills:
                skills_summary = ", ".join(
                    f"{s.trigger.command or s.id} ({s.name})" for s in skills
                )

        def subcortex_factory() -> SubCortex:
            return SubCortex(
                llm=self._llm,
                tools=all_tools,
                amygdala=self._amygdala,
                parent_budget=self._router.budget,
                model=self._settings.model_light,
                depth=0,
                skills_summary=skills_summary,
            )

        tools: dict[str, Tool] = {}
        spawn_agent = SpawnAgent(subcortex_factory)
        tools[spawn_agent.name] = spawn_agent

        # spawn_agents alleen als meerdere agents mogen
        if len(agent_profile.can_spawn_agents) > 1 or "parallel" in agent_profile.can_spawn_agents:
            spawn_agents = SpawnAgents(subcortex_factory)
            tools[spawn_agents.name] = spawn_agents

        return tools

    async def _save_cycle(self, result: CycleResult, task: Task) -> None:
        """Sla een cycle result op in de database."""
        await self._db.insert("cycles", {
            "id": result.task_id,
            "task_description": task.description[:500],
            "strategy": result.strategy,
            "tier": result.tier,
            "risk_level": result.risk_level,
            "tokens_used": result.tokens_used,
            "iterations": result.iterations,
            "success": 1 if result.success else 0,
            "duration_ms": result.duration_ms,
        })

    _BUDGET_COMMANDS: dict[str, str] = {
        "1": "stop", "stop": "stop",
        "2": "eenmalig", "eenmalig": "eenmalig",
        "3": "verhogen", "verhogen": "verhogen", "verhoog": "verhogen",
        "4": "uitzetten", "uitzetten": "uitzetten", "uit": "uitzetten",
    }

    async def _handle_budget_response(
        self,
        session_id: str,
        user_input: str,
        message: InboundMessage,
        on_token: Callable[[str], None] | None,
    ) -> CycleResult | None:
        """Verwerk een budget recovery antwoord. Geeft None als dit geen budget-antwoord is."""
        pending = self._pending_budget.get(session_id)
        if not pending:
            return None

        choice = self._BUDGET_COMMANDS.get(user_input.strip().lower())
        if not choice:
            # Niet herkend als budget commando -- verwijder pending en verwerk als normale taak
            del self._pending_budget[session_id]
            return None

        # Verwijder pending state
        original_task = pending["task"]
        original_profile = pending["agent_profile"]
        del self._pending_budget[session_id]

        budget = self._router.budget

        if choice == "stop":
            return CycleResult(
                task_id=original_task.id,
                success=False,
                response="Begrepen, ik doe niets. Budget blijft ongewijzigd.",
            )

        if choice == "eenmalig":
            if budget.daily_cost_limit > 0:
                self._router.grant_daily_cost(0.50)
                self._debug("Router", f"Eenmalig +$0.50, nieuw limiet: ${budget.daily_cost_limit:.2f}")
            else:
                self._router.grant_daily_tokens(500_000)
                self._debug("Router", f"Eenmalig +500k tokens, nieuw limiet: {budget.daily_limit:,}")
            # Herverwerk de originele taak
            return await self.process_task(
                original_task,
                on_token=on_token,
                agent_profile=original_profile,
                session_id=session_id,
            )

        if choice == "verhogen":
            if budget.daily_cost_limit > 0:
                new_cost_limit = budget.daily_cost_limit * 2
                self._router.set_daily_cost_limit(new_cost_limit)
                self._update_env_budget_usd(new_cost_limit)
                self._debug("Router", f"Cost budget permanent verdubbeld naar ${new_cost_limit:.2f}")
            else:
                new_limit = budget.daily_limit * 2
                self._router.set_daily_limit(new_limit)
                self._update_env_budget(new_limit)
                self._debug("Router", f"Token budget permanent verdubbeld naar {new_limit:,}")
            # Herverwerk de originele taak
            return await self.process_task(
                original_task,
                on_token=on_token,
                agent_profile=original_profile,
                session_id=session_id,
            )

        if choice == "uitzetten":
            self._router.suspend_task_budget()
            self._debug("Router", "Budget uitgeschakeld voor deze taak")
            # Herverwerk de originele taak
            return await self.process_task(
                original_task,
                on_token=on_token,
                agent_profile=original_profile,
                session_id=session_id,
            )

        return None

    @staticmethod
    def _update_env_budget(new_limit: int) -> None:
        """Update CORTEX_DAILY_TOKEN_BUDGET in .env bestand."""
        env_path = Path(".env")
        if not env_path.exists():
            return
        lines = env_path.read_text().splitlines()
        updated = False
        for i, line in enumerate(lines):
            if line.startswith("CORTEX_DAILY_TOKEN_BUDGET="):
                lines[i] = f"CORTEX_DAILY_TOKEN_BUDGET={new_limit}"
                updated = True
                break
        if not updated:
            lines.append(f"CORTEX_DAILY_TOKEN_BUDGET={new_limit}")
        env_path.write_text("\n".join(lines) + "\n")
        logger.info("CORTEX_DAILY_TOKEN_BUDGET bijgewerkt naar {} in .env", new_limit)

    @staticmethod
    def _update_env_budget_usd(new_limit: float) -> None:
        """Update CORTEX_DAILY_BUDGET_USD in .env bestand."""
        env_path = Path(".env")
        if not env_path.exists():
            return
        lines = env_path.read_text().splitlines()
        updated = False
        for i, line in enumerate(lines):
            if line.startswith("CORTEX_DAILY_BUDGET_USD="):
                lines[i] = f"CORTEX_DAILY_BUDGET_USD={new_limit}"
                updated = True
                break
        if not updated:
            lines.append(f"CORTEX_DAILY_BUDGET_USD={new_limit}")
        env_path.write_text("\n".join(lines) + "\n")
        logger.info("CORTEX_DAILY_BUDGET_USD bijgewerkt naar {} in .env", new_limit)

    async def handle_message(self, message: InboundMessage) -> None:
        """Verwerk een inbound message en publiceer het resultaat."""
        # Log context voor serve mode
        ctx = message.task.context
        if ctx.get("discord_username"):
            self._debug(
                "Cortex",
                f"Bericht van {ctx['discord_display_name']} ({ctx['discord_username']}) "
                f"via {ctx['discord_channel']}: {message.task.description[:80]}",
            )

        # Resolve sessie -- altijd via SessionManager voor persistente sessies
        session_id = await self._session_manager.get_or_create(
            source=message.source or "unknown",
            reply_to=message.reply_to,
            user_id=message.session_id,  # Discord: user ID, CLI: cli-user
        )

        # Update restart_server tool met actieve sessie info
        restart_tool = self._tools.get("restart_server")
        if restart_tool:
            restart_tool.active_session_id = session_id
            restart_tool.active_source = message.source or ""

        # Update manage_session tool met actieve sessie
        session_tool = self._tools.get("manage_session")
        if session_tool:
            session_tool.active_session_id = session_id

        # Update ask_user tool met actieve source context
        ask_user_tool = self._tools.get("ask_user")
        if ask_user_tool:
            ask_user_tool.active_source = message.source or ""
            ask_user_tool.active_reply_to = message.reply_to

        # Update send_message tool met actieve source context
        send_msg_tool = self._tools.get("send_message")
        if send_msg_tool:
            send_msg_tool.active_source = message.source or ""
            send_msg_tool.active_reply_to = message.reply_to

        # Check of dit een reply is op een ask_user vraag
        if message.correlation_id and self._bus.has_reply_waiter(message.correlation_id):
            self._bus.resolve_reply(message.correlation_id, message.task.description)
            return  # Geen verdere verwerking nodig

        # Token streaming alleen voor CLI sources
        on_token = self.on_token if message.source in ("cli", "") else None

        # Budget recovery: check of dit een antwoord is op budget-opties
        budget_result = await self._handle_budget_response(
            session_id, message.task.description, message, on_token
        )
        if budget_result is not None:
            result = budget_result
        else:
            result = await self.process_task(
                message.task,
                on_token=on_token,
                agent_profile=message.agent_profile,
                session_id=session_id,
            )

        # Redact outbound (review feedback: outbound filter)
        safe_response = redact_text(result.response)

        # PRE_RESPONSE hook
        if self._hook_registry:
            from cortexbot.brain.hooks import HookPoint
            hr = await self._hook_registry.emit(
                HookPoint.PRE_RESPONSE, content=safe_response, data=safe_response, source=message.source,
            )
            if hr.modified:
                safe_response = hr.data

        # Log outbound voor serve mode
        if message.source and message.source != "cli":
            preview = safe_response[:150].replace("\n", " ")
            self._debug("Cortex", f"Antwoord -> {message.source}: {preview}")

        await self._bus.publish_outbound(OutboundMessage(
            content=safe_response,
            task_id=result.task_id,
            source=message.source,
            reply_to=message.reply_to,
            correlation_id=message.correlation_id,
            success=result.success,
            metadata={
                "strategy": result.strategy,
                "tier": result.tier,
                "tokens": result.tokens_used,
                "iterations": result.iterations,
                "duration_ms": result.duration_ms,
            },
        ))
