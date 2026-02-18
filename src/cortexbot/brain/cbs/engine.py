"""FlowEngine -- beheer actieve CBS flows, evalueer transitions, prompt injection."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.brain.cbs.actions import ActionExecutor
from cortexbot.brain.cbs.conditions import ConditionEvaluator, parse_extract_prompts
from cortexbot.brain.cbs.registry import FlowRegistry
from cortexbot.brain.cbs.state import FlowInstance

if TYPE_CHECKING:
    from cortexbot.brain.hormonal import HormonalSystem
    from cortexbot.brain.llm import LLMClient
    from cortexbot.models.types import Task
    from cortexbot.store.database import Database

# Tools met side effects die in dry-run mode gesimuleerd worden.
# Read-only tools (search, list, get, read) draaien gewoon door.
SIDE_EFFECT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"send_message"),
    re.compile(r"respond_to_user"),
    re.compile(r"ask_user"),
    re.compile(r"ext_.*_(send|create|update|delete|modify|archive|move)"),
    re.compile(r"ext_moneybird_moneybird$"),  # moneybird tool (action param bepaalt side effect)
    re.compile(r"mcp_nestr_nestr_(create|update|delete|move)"),
    re.compile(r"manage_(memory|tasks|memos|contacts)$"),  # schrijf-acties via action param
    re.compile(r"(write_file|edit_file|shell_exec)"),
    re.compile(r"save_memo"),
]


class FlowEngine:
    """Orchestreert actieve CBS flows: triggers, transitions, prompt injection."""

    def __init__(
        self,
        registry: FlowRegistry,
        db: Database,
        hormonal: HormonalSystem | None = None,
        llm: LLMClient | None = None,
        light_model: str = "",
    ) -> None:
        self._registry = registry
        self._db = db
        self._hormonal = hormonal
        self._conditions = ConditionEvaluator(llm=llm, light_model=light_model)
        self._actions = ActionExecutor(db=db, hormonal=hormonal)
        # Flow chaining callbacks
        self._actions.on_trigger_flow = self._chain_trigger_flow
        self._actions.on_cancel_flow = self._chain_cancel_flow
        # In-memory cache van actieve instances per sessie
        self._active: dict[str, list[FlowInstance]] = {}

    async def initialize(self) -> None:
        """Laad actieve flow instances uit de database."""
        try:
            rows = await self._db.query(
                "cbs_flow_instances",
                where="status = 'active'",
            )
            for row in rows:
                instance = FlowInstance.from_db_row(row)
                # Valideer dat de flow-definitie nog bestaat
                flow = self._registry.get(instance.flow_id)
                if not flow or not flow.get_step(instance.current_step_id):
                    logger.warning(
                        "CBS flow instance {} verwijst naar onbekende flow/stap, wordt geannuleerd",
                        instance.instance_id,
                    )
                    instance.status = "cancelled"
                    await self._persist_instance(instance)
                    continue
                sid = instance.session_id
                if sid not in self._active:
                    self._active[sid] = []
                self._active[sid].append(instance)
            logger.info("{} actieve CBS flow instances geladen", sum(len(v) for v in self._active.values()))
        except Exception as e:
            # Tabel bestaat mogelijk nog niet (pre-migratie)
            logger.debug("CBS flow instances laden overgeslagen: {}", e)

    async def check_triggers(
        self,
        task: Task,
        trust_level: str,
        session_id: str,
    ) -> None:
        """Check of er flows getriggerd moeten worden voor deze task."""
        context = dict(task.context) if task.context else {}
        context["trust_level"] = trust_level
        # Verrijk context voor autonome trigger types
        if task.description and "user_message" not in context:
            context["user_message"] = task.original_description or task.description
        if task.attachments and "has_attachments" not in context:
            context["has_attachments"] = True

        matched_flows = self._registry.match_triggers(context, trust_level)

        for flow in matched_flows:
            # Singleton check: max 1 instance per sessie
            if flow.trigger.singleton:
                existing = self._get_active(session_id, flow.id)
                if existing:
                    continue

            # Max steps check
            active_count = len(self._active.get(session_id, []))
            if active_count >= 5:  # Hard limit op actieve flows per sessie
                logger.debug("CBS max actieve flows bereikt voor sessie {}", session_id)
                break

            # Start nieuwe flow
            instance = FlowInstance.create(flow, session_id)
            logger.info("CBS flow '{}' gestart voor sessie {}", flow.id, session_id)

            # Voer entry actions uit
            step = flow.get_step(instance.current_step_id)
            if step:
                for action in step.actions:
                    await self._actions.execute(action, instance)

            if session_id not in self._active:
                self._active[session_id] = []
            self._active[session_id].append(instance)
            await self._persist_instance(instance)

    def get_prompt_injection(self, session_id: str) -> str:
        """Genereer gecombineerde prompt injection voor permanent rules + actieve flows."""
        # Permanent rules: altijd actief, ongeacht sessie
        permanent_prompts: list[tuple[int, str]] = []
        for flow in self._registry.get_permanent_rules():
            if not flow.steps:
                continue
            step = flow.steps[0]
            if step.prompt_injection:
                permanent_prompts.append(
                    (flow.settings.priority, step.prompt_injection)
                )

        # Sessie-specifieke flow instances
        session_prompts: list[tuple[int, str]] = []
        instances = self._active.get(session_id, [])
        for inst in instances:
            if inst.status != "active":
                continue
            flow = self._registry.get(inst.flow_id)
            if not flow:
                continue
            step = flow.get_step(inst.current_step_id)
            if not step or not step.prompt_injection:
                continue

            # Substitueer variabelen in prompt
            prompt = step.prompt_injection
            for name, value in inst.variables.items():
                prompt = prompt.replace(f"{{{name}}}", str(value))

            # Dry-run indicator
            if inst.dry_run:
                prompt = (
                    "[DRY RUN MODUS] Dit is een simulatie. "
                    "Side-effect tools (send, create, update, delete) worden automatisch "
                    "onderschept en geven een gesimuleerd resultaat terug. "
                    "Read-only tools (search, list, get) werken normaal.\n\n"
                    + prompt
                )

            session_prompts.append((flow.settings.priority, prompt))

        all_injections = permanent_prompts + session_prompts
        if not all_injections:
            return ""

        all_injections.sort(key=lambda x: x[0], reverse=True)
        prompts = [p for _, p in all_injections]

        if len(prompts) == 1:
            return f"<cbs-flow-context>\n{prompts[0].strip()}\n</cbs-flow-context>"

        parts = []
        for i, p in enumerate(prompts, 1):
            parts.append(f"<flow-{i}>\n{p.strip()}\n</flow-{i}>")

        return "<cbs-flow-context>\n" + "\n".join(parts) + "\n</cbs-flow-context>"

    async def evaluate_transitions(
        self,
        session_id: str,
        *,
        llm_response: str = "",
        tool_calls: list[tuple[str, dict]] | None = None,
        user_message: str = "",
    ) -> None:
        """Evalueer transitions voor alle actieve flows in een sessie."""
        instances = self._active.get(session_id, [])
        if not instances:
            return

        hormonal_state = self._hormonal.get_state() if self._hormonal else None

        for instance in list(instances):
            if instance.status != "active":
                continue

            instance.record_turn()
            flow = self._registry.get(instance.flow_id)
            if not flow:
                continue

            step = flow.get_step(instance.current_step_id)
            if not step:
                continue

            # Terminal check
            if step.terminal:
                instance.status = "completed"
                logger.info("CBS flow '{}' voltooid (terminal stap '{}')", flow.id, step.id)
                await self._persist_instance(instance)
                continue

            # Max steps check
            if instance.total_turns > flow.settings.max_steps:
                instance.status = "completed"
                logger.info("CBS flow '{}' voltooid (max steps)", flow.id)
                await self._persist_instance(instance)
                continue

            # Evalueer transitions
            context = {"trust_level": "external"}  # Wordt later verrijkt
            transitioned = False

            for transition in step.transitions:
                matched = await self._conditions.evaluate(
                    transition.when,
                    instance,
                    user_message=user_message,
                    llm_response=llm_response,
                    tool_calls=tool_calls,
                    context=context,
                    hormonal_state=hormonal_state,
                )
                if not matched:
                    continue

                # Verwerk set-variabelen (inclusief {extract:...})
                if transition.set:
                    extracts = parse_extract_prompts(transition.set)
                    for var_name, value in transition.set.items():
                        if var_name in extracts:
                            # Skip extract als de variabele al een waarde heeft
                            if instance.variables.get(var_name):
                                continue
                            extracted = await self._conditions.extract_value(
                                extracts[var_name], user_message, llm_response,
                            )
                            instance.variables[var_name] = extracted
                        else:
                            instance.variables[var_name] = value

                # Voer transition actions uit
                for action in transition.actions:
                    await self._actions.execute(action, instance)

                # Ga naar volgende stap
                instance.advance_to(transition.goto)
                logger.debug(
                    "CBS flow '{}' transitie: {} -> {}", flow.id, step.id, transition.goto,
                )

                # Voer entry actions van nieuwe stap uit
                new_step = flow.get_step(transition.goto)
                if new_step:
                    for action in new_step.actions:
                        await self._actions.execute(action, instance)

                transitioned = True
                break  # Eerste matchende transitie wint

            if not transitioned:
                # Track fallback count voor deze stap
                step_id = instance.current_step_id
                instance.fallback_counts[step_id] = instance.fallback_counts.get(step_id, 0) + 1

            await self._persist_instance(instance)

        # Verwijder voltooide/geannuleerde instances uit geheugen
        self._active[session_id] = [
            i for i in instances if i.status == "active"
        ]

    async def cancel_session_flows(self, session_id: str) -> int:
        """Annuleer alle actieve flows voor een sessie."""
        instances = self._active.pop(session_id, [])
        count = 0
        for instance in instances:
            if instance.status == "active":
                instance.status = "cancelled"
                await self._persist_instance(instance)
                count += 1
        return count

    async def expire_stale(self) -> int:
        """Verwijder verlopen flows (bulk query). Aangeroepen vanuit heartbeat."""
        try:
            result = await self._db.fetch_one(
                "SELECT COUNT(*) as cnt FROM cbs_flow_instances "
                "WHERE status = 'active' "
                "AND datetime(last_active, '+' || '30' || ' minutes') < datetime('now')"
            )
            if not result or result["cnt"] == 0:
                return 0

            await self._db.execute(
                "UPDATE cbs_flow_instances SET status = 'expired' "
                "WHERE status = 'active' "
                "AND datetime(last_active, '+' || '30' || ' minutes') < datetime('now')"
            )

            # Verwijder uit in-memory cache
            expired = result["cnt"]
            for sid in list(self._active):
                self._active[sid] = [
                    i for i in self._active[sid] if i.status == "active"
                ]
                if not self._active[sid]:
                    del self._active[sid]

            if expired:
                logger.info("{} CBS flow instances verlopen", expired)
            return expired
        except Exception as e:
            logger.debug("CBS expire_stale overgeslagen: {}", e)
            return 0

    def get_active_flows(self, session_id: str) -> list[dict[str, Any]]:
        """Retourneer info over actieve flows voor een sessie."""
        instances = self._active.get(session_id, [])
        result = []
        for inst in instances:
            flow = self._registry.get(inst.flow_id)
            result.append({
                "instance_id": inst.instance_id,
                "session_id": session_id,
                "flow_id": inst.flow_id,
                "flow_name": flow.name if flow else inst.flow_id,
                "current_step": inst.current_step_id,
                "step_turns": inst.step_turns,
                "total_turns": inst.total_turns,
                "variables": dict(inst.variables),
                "started_at": inst.started_at.isoformat() if inst.started_at else None,
            })
        return result

    async def cancel_instance(self, instance_id: str) -> bool:
        """Annuleer een enkele flow instance op basis van instance_id."""
        for session_id, instances in self._active.items():
            for inst in instances:
                if inst.instance_id == instance_id and inst.status == "active":
                    inst.status = "cancelled"
                    await self._persist_instance(inst)
                    instances.remove(inst)
                    if not instances:
                        del self._active[session_id]
                    return True
        return False

    # --- Dry-run ---

    async def start_dry_run(self, flow_id: str, session_id: str) -> str:
        """Start een flow in dry-run modus. Side-effect tools worden gesimuleerd."""
        flow = self._registry.get(flow_id)
        if not flow:
            return f"Flow '{flow_id}' niet gevonden."

        instance = FlowInstance.create(flow, session_id)
        instance.dry_run = True

        if session_id not in self._active:
            self._active[session_id] = []
        self._active[session_id].append(instance)
        await self._persist_instance(instance)

        logger.info("CBS flow '{}' gestart in DRY-RUN modus voor sessie {}", flow_id, session_id)
        return (
            f"Flow '{flow.name}' gestart in dry-run modus.\n"
            f"Side-effect tools worden gesimuleerd. Read-only tools draaien normaal.\n"
            f"Stappen: {' -> '.join(s.id for s in flow.steps)}"
        )

    def is_dry_run(self, session_id: str) -> bool:
        """Check of er een dry-run flow actief is voor deze sessie."""
        for inst in self._active.get(session_id, []):
            if inst.status == "active" and inst.dry_run:
                return True
        return False

    @staticmethod
    def is_side_effect_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> bool:
        """Bepaal of een tool side effects heeft.

        Read-only tools (search, list, get, read) mogen door.
        Write tools (send, create, update, delete) worden gesimuleerd.
        """
        # Speciale behandeling voor multi-action tools
        if arguments and tool_name in ("manage_memory", "manage_tasks", "manage_memos", "manage_contacts"):
            action = arguments.get("action", "")
            # list/search/get zijn read-only
            if action in ("list", "search", "get", "recall"):
                return False
            return True

        if arguments and tool_name == "ext_moneybird_moneybird":
            action = arguments.get("action", "")
            if action in ("list_contacts", "get_invoice", "list_invoices"):
                return False
            return True

        return any(p.search(tool_name) for p in SIDE_EFFECT_PATTERNS)

    @staticmethod
    def format_dry_run_result(tool_name: str, arguments: dict[str, Any]) -> str:
        """Genereer een gesimuleerd resultaat voor een side-effect tool."""
        args_str = ", ".join(f"{k}={repr(v)[:80]}" for k, v in arguments.items())
        return (
            f"[DRY RUN] Tool '{tool_name}' zou uitgevoerd worden met: {args_str}\n"
            f"Geen wijzigingen doorgevoerd (simulatie modus)."
        )

    # --- Internals ---

    def _get_active(self, session_id: str, flow_id: str) -> FlowInstance | None:
        for inst in self._active.get(session_id, []):
            if inst.flow_id == flow_id and inst.status == "active":
                return inst
        return None

    async def _persist_instance(self, instance: FlowInstance) -> None:
        """Sla instance state op in de database."""
        try:
            await self._db.insert("cbs_flow_instances", instance.to_db_row())
        except Exception as e:
            logger.warning("CBS instance persist mislukt: {}", e)

    async def _chain_trigger_flow(self, flow_id: str, session_id: str) -> None:
        """Start een andere flow (chaining vanuit action)."""
        flow = self._registry.get(flow_id)
        if not flow:
            logger.warning("CBS chain: flow '{}' niet gevonden", flow_id)
            return

        instance = FlowInstance.create(flow, session_id)
        if session_id not in self._active:
            self._active[session_id] = []
        self._active[session_id].append(instance)
        await self._persist_instance(instance)
        logger.info("CBS flow '{}' gechain-d vanuit andere flow", flow_id)

    async def _chain_cancel_flow(self, flow_id: str, session_id: str) -> None:
        """Annuleer een specifieke flow (vanuit action)."""
        instances = self._active.get(session_id, [])
        for inst in instances:
            if inst.flow_id == flow_id and inst.status == "active":
                inst.status = "cancelled"
                await self._persist_instance(inst)
                logger.info("CBS flow '{}' geannuleerd via action", flow_id)
