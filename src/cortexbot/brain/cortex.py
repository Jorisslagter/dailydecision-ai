"""Cortex -- hoofdloop en orchestratie van alle brain modules."""

from __future__ import annotations

import time
from typing import Any

from loguru import logger

from cortexbot.brain.amygdala import Amygdala
from cortexbot.brain.hippocampus import Hippocampus
from cortexbot.brain.llm import LLMClient
from cortexbot.brain.router import Router
from cortexbot.brain.strategies import StrategySelector
from cortexbot.bus.events import InboundMessage, OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.config import Settings
from cortexbot.models.types import CycleResult, RiskLevel, Task, ToolCall
from cortexbot.security.permissions import check_permission
from cortexbot.security.secrets import redact_text
from cortexbot.security.validation import validate_tool_arguments
from cortexbot.store.database import Database
from cortexbot.tools.registry import ToolRegistry

SYSTEM_PROMPT_BASE = """Je bent CortexBot, een intelligente AI-assistent met toegang tot tools.
Je kunt bestanden lezen, schrijven en shell commando's uitvoeren.
Denk stap voor stap na voordat je actie onderneemt.
Wees voorzichtig met destructieve operaties.
Antwoord in het Nederlands tenzij anders gevraagd."""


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

    @property
    def hippocampus(self) -> Hippocampus:
        return self._hippocampus

    @property
    def router(self) -> Router:
        return self._router

    async def initialize(self) -> None:
        """Initialiseer alle subsystemen."""
        await self._router.load_daily_usage()
        await self._strategies.load_scores()
        logger.info("Cortex geinitialiseerd")

    async def process_task(self, task: Task) -> CycleResult:
        """Verwerk een taak door de volledige pipeline."""
        start_time = time.monotonic()
        self._router.reset_task_budget()

        # 1. Risk assessment
        risk = self._amygdala.evaluate_task(task)
        await self._amygdala.log_assessment(self._db, task.id, risk)

        if risk.blocked:
            logger.warning("Taak geblokkeerd door amygdala: {}", risk.reasons)
            return CycleResult(
                task_id=task.id,
                success=False,
                response=f"Taak geweigerd vanwege veiligheidsrisico: {', '.join(risk.reasons)}",
                risk_level=risk.level.value,
            )

        # 2. Memory recall
        memories = await self._hippocampus.recall(task.description, limit=5)
        memory_context = ""
        if memories:
            memory_lines = [f"- {m.content}" for m in memories]
            memory_context = "\nRelevante herinneringen:\n" + "\n".join(memory_lines)

        # 3. Strategy selectie
        strategy = await self._strategies.select(task)

        # 4. Bouw system prompt
        system_prompt = strategy.build_system_prompt(SYSTEM_PROMPT_BASE)
        if memory_context:
            system_prompt += "\n" + memory_context

        # 5. Route naar model
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task.description},
        ]
        tool_schemas = self._tools.get_schemas()
        routed = self._router.route(task, messages, tool_schemas)

        # 6. Agent loop
        total_tokens = 0
        iterations = 0
        final_response = ""

        try:
            final_response, total_tokens, iterations = await self._run_agent_loop(
                messages=routed.messages,
                model=routed.model,
                tools=tool_schemas,
                task=task,
            )
            success = True
        except Exception as e:
            logger.error("Agent loop fout: {}", e)
            final_response = f"Er is een fout opgetreden: {e}"
            success = False

        duration_ms = int((time.monotonic() - start_time) * 1000)

        # 7. Opslaan
        result = CycleResult(
            task_id=task.id,
            success=success,
            response=final_response,
            strategy=strategy.name.value,
            tier=routed.tier.value,
            risk_level=risk.level.value,
            tokens_used=total_tokens,
            iterations=iterations,
            duration_ms=duration_ms,
        )

        await self._save_cycle(result, task)
        await self._strategies.update_score(strategy.name.value, success)

        # Short-term memory opslaan
        if success and final_response:
            summary = f"Taak: {task.description[:100]} | Antwoord: {final_response[:200]}"
            await self._hippocampus.store_short_term(summary, importance=0.6)

        # Promotie regels draaien
        await self._hippocampus.run_promotion_rules()

        return result

    async def _run_agent_loop(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]],
        task: Task,
    ) -> tuple[str, int, int]:
        """Draai de agent loop: LLM call -> tool calls -> herhaal."""
        total_tokens = 0
        max_iter = self._settings.max_iterations

        for iteration in range(max_iter):
            # Budget check
            if not self._router.budget.can_afford(100):
                logger.warning("Token budget uitgeput, stop agent loop")
                return "Token budget uitgeput voor deze taak.", total_tokens, iteration

            # LLM call
            response = await self._llm.chat(messages, model, tools)
            total_tokens += response.tokens_used
            await self._router.record_usage(
                self._router.classify_tier(task), response.tokens_used
            )

            # Geen tool calls -> klaar
            if not response.tool_calls:
                return response.content, total_tokens, iteration + 1

            # Voeg assistant message toe met tool calls
            messages.append({
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": str(tc.arguments),
                        },
                    }
                    for tc in response.tool_calls
                ],
            })

            # Voer tool calls uit
            for tc in response.tool_calls:
                result = await self._execute_tool_call(tc, task)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        return "Maximaal aantal iteraties bereikt.", total_tokens, max_iter

    async def _execute_tool_call(self, tool_call: ToolCall, task: Task) -> str:
        """Voer een tool call uit met risk check en permission validatie."""
        # Risk check op tool call
        risk = self._amygdala.evaluate_tool_call(tool_call)
        if risk.blocked:
            logger.warning("Tool call geblokkeerd: {} - {}", tool_call.name, risk.reasons)
            return f"GEBLOKKEERD: {', '.join(risk.reasons)}"

        if risk.level == RiskLevel.HIGH:
            logger.warning("Hoog risico tool call: {} - {}", tool_call.name, risk.reasons)

        # Valideer argumenten
        warnings = validate_tool_arguments(tool_call.arguments)
        if warnings:
            logger.warning("Tool argument waarschuwingen: {}", warnings)

        # Zoek en voer tool uit
        tool = self._tools.get(tool_call.name)
        if not tool:
            return f"Onbekende tool: {tool_call.name}"

        # Permission check
        from cortexbot.models.types import PermissionRequest
        perm = PermissionRequest(
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
            required_level=tool.required_permission,
            risk_level=risk.level,
        )
        if not check_permission(perm):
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
            return f"Error bij uitvoering van {tool_call.name}: {e}"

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

    async def handle_message(self, message: InboundMessage) -> None:
        """Verwerk een inbound message en publiceer het resultaat."""
        result = await self.process_task(message.task)

        # Redact outbound (review feedback: outbound filter)
        safe_response = redact_text(result.response)

        await self._bus.publish_outbound(OutboundMessage(
            content=safe_response,
            task_id=result.task_id,
            success=result.success,
            metadata={
                "strategy": result.strategy,
                "tier": result.tier,
                "tokens": result.tokens_used,
                "iterations": result.iterations,
                "duration_ms": result.duration_ms,
            },
        ))
