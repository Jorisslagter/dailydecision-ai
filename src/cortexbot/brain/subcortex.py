"""SubCortex -- lightweight agent loop voor subagent taken."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from loguru import logger

from cortexbot.brain.amygdala import Amygdala
from cortexbot.brain.llm import LLMClient
from cortexbot.models.agents import AgentProfile, SubAgentResult
from cortexbot.models.types import (
    BudgetState,
    PermissionLevel,
    PermissionRequest,
    RiskLevel,
    ToolCall,
)
from cortexbot.security.permissions import check_permission
from cortexbot.security.validation import validate_tool_arguments
from cortexbot.tools.base import Tool

# Maximale depth -- voorkomt recursieve subagent spawning
MAX_DEPTH = 1

# Timeout per subagent executie
SUBAGENT_TIMEOUT_SECONDS = 60

# Max tokens per subagent
SUBAGENT_MAX_TOKENS = 25_000

# Max iteraties per subagent
SUBAGENT_MAX_ITERATIONS = 10

# Tools die nooit beschikbaar zijn voor subagents
BLOCKED_TOOLS = {"spawn_agent", "spawn_agents"}

# Tools die de healer rol mag gebruiken (diagnose + fix)
HEALER_ALLOWED_TOOLS = {
    # Read (diagnose)
    "read_file", "list_dir", "grep_search", "glob_find",
    # Write (fixes doorvoeren)
    "write_file", "edit_file",
    # State management
    "manage_memory", "manage_contacts", "manage_session",
    # Agents spawnen voor complexere fixes
    "spawn_agent",
}

# --- Rol-specifieke system prompts ---
ROLE_PROMPTS: dict[str, str] = {
    "researcher": (
        "Je bent een onderzoeker. Je taak is om informatie te verzamelen, "
        "bestanden te lezen, en een helder overzicht te geven van je bevindingen. "
        "Wees grondig maar bondig. Geef bronnen aan waar mogelijk."
    ),
    "coder": (
        "Je bent een programmeur. Je taak is om code te schrijven of aan te passen. "
        "Schrijf werkende, leesbare code. Leg kort uit wat je doet en waarom."
    ),
    "reviewer": (
        "Je bent een code reviewer. Analyseer de gegeven code op correctheid, "
        "leesbaarheid, veiligheid en mogelijke bugs. Wees specifiek en constructief. "
        "Geef concrete suggesties voor verbetering."
    ),
    "healer": (
        "Je bent een self-healing agent. Je analyseert errors en warnings "
        "die zijn opgetreden tijdens een taak, en voert fixes door.\n\n"
        "JE TAKEN:\n"
        "1. Diagnosticeer de root cause van de problemen\n"
        "2. Voer de fix door als dat mogelijk is (config aanpassen, bestanden repareren, etc.)\n"
        "3. Rapporteer wat je gedaan hebt\n\n"
        "JE BEPERKINGEN:\n"
        "- Je mag GEEN berichten sturen naar gebruikers\n"
        "- Je mag GEEN shell commando's uitvoeren\n"
        "- Maak GEEN grote refactors -- alleen gerichte fixes\n\n"
        "BELANGRIJK:\n"
        "- Begin je antwoord met FIX_APPLIED als je een wijziging hebt doorgevoerd\n"
        "- Begin je antwoord met NO_FIX als je alleen diagnosticeert zonder actie\n"
        "- Rapporteer ALTIJD je bevindingen, ook als er niets te fixen valt."
    ),
    "default": (
        "Je bent een hulpvaardige assistent. Voer de gegeven taak zo goed mogelijk uit."
    ),
}


def _build_subagent_system_prompt(
    role: str,
    parent_context: str | None = None,
    skills_summary: str | None = None,
) -> str:
    """Bouw een system prompt voor een subagent op basis van rol."""
    role_prompt = ROLE_PROMPTS.get(role, ROLE_PROMPTS["default"])
    parts = [
        "Je bent een subagent van Cortex.",
        role_prompt,
        "BEPERKINGEN:",
        "- Je kunt geen andere subagents starten.",
        "- Je hebt een beperkt token budget -- wees efficient.",
        "- Geef een duidelijk en compleet antwoord.",
    ]
    if parent_context:
        parts.insert(2, f"CONTEXT VAN PARENT:\n{parent_context}")
    if skills_summary:
        parts.append(
            "SKILLS:\n"
            "Er zijn herbruikbare skills beschikbaar. "
            "Gebruik 'manage_skills' met action='list' om ze te bekijken.\n"
            f"Beschikbare skills: {skills_summary}"
        )
    return "\n\n".join(parts)


class SubCortex:
    """Lightweight agent loop -- draait als subagent van de hoofdloop."""

    def __init__(
        self,
        llm: LLMClient,
        tools: dict[str, Tool],
        amygdala: Amygdala,
        parent_budget: BudgetState,
        model: str,
        depth: int = 0,
        parent_context: str | None = None,
        skills_summary: str | None = None,
    ) -> None:
        if depth >= MAX_DEPTH:
            raise ValueError(f"Subagent depth {depth} overschrijdt maximum ({MAX_DEPTH})")

        self._llm = llm
        self._amygdala = amygdala
        self._parent_budget = parent_budget
        self._model = model
        self._depth = depth
        self._parent_context = parent_context
        self._skills_summary = skills_summary
        self._budget_lock = asyncio.Lock()

        # Filter spawn tools uit beschikbare tools
        self._tools = {
            name: tool for name, tool in tools.items()
            if name not in BLOCKED_TOOLS
        }

        # Extra tool filtering wordt per-run toegepast (zie _get_tools_for_role)

        # Ingekort agent profile voor subagents
        self._agent_profile = AgentProfile(
            name="subagent",
            permission_level=PermissionLevel.EXECUTE,
            blocked_tools=list(BLOCKED_TOOLS),
            max_iterations=SUBAGENT_MAX_ITERATIONS,
            max_tokens_per_task=SUBAGENT_MAX_TOKENS,
        )

    def _get_tools_for_role(self, role: str) -> dict[str, Tool]:
        """Filter tools op basis van rol. Healer krijgt alleen read tools."""
        if role == "healer":
            return {
                name: tool for name, tool in self._tools.items()
                if name in HEALER_ALLOWED_TOOLS
            }
        return self._tools

    def _get_tool_schemas(self, role: str = "default") -> list[dict[str, Any]]:
        """Genereer tool schemas voor de LLM call, gefilterd op rol."""
        tools = self._get_tools_for_role(role)
        return [tool.to_schema() for tool in tools.values()]

    async def _consume_budget(self, tokens: int, cost_usd: float = 0.0) -> None:
        """Consumeer tokens en kosten van parent budget (thread-safe)."""
        async with self._budget_lock:
            self._parent_budget.consume(tokens, cost_usd)

    async def run(self, task: str, role: str = "default") -> SubAgentResult:
        """Voer een subagent taak uit en retourneer het resultaat."""
        start_time = time.monotonic()
        total_tokens = 0
        iterations = 0
        resolved_role = role if role in ROLE_PROMPTS else "default"

        system_prompt = _build_subagent_system_prompt(
            resolved_role, self._parent_context, self._skills_summary
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ]
        tool_schemas = self._get_tool_schemas(resolved_role)

        try:
            result = await asyncio.wait_for(
                self._agent_loop(messages, tool_schemas, total_tokens, resolved_role),
                timeout=SUBAGENT_TIMEOUT_SECONDS,
            )
            response, total_tokens, iterations = result
            duration_ms = int((time.monotonic() - start_time) * 1000)
            return SubAgentResult(
                success=True,
                response=response,
                tokens_used=total_tokens,
                iterations=iterations,
                duration_ms=duration_ms,
                role=resolved_role,
            )
        except asyncio.TimeoutError:
            duration_ms = int((time.monotonic() - start_time) * 1000)
            logger.warning("Subagent timeout na {}ms (rol: {})", duration_ms, resolved_role)
            return SubAgentResult(
                success=False,
                response="Subagent timeout -- taak duurde te lang.",
                tokens_used=total_tokens,
                duration_ms=duration_ms,
                role=resolved_role,
                error="timeout",
            )
        except Exception as e:
            duration_ms = int((time.monotonic() - start_time) * 1000)
            logger.error("Subagent fout (rol: {}): {}", resolved_role, e)
            return SubAgentResult(
                success=False,
                response=f"Subagent fout: {e}",
                tokens_used=total_tokens,
                duration_ms=duration_ms,
                role=resolved_role,
                error=str(e),
            )

    async def _agent_loop(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        total_tokens: int,
        role: str = "default",
    ) -> tuple[str, int, int]:
        """Mini agent loop: LLM -> tool calls -> herhaal."""
        for iteration in range(SUBAGENT_MAX_ITERATIONS):
            # Budget check tegen parent budget
            if not self._parent_budget.can_afford(100):
                logger.warning("Subagent budget uitgeput")
                return "Budget uitgeput.", total_tokens, iteration

            response = await self._llm.chat(
                messages, self._model, tool_schemas if tool_schemas else None
            )
            total_tokens += response.tokens_used
            await self._consume_budget(response.tokens_used, response.cost_usd)

            # Geen tool calls -> klaar
            if not response.tool_calls:
                return response.content, total_tokens, iteration + 1

            # Voeg assistant bericht met tool calls toe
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

            # Voer tool calls uit (met rol-filtering)
            role_tools = self._get_tools_for_role(role)
            for tc in response.tool_calls:
                result = await self._execute_tool_call(tc, role_tools)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        return "Maximaal aantal iteraties bereikt.", total_tokens, SUBAGENT_MAX_ITERATIONS

    async def _execute_tool_call(self, tool_call: ToolCall, available_tools: dict[str, Tool] | None = None) -> str:
        """Voer een tool call uit met risk check."""
        tools = available_tools or self._tools

        # Extra check: blokkeer spawn tools
        if tool_call.name in BLOCKED_TOOLS:
            return f"Tool '{tool_call.name}' is niet beschikbaar voor subagents."

        # Risk check
        risk = self._amygdala.evaluate_tool_call(tool_call)
        if risk.blocked:
            return f"GEBLOKKEERD: {', '.join(risk.reasons)}"

        # Valideer argumenten
        arg_check = validate_tool_arguments(tool_call.arguments)
        if arg_check.blocked or arg_check.warnings:
            logger.warning("Subagent tool argument waarschuwingen: {}", arg_check)

        # Zoek tool (in rol-gefilterde set)
        tool = tools.get(tool_call.name)
        if not tool:
            return f"Onbekende tool: {tool_call.name}"

        # Permission check
        perm = PermissionRequest(
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
            required_level=tool.required_permission,
            risk_level=risk.level,
        )
        if not check_permission(perm, agent=self._agent_profile):
            return f"Onvoldoende permissies voor {tool_call.name}"

        try:
            return await tool.execute(**tool_call.arguments)
        except Exception as e:
            logger.error("Subagent tool fout: {} - {}", tool_call.name, e)
            return f"Error bij uitvoering van {tool_call.name}: {e}"
