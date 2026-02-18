"""Spawn tools -- start subagents vanuit de agent loop."""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from loguru import logger

from cortexbot.brain.subcortex import ROLE_CONFIG, SubCortex
from cortexbot.models.agents import SubAgentResult
from cortexbot.models.types import PermissionLevel
from cortexbot.security.validation import sanitize_input
from cortexbot.tools.base import Tool

# Toegestane rollen
VALID_ROLES = {"researcher", "coder", "reviewer", "developer", "engineer", "default"}

# Max parallelle subagents
MAX_PARALLEL_AGENTS = 3

# Max task lengte
MAX_TASK_LENGTH = 2000


def _validate_task(task: str) -> str:
    """Valideer en sanitize een taak string."""
    task = sanitize_input(task)
    if not task:
        raise ValueError("Taak mag niet leeg zijn")
    if len(task) > MAX_TASK_LENGTH:
        task = task[:MAX_TASK_LENGTH]
    return task


def _validate_role(role: str) -> str:
    """Valideer een rol string."""
    role = role.strip().lower()
    if role not in VALID_ROLES:
        logger.warning("Onbekende rol '{}', fallback naar 'default'", role)
        return "default"
    return role


def _format_result(result: SubAgentResult) -> str:
    """Formatteer een subagent resultaat voor de parent loop."""
    prefix = f"[SubAgent resultaat (rol: {result.role}, {result.tokens_used} tokens)]"
    if result.success:
        return f"{prefix}\n{result.response}"
    else:
        return f"{prefix}\nFAILED: {result.response}"


class SpawnAgent(Tool):
    """Start een subagent voor een specifieke deeltaak."""

    name = "spawn_agent"
    is_interactive = True
    description = (
        "Start een subagent die een specifieke deeltaak uitvoert. "
        "Gebruik dit voor taken die je kunt delegeren: onderzoek, code schrijven, "
        "of code reviewen. Het resultaat komt terug als tekst."
    )
    required_permission = PermissionLevel.EXECUTE

    def __init__(self, subcortex_factory: Callable[[], SubCortex]) -> None:
        self._factory = subcortex_factory

    async def execute(self, task: str = "", role: str = "default", **kwargs: Any) -> str:
        try:
            task = _validate_task(task)
        except ValueError as e:
            return f"Error: {e}"
        role = _validate_role(role)

        logger.info("Spawning subagent (rol: {}, taak: {})", role, task[:60])
        subcortex = self._factory()
        result = await subcortex.run(task, role=role)
        logger.info(
            "Subagent klaar (rol: {}, success: {}, tokens: {})",
            role, result.success, result.tokens_used,
        )
        return _format_result(result)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": (
                        "De taak die de subagent moet uitvoeren. "
                        "Wees specifiek en geef alle benodigde context mee."
                    ),
                },
                "role": {
                    "type": "string",
                    "enum": sorted(VALID_ROLES),
                    "description": (
                        "De rol van de subagent. Kies 'researcher' voor onderzoek, "
                        "'coder' voor code schrijven, 'reviewer' voor code review, "
                        "'developer' voor het bouwen van ontbrekende features/skills, "
                        "of 'default' voor algemene taken."
                    ),
                },
            },
            "required": ["task"],
        }


class SpawnAgents(Tool):
    """Start meerdere subagents parallel."""

    name = "spawn_agents"
    is_interactive = True
    description = (
        "Start meerdere subagents tegelijk die parallel werken. "
        "Gebruik dit als je meerdere onafhankelijke deeltaken hebt. "
        f"Maximaal {MAX_PARALLEL_AGENTS} agents tegelijk."
    )
    required_permission = PermissionLevel.EXECUTE

    def __init__(self, subcortex_factory: Callable[[], SubCortex]) -> None:
        self._factory = subcortex_factory

    async def execute(self, agents: list[dict[str, str]] | None = None, **kwargs: Any) -> str:
        if not agents:
            return "Error: 'agents' parameter is vereist (lijst van {task, role} objecten)"

        if len(agents) > MAX_PARALLEL_AGENTS:
            return f"Error: maximaal {MAX_PARALLEL_AGENTS} parallelle subagents toegestaan"

        # Valideer alle agents
        validated: list[tuple[str, str]] = []
        for i, agent in enumerate(agents):
            if not isinstance(agent, dict) or "task" not in agent:
                return f"Error: agent #{i + 1} mist verplicht 'task' veld"
            try:
                task = _validate_task(agent["task"])
            except ValueError as e:
                return f"Error: agent #{i + 1}: {e}"
            role = _validate_role(agent.get("role", "default"))
            validated.append((task, role))

        logger.info("Spawning {} parallelle subagents", len(validated))

        # Start alle subagents parallel
        async def run_one(task: str, role: str) -> SubAgentResult:
            subcortex = self._factory()
            return await subcortex.run(task, role=role)

        tasks = [run_one(task, role) for task, role in validated]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Formatteer resultaten
        output_parts: list[str] = []
        for i, (result, (task, role)) in enumerate(zip(results, validated), 1):
            if isinstance(result, Exception):
                output_parts.append(
                    f"--- Agent #{i} (rol: {role}) ---\n"
                    f"FAILED: {type(result).__name__}: {result}"
                )
                logger.error("Subagent #{} gefaald: {}", i, result)
            else:
                output_parts.append(
                    f"--- Agent #{i} (rol: {role}, {result.tokens_used} tokens) ---\n"
                    f"{'OK' if result.success else 'FAILED'}: {result.response}"
                )

        return "\n\n".join(output_parts)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "agents": {
                    "type": "array",
                    "description": (
                        "Lijst van subagent taken. Elk object heeft een 'task' (verplicht) "
                        "en optioneel een 'role' (researcher/coder/reviewer/developer/default)."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "task": {
                                "type": "string",
                                "description": "De taak voor deze subagent.",
                            },
                            "role": {
                                "type": "string",
                                "enum": sorted(VALID_ROLES),
                                "description": "De rol van deze subagent.",
                            },
                        },
                        "required": ["task"],
                    },
                    "maxItems": MAX_PARALLEL_AGENTS,
                },
            },
            "required": ["agents"],
        }
