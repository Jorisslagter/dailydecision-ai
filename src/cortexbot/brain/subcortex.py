"""SubCortex -- lightweight agent loop voor subagent taken."""

from __future__ import annotations

import asyncio
import json
import re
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

# Tools die nooit beschikbaar zijn voor subagents
BLOCKED_TOOLS = {"spawn_agent", "spawn_agents"}

# Shell metacharacters die command chaining / injection mogelijk maken
_SHELL_META_PATTERN = re.compile(r"[;&|`$(){}]|&&|\|\|")

# --- Per-rol configuratie (timeout, tokens, iteraties, command restricties) ---
ROLE_CONFIG: dict[str, dict[str, Any]] = {
    "developer": {
        "timeout": 120,
        "max_tokens": 50_000,
        "max_iterations": 15,
        "max_cost": 2.00,
        "allowed_commands": [
            r"^pytest\b",
            r"^python -m pytest\b",
            r"^ruff\b",
            r"^uv\b",
        ],
    },
    "engineer": {
        "timeout": 300,
        "max_tokens": 150_000,
        "max_iterations": 30,
        "max_cost": 5.00,
        "blocked_commands": [
            r"\brm\s+-rf\b",
            r"\bsudo\b",
            r"\bsu\s",
            r"\bkill\s+-9\b",
            r"\bdd\s+if=",
            r"\bmkfs\b",
            r"\bchmod\b",
            r"\bchown\b",
            r"\bcurl\b.*\|\s*(?:bash|sh)\b",
        ],
    },
    "researcher": {"timeout": 45, "max_tokens": 15_000, "max_iterations": 5, "max_cost": 0.10},
    "healer": {"timeout": 300, "max_tokens": 1_000_000, "max_iterations": 10, "max_cost": 10.00},
    "default": {"timeout": 60, "max_tokens": 25_000, "max_iterations": 10, "max_cost": 0.25},
}

# Tools die de researcher rol mag gebruiken (alleen lezen)
RESEARCHER_ALLOWED_TOOLS = {
    "read_file", "list_dir", "grep_search", "glob_find",
}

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

# Tools die de developer rol mag gebruiken
DEVELOPER_ALLOWED_TOOLS = {
    # Read (diagnose)
    "read_file", "list_dir", "grep_search", "glob_find",
    # Write (code schrijven)
    "write_file", "edit_file",
    # Skills CRUD
    "manage_skills",
    # Tests draaien
    "shell_exec",
    # Inzichten opslaan
    "manage_memory",
}

# Engineer: alle tools behalve spawn en server management
ENGINEER_BLOCKED_TOOLS = {"spawn_agent", "spawn_agents", "manage_agents"}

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
    "developer": (
        "Je bent een developer agent die CortexBot zelf verbetert. "
        "Je analyseert ontbrekende features, skills of capabilities en bouwt ze.\n\n"
        "JE WERKWIJZE (TDD):\n"
        "1. Analyseer het probleem: wat ontbreekt en waarom?\n"
        "2. Lees relevante bestaande code om patronen en conventies te begrijpen\n"
        "3. Schrijf eerst een test die de gewenste functionaliteit beschrijft\n"
        "4. Implementeer de feature/skill/fix\n"
        "5. Draai de test om te verifiëren (shell_exec met 'pytest')\n"
        "6. Rapporteer wat je gebouwd hebt\n\n"
        "JE BEPERKINGEN:\n"
        "- Je mag GEEN berichten sturen naar gebruikers\n"
        "- Je mag GEEN andere subagents starten\n"
        "- Maak GEEN grote refactors -- alleen gerichte toevoegingen\n"
        "- Skills: gebruik manage_skills voor YAML skill CRUD\n"
        "- Code: gebruik write_file/edit_file voor broncode in src/cortexbot/\n\n"
        "CONVENTIES:\n"
        "- Skills staan in data/skills/ als YAML (id, name, trigger, prompt_template)\n"
        "- Tools erven van Tool (tools/base.py): execute() + parameters_schema()\n"
        "- Tests staan in tests/ en draaien met pytest\n"
        "- Async/await voor alle I/O\n\n"
        "BELANGRIJK:\n"
        "- Begin je antwoord met FEATURE_BUILT als je iets hebt toegevoegd\n"
        "- Begin je antwoord met NO_BUILD als je alleen hebt geanalyseerd zonder actie\n"
        "- Rapporteer ALTIJD wat je hebt gedaan en welke bestanden zijn gewijzigd."
    ),
    "engineer": (
        "Je bent een engineer agent met uitgebreide rechten voor self-improvement. "
        "Je bouwt features, tools, skills en fixes voor CortexBot.\n\n"
        "WERKWIJZE:\n"
        "1. Analyseer wat nodig is\n"
        "2. Lees bestaande code en patronen\n"
        "3. Implementeer de oplossing\n"
        "4. Test met pytest of ruff waar relevant\n"
        "5. Rapporteer wat je hebt gebouwd\n\n"
        "CONVENTIES:\n"
        "- Skills: YAML in data/skills/ (manage_skills tool)\n"
        "- Tools: erf van Tool (tools/base.py), registreer in _setup_core()\n"
        "- Tests: tests/ met pytest-asyncio\n"
        "- Async/await voor alle I/O\n\n"
        "RAPPORTAGE:\n"
        "- Begin met FEATURE_BUILT of NO_BUILD\n"
        "- Lijst alle gewijzigde bestanden"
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

        # Tool filtering en config worden per-run toegepast (zie _get_tools_for_role, _get_role_config)

        # Default agent profile; run() past config aan per rol
        default_cfg = ROLE_CONFIG["default"]
        self._agent_profile = AgentProfile(
            name="subagent",
            permission_level=PermissionLevel.EXECUTE,
            blocked_tools=list(BLOCKED_TOOLS),
            max_iterations=default_cfg["max_iterations"],
            max_tokens_per_task=default_cfg["max_tokens"],
        )

    def _get_tools_for_role(self, role: str) -> dict[str, Tool]:
        """Filter tools op basis van rol."""
        if role == "engineer":
            # Engineer: alles behalve expliciet geblokkeerde tools
            return {
                name: tool for name, tool in self._tools.items()
                if name not in ENGINEER_BLOCKED_TOOLS
            }

        allowed: set[str] | None = None
        if role == "researcher":
            allowed = RESEARCHER_ALLOWED_TOOLS
        elif role == "healer":
            allowed = HEALER_ALLOWED_TOOLS
        elif role == "developer":
            allowed = DEVELOPER_ALLOWED_TOOLS
        if allowed is not None:
            return {
                name: tool for name, tool in self._tools.items()
                if name in allowed
            }
        return self._tools

    @staticmethod
    def _get_role_config(role: str) -> dict[str, Any]:
        """Haal per-rol configuratie op (timeout, max_tokens, max_iterations)."""
        return ROLE_CONFIG.get(role, ROLE_CONFIG["default"])

    @staticmethod
    def _check_shell_command(command: str, role: str) -> str | None:
        """Check of een shell commando is toegestaan voor deze rol.

        Ondersteunt twee modi:
        - allowed_commands (whitelist): alleen gespecificeerde patronen toegestaan
        - blocked_commands (blacklist): alles toegestaan behalve gespecificeerde patronen

        Returns None als OK, of een foutmelding als geblokkeerd.
        """
        config = ROLE_CONFIG.get(role, ROLE_CONFIG["default"])
        allowed_patterns: list[str] | None = config.get("allowed_commands")
        blocked_patterns: list[str] | None = config.get("blocked_commands")

        if allowed_patterns is None and blocked_patterns is None:
            return None  # Geen restricties voor deze rol

        command = command.strip()

        # Blokkeer shell metacharacters die command chaining mogelijk maken
        if _SHELL_META_PATTERN.search(command):
            logger.warning(
                "Shell metacharacters gedetecteerd in commando van rol '{}': {}",
                role, command,
            )
            return "Commando bevat niet-toegestane shell operators."

        # Blacklist modus: blokkeer specifieke patronen
        if blocked_patterns is not None:
            for pattern in blocked_patterns:
                if re.search(pattern, command):
                    logger.warning(
                        "Geblokkeerd commando patroon '{}' voor rol '{}': {}",
                        pattern, role, command,
                    )
                    return f"Commando niet toegestaan voor rol '{role}'."
            return None

        # Whitelist modus: alleen toegestane patronen
        for pattern in allowed_patterns:  # type: ignore[union-attr]
            if re.match(pattern, command):
                return None

        logger.info("Commando geblokkeerd voor rol '{}': {}", role, command)
        return f"Commando niet toegestaan voor rol '{role}'."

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
        config = self._get_role_config(resolved_role)

        # Pas agent profile aan voor deze rol
        blocked = list(ENGINEER_BLOCKED_TOOLS) if resolved_role == "engineer" else list(BLOCKED_TOOLS)
        self._agent_profile = AgentProfile(
            name=f"subagent-{resolved_role}",
            permission_level=PermissionLevel.EXECUTE,
            blocked_tools=blocked,
            max_iterations=config["max_iterations"],
            max_tokens_per_task=config["max_tokens"],
        )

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
                self._agent_loop(
                    messages, tool_schemas, total_tokens, resolved_role,
                    max_iterations=config["max_iterations"],
                ),
                timeout=config["timeout"],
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
        max_iterations: int = 10,
    ) -> tuple[str, int, int]:
        """Mini agent loop: LLM -> tool calls -> herhaal."""
        total_cost = 0.0
        max_cost = ROLE_CONFIG.get(role, ROLE_CONFIG["default"]).get("max_cost", 0.25)

        for iteration in range(max_iterations):
            # Budget check: parent budget EN per-agent token limiet
            if not self._parent_budget.can_afford(100):
                logger.warning("Subagent budget uitgeput")
                return "Budget uitgeput.", total_tokens, iteration
            if total_tokens >= self._agent_profile.max_tokens_per_task:
                logger.info(
                    "Subagent token limiet bereikt ({}/{})",
                    total_tokens, self._agent_profile.max_tokens_per_task,
                )
                return "Token limiet bereikt -- geef je bevindingen.", total_tokens, iteration

            # Cost limiet per rol (Fix 6)
            if max_cost > 0 and total_cost >= max_cost:
                logger.info("Subagent cost limiet bereikt: ${:.2f}/${:.2f}", total_cost, max_cost)
                return f"Cost limiet bereikt (${total_cost:.2f}) -- geef je bevindingen.", total_tokens, iteration

            response = await self._llm.chat(
                messages, self._model, tool_schemas if tool_schemas else None
            )
            total_tokens += response.tokens_used
            total_cost += response.cost_usd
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
                result = await self._execute_tool_call(tc, role_tools, role=role)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        return "Maximaal aantal iteraties bereikt.", total_tokens, max_iterations

    async def _execute_tool_call(
        self,
        tool_call: ToolCall,
        available_tools: dict[str, Tool] | None = None,
        role: str = "default",
    ) -> str:
        """Voer een tool call uit met risk check en command filtering."""
        tools = available_tools or self._tools

        # Shell command filtering per rol
        if tool_call.name == "shell_exec" and "command" in tool_call.arguments:
            block_reason = self._check_shell_command(
                tool_call.arguments["command"], role
            )
            if block_reason:
                return block_reason

        # Extra check: blokkeer spawn tools
        if tool_call.name in BLOCKED_TOOLS:
            return f"Tool '{tool_call.name}' is niet beschikbaar voor subagents."

        # Risk check
        risk = self._amygdala.evaluate_tool_call(tool_call)
        if risk.blocked:
            return f"GEBLOKKEERD: {', '.join(risk.reasons)}"

        # Valideer argumenten
        arg_check = validate_tool_arguments(tool_call.arguments, tool_name=tool_call.name)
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
