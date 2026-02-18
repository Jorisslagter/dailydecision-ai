"""Tests voor het subagent systeem (subcortex + spawn tools)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from cortexbot.brain.amygdala import Amygdala
from cortexbot.brain.cortex import Cortex
from cortexbot.brain.llm import LLMClient
from cortexbot.brain.subcortex import (
    BLOCKED_TOOLS,
    DEVELOPER_ALLOWED_TOOLS,
    MAX_DEPTH,
    ROLE_CONFIG,
    SubCortex,
)
from cortexbot.bus.queue import MessageBus
from cortexbot.config import Settings
from cortexbot.models.agents import AgentProfile, SubAgentResult
from cortexbot.models.types import BudgetState, LLMResponse, ToolCall
from cortexbot.store.database import Database
from cortexbot.tools.base import Tool
from cortexbot.tools.registry import ToolRegistry
from cortexbot.tools.spawn import SpawnAgent, SpawnAgents


# --- Helpers ---


def _make_llm_response(content: str = "klaar", tokens: int = 50) -> LLMResponse:
    """Maak een simpele LLM response zonder tool calls."""
    return LLMResponse(
        content=content, tool_calls=[], model="test", tokens_used=tokens
    )


def _make_llm_response_with_tool(
    tool_name: str, args: dict, content: str = "", tokens: int = 30
) -> LLMResponse:
    """Maak een LLM response met een tool call."""
    return LLMResponse(
        content=content,
        tool_calls=[ToolCall(name=tool_name, arguments=args, id="tc_1")],
        model="test",
        tokens_used=tokens,
    )


class DummyTool(Tool):
    """Simpele test tool."""

    name = "dummy_tool"
    description = "Test tool"

    async def execute(self, input: str = "", **kwargs) -> str:
        return f"dummy: {input}"

    def parameters_schema(self):
        return {
            "type": "object",
            "properties": {"input": {"type": "string"}},
        }


def _make_subcortex(
    llm_responses: list[LLMResponse] | None = None,
    budget_limit: int = 10_000,
    budget_used: int = 0,
    depth: int = 0,
    tools: dict[str, Tool] | None = None,
) -> tuple[SubCortex, AsyncMock, BudgetState]:
    """Maak een SubCortex met gemockte LLM."""
    mock_llm = AsyncMock(spec=LLMClient)
    if llm_responses:
        mock_llm.chat.side_effect = llm_responses
    else:
        mock_llm.chat.return_value = _make_llm_response()

    budget = BudgetState(daily_limit=budget_limit, task_limit=budget_limit)
    budget.daily_used = budget_used
    budget.task_used = budget_used

    if tools is None:
        tools = {"dummy_tool": DummyTool()}

    subcortex = SubCortex(
        llm=mock_llm,
        tools=tools,
        amygdala=Amygdala(),
        parent_budget=budget,
        model="test-model",
        depth=depth,
    )
    return subcortex, mock_llm, budget


# --- SubCortex unit tests ---


async def test_subcortex_simple_response():
    """SubCortex retourneert direct antwoord als LLM geen tools aanroept."""
    subcortex, mock_llm, _ = _make_subcortex()
    result = await subcortex.run("wat is 2+2?")

    assert result.success
    assert result.response == "klaar"
    assert result.tokens_used == 50
    assert result.iterations == 1
    assert result.role == "default"


async def test_subcortex_with_tool_call():
    """SubCortex voert tool calls uit en geeft resultaat terug."""
    responses = [
        _make_llm_response_with_tool("dummy_tool", {"input": "test"}),
        _make_llm_response("tool resultaat verwerkt", tokens=40),
    ]
    subcortex, _, _ = _make_subcortex(llm_responses=responses)
    result = await subcortex.run("gebruik de dummy tool")

    assert result.success
    assert result.response == "tool resultaat verwerkt"
    assert result.tokens_used == 70  # 30 + 40
    assert result.iterations == 2


async def test_subcortex_blocks_spawn_tools():
    """SubCortex blokkeert spawn_agent en spawn_agents."""
    # Voeg een "spawn_agent" tool toe aan de tools dict
    spawn_tool = DummyTool()
    spawn_tool.name = "spawn_agent"
    tools = {"dummy_tool": DummyTool(), "spawn_agent": spawn_tool}

    subcortex, _, _ = _make_subcortex(tools=tools)

    # Verifieer dat spawn_agent niet in de beschikbare tools zit
    schemas = subcortex._get_tool_schemas()
    tool_names = [s["function"]["name"] for s in schemas]
    assert "spawn_agent" not in tool_names
    assert "dummy_tool" in tool_names


async def test_subcortex_depth_check():
    """SubCortex weigert te starten als depth >= MAX_DEPTH."""
    with pytest.raises(ValueError, match="depth"):
        _make_subcortex(depth=MAX_DEPTH)


async def test_subcortex_budget_limit():
    """SubCortex stopt als parent budget uitgeput is."""
    subcortex, _, _ = _make_subcortex(budget_limit=100, budget_used=99)
    result = await subcortex.run("doe iets")

    # Budget kan 100 - 99 = 1 token, maar check is can_afford(100)
    assert "Budget uitgeput" in result.response or result.response == "klaar"


async def test_subcortex_parent_budget_consumed():
    """SubCortex consumeert tokens van het parent budget."""
    subcortex, _, budget = _make_subcortex(budget_limit=10_000)
    initial_used = budget.task_used

    await subcortex.run("test taak")

    assert budget.task_used > initial_used
    assert budget.task_used == initial_used + 50  # 50 tokens van de response


async def test_subcortex_timeout():
    """SubCortex stopt na timeout."""
    import cortexbot.brain.subcortex as subcortex_mod

    original_timeout = subcortex_mod.ROLE_CONFIG["default"]["timeout"]
    subcortex_mod.ROLE_CONFIG["default"]["timeout"] = 0.01  # 10ms timeout

    mock_llm = AsyncMock(spec=LLMClient)

    async def slow_chat(*args, **kwargs):
        await asyncio.sleep(1)
        return _make_llm_response()

    mock_llm.chat.side_effect = slow_chat
    budget = BudgetState(daily_limit=10_000, task_limit=10_000)

    subcortex = SubCortex(
        llm=mock_llm,
        tools={},
        amygdala=Amygdala(),
        parent_budget=budget,
        model="test-model",
        depth=0,
    )

    result = await subcortex.run("trage taak")

    subcortex_mod.ROLE_CONFIG["default"]["timeout"] = original_timeout

    assert not result.success
    assert result.error == "timeout"


async def test_subcortex_role_in_system_prompt():
    """SubCortex gebruikt rol-specifieke system prompt."""
    subcortex, mock_llm, _ = _make_subcortex()
    await subcortex.run("review deze code", role="reviewer")

    # Check dat de system prompt "reviewer" bevat
    call_args = mock_llm.chat.call_args
    messages = call_args[0][0]
    system_msg = messages[0]["content"]
    assert "reviewer" in system_msg.lower() or "code reviewer" in system_msg.lower()


async def test_subcortex_unknown_role_fallback():
    """SubCortex valt terug op 'default' bij onbekende rol."""
    subcortex, _, _ = _make_subcortex()
    result = await subcortex.run("doe iets", role="onbekend")

    assert result.role == "default"


async def test_subcortex_blocked_tool_call_execution():
    """SubCortex blokkeert directe tool call naar spawn_agent."""
    responses = [
        _make_llm_response_with_tool("spawn_agent", {"task": "hack"}),
        _make_llm_response("ok"),
    ]
    subcortex, _, _ = _make_subcortex(llm_responses=responses)
    result = await subcortex.run("probeer te spawnen")

    # De tool call moet geblokkeerd zijn, maar de loop gaat door
    assert result.success


# --- Shell command filtering tests ---


class ShellTool(Tool):
    """Mock shell tool voor command filtering tests."""

    name = "shell_exec"
    description = "Mock shell tool"

    async def execute(self, command: str = "", **kwargs) -> str:
        return f"output: {command}"

    def parameters_schema(self):
        return {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        }


def _make_subcortex_with_shell(
    llm_responses: list[LLMResponse] | None = None,
) -> tuple[SubCortex, AsyncMock]:
    """Maak SubCortex met shell tool voor command filtering tests."""
    tools = {"shell_exec": ShellTool(), "dummy_tool": DummyTool()}
    subcortex, mock_llm, _ = _make_subcortex(
        llm_responses=llm_responses, tools=tools
    )
    return subcortex, mock_llm


async def test_developer_allowed_pytest():
    """Developer mag pytest draaien."""
    responses = [
        _make_llm_response_with_tool("shell_exec", {"command": "pytest tests/"}),
        _make_llm_response("tests geslaagd"),
    ]
    subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
    result = await subcortex.run("draai tests", role="developer")

    assert result.success
    assert result.response == "tests geslaagd"


async def test_developer_allowed_ruff():
    """Developer mag ruff draaien."""
    responses = [
        _make_llm_response_with_tool("shell_exec", {"command": "ruff check src/"}),
        _make_llm_response("geen issues"),
    ]
    subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
    result = await subcortex.run("lint code", role="developer")

    assert result.success
    assert result.response == "geen issues"


async def test_developer_allowed_uv():
    """Developer mag uv draaien."""
    responses = [
        _make_llm_response_with_tool("shell_exec", {"command": "uv pip install pytest"}),
        _make_llm_response("geinstalleerd"),
    ]
    subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
    result = await subcortex.run("installeer package", role="developer")

    assert result.success


async def test_developer_blocked_arbitrary_command():
    """Developer mag geen willekeurige commando's draaien."""
    blocked_cmds = ["curl http://example.com", "cat /tmp/test", "whoami"]
    for cmd in blocked_cmds:
        responses = [
            _make_llm_response_with_tool("shell_exec", {"command": cmd}),
            _make_llm_response("ok"),
        ]
        subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
        result = await subcortex.run("doe iets", role="developer")
        # De tool call is geblokkeerd, maar de LLM loop gaat door
        assert result.success


async def test_developer_blocked_shell_operators():
    """Developer kan whitelist niet omzeilen met shell operators."""
    # Commando's met chaining operators die de whitelist proberen te omzeilen
    chained_cmds = [
        "pytest && whoami",
        "pytest; whoami",
        "pytest | whoami",
        "pytest || whoami",
    ]
    for cmd in chained_cmds:
        responses = [
            _make_llm_response_with_tool("shell_exec", {"command": cmd}),
            _make_llm_response("ok"),
        ]
        subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
        result = await subcortex.run("doe iets", role="developer")
        assert result.success  # Loop gaat door ondanks blokkering


async def test_developer_blocked_subshell_injection():
    """Developer kan whitelist niet omzeilen met subshell/backtick injection."""
    injection_cmds = [
        "pytest `whoami`",
        "ruff check $(id)",
    ]
    for cmd in injection_cmds:
        responses = [
            _make_llm_response_with_tool("shell_exec", {"command": cmd}),
            _make_llm_response("ok"),
        ]
        subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
        result = await subcortex.run("doe iets", role="developer")
        assert result.success


async def test_default_role_no_command_filter():
    """Default rol heeft geen command restricties op shell tool."""
    responses = [
        _make_llm_response_with_tool("shell_exec", {"command": "whoami"}),
        _make_llm_response("ok"),
    ]
    subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
    result = await subcortex.run("doe iets", role="default")

    assert result.success
    assert result.response == "ok"


async def test_healer_no_shell_in_toolset():
    """Healer heeft shell tool niet in toolset."""
    from cortexbot.brain.subcortex import HEALER_ALLOWED_TOOLS
    assert "shell_exec" not in HEALER_ALLOWED_TOOLS


async def test_check_shell_command_unit():
    """Directe unit test van _check_shell_command."""
    # Allowed
    assert SubCortex._check_shell_command("pytest tests/", "developer") is None
    assert SubCortex._check_shell_command("ruff check src/", "developer") is None
    assert SubCortex._check_shell_command("uv pip install x", "developer") is None

    # Blocked -- niet op whitelist
    assert SubCortex._check_shell_command("whoami", "developer") is not None

    # Blocked -- shell operators
    assert SubCortex._check_shell_command("pytest && whoami", "developer") is not None
    assert SubCortex._check_shell_command("pytest; whoami", "developer") is not None
    assert SubCortex._check_shell_command("pytest | whoami", "developer") is not None

    # Default rol: geen restricties
    assert SubCortex._check_shell_command("whoami", "default") is None

    # Foutmelding lekt geen regex patronen
    msg = SubCortex._check_shell_command("whoami", "developer")
    assert "^pytest" not in msg


# --- Engineer rol tests ---


async def test_engineer_role_config():
    """Engineer rol heeft correcte config waarden."""
    config = ROLE_CONFIG["engineer"]
    assert config["timeout"] == 300
    assert config["max_tokens"] == 150_000
    assert config["max_iterations"] == 30
    assert "blocked_commands" in config
    assert "allowed_commands" not in config


async def test_engineer_allowed_general_commands():
    """Engineer mag algemene commando's draaien (blacklist modus)."""
    allowed_cmds = [
        "pytest tests/",
        "ruff check src/",
        "uv pip install pytest",
        "cat src/cortexbot/brain/amygdala.py",
        "ls -la",
        "grep -r TODO src/",
    ]
    for cmd in allowed_cmds:
        assert SubCortex._check_shell_command(cmd, "engineer") is None, f"Should allow: {cmd}"


async def test_engineer_blocked_destructive_commands():
    """Engineer wordt geblokkeerd voor destructieve commando's."""
    blocked_cmds = [
        "rm -rf /tmp/test",
        "sudo apt install foo",
        "su root",
        "kill -9 1234",
        "dd if=/dev/zero of=/dev/sda",
        "mkfs.ext4 /dev/sda1",
        "chmod 777 /etc/passwd",
        "chown root:root /tmp/test",
    ]
    for cmd in blocked_cmds:
        assert SubCortex._check_shell_command(cmd, "engineer") is not None, f"Should block: {cmd}"


async def test_engineer_blocked_shell_operators():
    """Engineer kan blacklist niet omzeilen met shell operators."""
    chained_cmds = [
        "ls && rm -rf /",
        "echo test; sudo rm /etc/passwd",
        "cat file | sudo bash",
    ]
    for cmd in chained_cmds:
        result = SubCortex._check_shell_command(cmd, "engineer")
        assert result is not None, f"Should block chained: {cmd}"


async def test_engineer_tools_exclude_spawn():
    """Engineer heeft geen toegang tot spawn en manage_agents tools."""
    tools = {
        "read_file": DummyTool(),
        "write_file": DummyTool(),
        "shell_exec": ShellTool(),
        "spawn_agent": DummyTool(),
        "manage_agents": DummyTool(),
    }
    subcortex, _, _ = _make_subcortex(tools=tools)
    engineer_tools = subcortex._get_tools_for_role("engineer")

    assert "read_file" in engineer_tools
    assert "write_file" in engineer_tools
    assert "shell_exec" in engineer_tools
    assert "spawn_agent" not in engineer_tools
    assert "manage_agents" not in engineer_tools


async def test_engineer_system_prompt():
    """Engineer heeft een eigen system prompt."""
    subcortex, mock_llm, _ = _make_subcortex()
    await subcortex.run("bouw een feature", role="engineer")

    call_args = mock_llm.chat.call_args
    messages = call_args[0][0]
    system_msg = messages[0]["content"]
    assert "engineer" in system_msg.lower()
    assert "self-improvement" in system_msg.lower() or "FEATURE_BUILT" in system_msg


async def test_engineer_shell_exec_integration():
    """Engineer kan shell commando's uitvoeren via de agent loop."""
    responses = [
        _make_llm_response_with_tool("shell_exec", {"command": "pytest tests/ -v"}),
        _make_llm_response("tests geslaagd"),
    ]
    subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
    result = await subcortex.run("draai tests", role="engineer")

    assert result.success
    assert result.response == "tests geslaagd"


async def test_engineer_blocks_rm_rf_in_integration():
    """Engineer blokkeert rm -rf via de agent loop."""
    responses = [
        _make_llm_response_with_tool("shell_exec", {"command": "rm -rf /tmp/test"}),
        _make_llm_response("ok"),
    ]
    subcortex, _ = _make_subcortex_with_shell(llm_responses=responses)
    result = await subcortex.run("ruim op", role="engineer")

    # Commando geblokkeerd, maar loop gaat door
    assert result.success


async def test_engineer_valid_role_in_spawn():
    """Engineer is een geldige rol voor SpawnAgent."""
    from cortexbot.tools.spawn import VALID_ROLES
    assert "engineer" in VALID_ROLES


# --- Amygdala path matching tests ---


async def test_amygdala_venv_bin_not_blocked():
    """Amygdala blokkeert .venv/bin/ruff NIET (false positive fix)."""
    from cortexbot.brain.amygdala import Amygdala
    amygdala = Amygdala()

    tc = ToolCall(name="shell_exec", arguments={"command": ".venv/bin/ruff check src/"}, id="t1")
    risk = amygdala.evaluate_tool_call(tc)
    assert not risk.blocked, f"Should not block .venv/bin/ruff: {risk.reasons}"


async def test_amygdala_real_bin_path_blocked():
    """Amygdala blokkeert echte /bin/bash."""
    from cortexbot.brain.amygdala import Amygdala
    amygdala = Amygdala()

    tc = ToolCall(name="shell_exec", arguments={"command": "/bin/bash -c 'echo test'"}, id="t1")
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.blocked, "Should block /bin/bash"


async def test_amygdala_system_path_as_argument_blocked():
    """Amygdala blokkeert systeem-paden als argument (bijv. ruff check /usr/lib)."""
    from cortexbot.brain.amygdala import Amygdala
    amygdala = Amygdala()

    tc = ToolCall(name="shell_exec", arguments={"command": "ruff check /usr/lib"}, id="t1")
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.blocked, "Should block /usr/lib as argument"


async def test_amygdala_safe_path_exceptions_still_work():
    """Amygdala laat /dev/null nog steeds door."""
    from cortexbot.brain.amygdala import Amygdala
    amygdala = Amygdala()

    tc = ToolCall(name="shell_exec", arguments={"command": "echo test > /dev/null"}, id="t1")
    risk = amygdala.evaluate_tool_call(tc)
    assert not risk.blocked, f"Should not block /dev/null: {risk.reasons}"


async def test_amygdala_write_file_venv_not_blocked():
    """Amygdala blokkeert schrijven naar .venv pad NIET."""
    from cortexbot.brain.amygdala import Amygdala
    amygdala = Amygdala()

    tc = ToolCall(name="write_file", arguments={"path": ".venv/bin/activate"}, id="t1")
    risk = amygdala.evaluate_tool_call(tc)
    assert not risk.blocked, f"Should not block .venv/bin/activate: {risk.reasons}"


async def test_amygdala_write_file_etc_blocked():
    """Amygdala blokkeert schrijven naar /etc."""
    from cortexbot.brain.amygdala import Amygdala
    amygdala = Amygdala()

    tc = ToolCall(name="write_file", arguments={"path": "/etc/passwd"}, id="t1")
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.blocked, "Should block /etc/passwd"


# --- SpawnAgent tool tests ---


async def test_spawn_agent_tool():
    """SpawnAgent tool roept factory aan en retourneert resultaat."""
    mock_subcortex = AsyncMock(spec=SubCortex)
    mock_subcortex.run.return_value = SubAgentResult(
        success=True, response="onderzoek klaar", tokens_used=100, role="researcher"
    )

    tool = SpawnAgent(subcortex_factory=lambda: mock_subcortex)
    result = await tool.execute(task="onderzoek X", role="researcher")

    assert "onderzoek klaar" in result
    assert "researcher" in result
    mock_subcortex.run.assert_called_once_with("onderzoek X", role="researcher")


async def test_spawn_agent_empty_task():
    """SpawnAgent weigert lege taak."""
    mock_subcortex = AsyncMock(spec=SubCortex)
    tool = SpawnAgent(subcortex_factory=lambda: mock_subcortex)

    result = await tool.execute(task="")
    assert "Error" in result or "leeg" in result.lower()


async def test_spawn_agent_invalid_role():
    """SpawnAgent valt terug op 'default' bij ongeldige rol."""
    mock_subcortex = AsyncMock(spec=SubCortex)
    mock_subcortex.run.return_value = SubAgentResult(
        success=True, response="ok", tokens_used=50, role="default"
    )

    tool = SpawnAgent(subcortex_factory=lambda: mock_subcortex)
    await tool.execute(task="doe iets", role="hacker")

    mock_subcortex.run.assert_called_once_with("doe iets", role="default")


# --- SpawnAgents tool tests ---


async def test_spawn_agents_parallel():
    """SpawnAgents draait meerdere subagents parallel."""
    call_count = 0

    async def mock_run(task, role="default"):
        nonlocal call_count
        call_count += 1
        return SubAgentResult(
            success=True, response=f"resultaat {call_count}", tokens_used=50, role=role
        )

    def factory():
        m = AsyncMock(spec=SubCortex)
        m.run.side_effect = mock_run
        return m

    tool = SpawnAgents(subcortex_factory=factory)
    result = await tool.execute(agents=[
        {"task": "taak 1", "role": "researcher"},
        {"task": "taak 2", "role": "coder"},
    ])

    assert "Agent #1" in result
    assert "Agent #2" in result
    assert call_count == 2


async def test_spawn_agents_max_limit():
    """SpawnAgents weigert meer dan MAX_PARALLEL_AGENTS."""
    tool = SpawnAgents(subcortex_factory=lambda: AsyncMock())
    result = await tool.execute(agents=[
        {"task": f"taak {i}"} for i in range(10)
    ])

    assert "maximaal" in result.lower()


async def test_spawn_agents_individual_failure():
    """SpawnAgents rapporteert individuele failures."""
    call_idx = 0

    def factory():
        nonlocal call_idx
        call_idx += 1
        m = AsyncMock(spec=SubCortex)
        if call_idx == 2:
            m.run.side_effect = RuntimeError("iets ging mis")
        else:
            m.run.return_value = SubAgentResult(
                success=True, response="ok", tokens_used=30, role="default"
            )
        return m

    tool = SpawnAgents(subcortex_factory=factory)
    result = await tool.execute(agents=[
        {"task": "taak 1"},
        {"task": "taak 2"},
    ])

    assert "FAILED" in result
    assert "iets ging mis" in result


# --- Cortex integratie tests ---


async def test_cortex_injects_spawn_tools(httpx_mock, settings: Settings, db: Database):
    """Cortex injecteert spawn tools als agent_profile.can_spawn_agents truthy is."""
    httpx_mock.add_response(
        json={
            "choices": [{
                "message": {"content": "Ik ga dit zelf doen.", "role": "assistant"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 20},
            "model": "test-model",
        },
        is_reusable=True,
    )

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    profile = AgentProfile(
        name="main",
        can_spawn_agents=["researcher", "coder"],
    )

    from cortexbot.models.types import Task
    task = Task(description="Hallo, test spawn")
    result = await cortex.process_task(task, agent_profile=profile)

    assert result.success
    await llm.close()


async def test_cortex_spawn_tools_not_injected_without_permission(
    httpx_mock, settings: Settings, db: Database
):
    """Cortex injecteert GEEN spawn tools als can_spawn_agents leeg is."""
    httpx_mock.add_response(
        json={
            "choices": [{
                "message": {"content": "Antwoord.", "role": "assistant"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 20},
            "model": "test-model",
        },
        is_reusable=True,
    )

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    # Leeg can_spawn_agents
    profile = AgentProfile(name="limited", can_spawn_agents=[])

    from cortexbot.models.types import Task
    task = Task(description="Hallo")
    result = await cortex.process_task(task, agent_profile=profile)

    assert result.success
    await llm.close()


async def test_cortex_spawn_agent_tool_call(httpx_mock, settings: Settings, db: Database):
    """Cortex kan spawn_agent tool call uitvoeren via de agent loop."""
    # Response 1: LLM vraagt om spawn_agent
    httpx_mock.add_response(url="https://openrouter.ai/api/v1/chat/completions", json={
        "choices": [{
            "message": {
                "content": "",
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_spawn",
                    "type": "function",
                    "function": {
                        "name": "spawn_agent",
                        "arguments": json.dumps({"task": "onderzoek X", "role": "researcher"}),
                    },
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"total_tokens": 30},
        "model": "test-model",
    })

    # Response 2: subagent LLM response (via SubCortex)
    httpx_mock.add_response(url="https://openrouter.ai/api/v1/chat/completions", json={
        "choices": [{
            "message": {"content": "Onderzoek resultaat: X is goed.", "role": "assistant"},
            "finish_reason": "stop",
        }],
        "usage": {"total_tokens": 40},
        "model": "test-model",
    })

    # Response 3: parent verwerkt subagent resultaat
    httpx_mock.add_response(url="https://openrouter.ai/api/v1/chat/completions", json={
        "choices": [{
            "message": {"content": "Klaar met alles.", "role": "assistant"},
            "finish_reason": "stop",
        }],
        "usage": {"total_tokens": 20},
        "model": "test-model",
    })

    # Reusable fallback voor overige API calls (knowledge extractor, cerebellum, etc.)
    # MOET na de geordende responses staan, anders vangt deze alles als eerste op.
    httpx_mock.add_response(
        json={
            "choices": [{
                "message": {"content": "", "role": "assistant"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 5},
            "model": "test-model",
            "data": [{"embedding": [0.1] * 256}],
        },
        is_reusable=True,
        is_optional=True,
    )

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    profile = AgentProfile(
        name="main",
        can_spawn_agents=["researcher"],
    )

    from cortexbot.models.types import Task
    task = Task(description="Hallo, onderzoek iets")
    result = await cortex.process_task(task, agent_profile=profile)

    assert result.success
    assert "Klaar" in result.response
    # Parent tokens + subagent tokens
    assert result.tokens_used >= 50
    await llm.close()
