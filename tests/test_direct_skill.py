"""Tests voor de skill fast-path (direct tool execution)."""

from __future__ import annotations

from pathlib import Path
import pytest

from cortexbot.brain.cortex import Cortex
from cortexbot.brain.llm import LLMClient
from cortexbot.brain.skills import SkillRegistry
from cortexbot.bus.queue import MessageBus
from cortexbot.config import Settings
from cortexbot.models.skills import Skill, SkillTrigger
from cortexbot.models.types import Task
from cortexbot.store.database import Database
from cortexbot.tools.base import Tool
from cortexbot.tools.registry import ToolRegistry


# --- Model tests ---


def test_skill_from_dict_direct_tool():
    """from_dict parsed direct_tool en direct_tool_args correct."""
    data = {
        "id": "clear",
        "name": "Clear Context",
        "trigger": {"command": "/clear"},
        "direct_tool": "manage_session",
        "direct_tool_args": {"action": "reset_context"},
        "permission": "write",
    }
    skill = Skill.from_dict(data)
    assert skill.direct_tool == "manage_session"
    assert skill.direct_tool_args == {"action": "reset_context"}


def test_skill_from_dict_without_direct_tool():
    """from_dict behoudt defaults als direct_tool ontbreekt."""
    data = {
        "id": "normal",
        "name": "Normal Skill",
        "trigger": {"command": "/test"},
        "prompt_template": "Doe iets met {user_input}",
    }
    skill = Skill.from_dict(data)
    assert skill.direct_tool == ""
    assert skill.direct_tool_args == {}


# --- SkillRegistry validatie tests ---


def test_registry_warns_unknown_direct_tool(tmp_path: Path):
    """Registry logt een warning en reset direct_tool bij onbekende tool."""
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "bad.yaml").write_text(
        "id: bad\nname: Bad\ntrigger:\n  command: /bad\ndirect_tool: nonexistent_tool\n"
    )
    registry = SkillRegistry(skills_dir, known_tool_names={"manage_session", "read_file"})
    registry.load()
    skill = registry.get("bad")
    assert skill is not None
    assert skill.direct_tool == ""  # gereset naar leeg


def test_registry_accepts_known_direct_tool(tmp_path: Path):
    """Registry behoudt direct_tool als de tool bekend is."""
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "good.yaml").write_text(
        "id: good\nname: Good\ntrigger:\n  command: /good\ndirect_tool: manage_session\n"
    )
    registry = SkillRegistry(skills_dir, known_tool_names={"manage_session"})
    registry.load()
    skill = registry.get("good")
    assert skill is not None
    assert skill.direct_tool == "manage_session"


# --- Cortex integration tests ---


class FakeSessionTool(Tool):
    """Nep manage_session tool voor tests."""
    name = "manage_session"
    description = "Test session tool"

    def __init__(self):
        self.last_call_args = None

    async def execute(self, action: str = "", session_id: str = "", **kwargs):
        self.last_call_args = {"action": action, "session_id": session_id, **kwargs}
        return f"Sessie actie '{action}' uitgevoerd."

    def parameters_schema(self):
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "session_id": {"type": "string"},
                "reason": {"type": "string"},
            },
        }


async def test_direct_skill_bypasses_llm(httpx_mock, settings: Settings, db: Database):
    """Een skill met direct_tool slaat de LLM over en roept de tool direct aan."""
    # Mock voor hippocampus initialize (embeddings)
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/embeddings",
        json={"data": [{"embedding": [0.1] * 256}]},
        is_reusable=True,
    )

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()
    session_tool = FakeSessionTool()
    tools.register(session_tool)

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    # Registreer een skill met direct_tool
    skill = Skill(
        id="clear",
        name="Clear Context",
        trigger=SkillTrigger(command="/clear"),
        direct_tool="manage_session",
        direct_tool_args={"action": "reset_context"},
        permission="write",
    )
    registry = SkillRegistry(settings.skills_dir)
    registry._skills = {"clear": skill}
    cortex._skill_registry = registry

    task = Task(description="/clear")
    result = await cortex.process_task(task, session_id="test-session")

    assert result.success
    assert result.strategy == "direct"
    assert result.tier == "none"
    assert result.iterations == 0
    assert session_tool.last_call_args is not None
    assert session_tool.last_call_args["action"] == "reset_context"
    assert session_tool.last_call_args["session_id"] == "test-session"

    await llm.close()


async def test_direct_skill_tool_failure(httpx_mock, settings: Settings, db: Database):
    """Bij een tool-exception krijgt de gebruiker een nette foutmelding."""
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/embeddings",
        json={"data": [{"embedding": [0.1] * 256}]},
        is_reusable=True,
    )

    class FailingTool(Tool):
        name = "manage_session"
        description = "Failing tool"

        async def execute(self, **kwargs):
            raise RuntimeError("Database timeout")

        def parameters_schema(self):
            return {"type": "object", "properties": {"action": {"type": "string"}}}

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()
    tools.register(FailingTool())

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    skill = Skill(
        id="clear",
        name="Clear Context",
        trigger=SkillTrigger(command="/clear"),
        direct_tool="manage_session",
        direct_tool_args={"action": "reset_context"},
    )
    registry = SkillRegistry(settings.skills_dir)
    registry._skills = {"clear": skill}
    cortex._skill_registry = registry

    task = Task(description="/clear")
    result = await cortex.process_task(task)

    assert not result.success
    assert "Database timeout" in result.response
    assert len(result.errors) == 1

    await llm.close()


@pytest.mark.httpx_mock(assert_all_responses_were_requested=False)
async def test_direct_skill_invalid_args(httpx_mock, settings: Settings, db: Database):
    """Ongeldige direct_tool_args worden gedetecteerd en geven een foutmelding."""
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/embeddings",
        json={"data": [{"embedding": [0.1] * 256}]},
        is_reusable=True,
    )
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{"message": {"content": "{}", "role": "assistant"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 10},
            "model": "test-model",
        },
        is_reusable=True,
    )

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()
    tools.register(FakeSessionTool())

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    skill = Skill(
        id="bad",
        name="Bad Skill",
        trigger=SkillTrigger(command="/bad"),
        direct_tool="manage_session",
        direct_tool_args={"action": "reset_context", "nonexistent_param": "evil"},
    )
    registry = SkillRegistry(settings.skills_dir)
    registry._skills = {"bad": skill}
    cortex._skill_registry = registry

    task = Task(description="/bad")
    result = await cortex.process_task(task)

    assert not result.success
    assert "ongeldige argumenten" in result.response.lower()

    await llm.close()


async def test_skill_without_direct_tool_goes_through_pipeline(
    httpx_mock, settings: Settings, db: Database,
):
    """Een skill zonder direct_tool gaat gewoon door de normale pipeline."""
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/embeddings",
        json={"data": [{"embedding": [0.1] * 256}]},
        is_reusable=True,
    )
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{"message": {"content": "Klaar!", "role": "assistant"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 30},
            "model": "test-model",
        },
        is_reusable=True,
    )

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    # Skill zonder direct_tool
    skill = Skill(
        id="normal",
        name="Normal Skill",
        trigger=SkillTrigger(command="/test"),
        prompt_template="Doe iets met {user_input}",
    )
    registry = SkillRegistry(settings.skills_dir)
    registry._skills = {"normal": skill}
    cortex._skill_registry = registry

    task = Task(description="/test hallo")
    result = await cortex.process_task(task)

    # Moet door de LLM pipeline gaan (strategy != "direct")
    assert result.strategy != "direct"

    await llm.close()
