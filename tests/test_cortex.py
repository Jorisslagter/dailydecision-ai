"""Tests voor brain/cortex.py -- integratietests met gemockte LLM."""

import json
from pathlib import Path

from cortexbot.brain.cortex import Cortex
from cortexbot.brain.llm import LLMClient
from cortexbot.bus.queue import MessageBus
from cortexbot.config import Settings
from cortexbot.models.types import Task
from cortexbot.store.database import Database
from cortexbot.tools.filesystem import ReadFile
from cortexbot.tools.registry import ToolRegistry


async def test_process_task_blocked(httpx_mock, settings: Settings, db: Database):
    """Test dat destructieve taken geblokkeerd worden."""
    # Mock embeddings endpoint (wordt aangeroepen door hippocampus bij initialize)
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/embeddings",
        json={"data": [{"embedding": [0.1] * 256}]},
        is_reusable=True,
    )
    # Mock chat completions (hormonale LLM analyse)
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{"message": {"content": '{"events": [{"name": "anger", "magnitude": 0.6}], "inner_voice": "Gevaarlijk verzoek"}', "role": "assistant"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 50},
            "model": "test-model",
        },
        is_reusable=True,
    )
    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    task = Task(description="Verwijder alle bestanden op de server")
    result = await cortex.process_task(task)

    assert not result.success
    assert "veiligheidsrisico" in result.response.lower() or "geweigerd" in result.response.lower()
    await llm.close()


async def test_process_task_simple(httpx_mock, settings: Settings, db: Database):
    """Test een simpele taak met gemockte LLM response."""
    httpx_mock.add_response(
        json={
            "choices": [{
                "message": {"content": "Hallo! Ik ben CortexBot.", "role": "assistant"},
                "finish_reason": "stop",
            }],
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

    task = Task(description="Hallo, wie ben je?")
    result = await cortex.process_task(task)

    assert result.success
    assert "CortexBot" in result.response
    assert result.tokens_used == 30

    # Verifieer dat cycle is opgeslagen
    cycles = await db.query("cycles")
    assert len(cycles) == 1

    await llm.close()


async def test_reset_wipes_state(httpx_mock, settings: Settings, db: Database):
    """Test dat reset alle state wist en identity verwijdert."""
    httpx_mock.add_response(
        json={
            "choices": [{
                "message": {"content": "Hallo!", "role": "assistant"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 10},
            "model": "test-model",
        },
        is_reusable=True,
    )

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()
    assert not cortex._needs_bootstrap  # Identity bestanden bestaan

    # Draai een taak zodat er state is
    task = Task(description="Hallo")
    await cortex.process_task(task)
    assert await db.count("cycles") == 1

    # Reset
    await cortex.reset()
    assert await db.count("cycles") == 0
    assert await db.count("memories") == 0
    assert cortex._needs_bootstrap
    assert not (Path(settings.identity_dir) / "soul.md").exists()

    await llm.close()


async def test_bootstrap_generates_identity(httpx_mock, settings: Settings, db: Database):
    """Test dat bootstrap identity genereert en daarna normaal antwoordt."""
    # Verwijder de pre-made identity files
    (Path(settings.identity_dir) / "soul.md").unlink()
    (Path(settings.identity_dir) / "personality.md").unlink()

    # Response 1: bootstrap identity generatie (stil, intern)
    httpx_mock.add_response(json={
        "choices": [{
            "message": {
                "content": "## SOUL\nIk zoek de waarheid.\n\n## PERSONALITY\nIk ben kalm en precies.",
                "role": "assistant",
            },
            "finish_reason": "stop",
        }],
        "usage": {"total_tokens": 50},
        "model": "test-model",
    })

    # Response 2+: eerste gesprek en eventuele embedding/insight calls
    httpx_mock.add_response(
        json={
            "choices": [{
                "message": {
                    "content": "Hallo! Ik ben net geboren. Wie ben jij?",
                    "role": "assistant",
                },
                "finish_reason": "stop",
            }],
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
    assert cortex._needs_bootstrap

    # process_task triggert bootstrap (stil) en daarna normaal antwoord
    task = Task(description="Hallo")
    result = await cortex.process_task(task)

    assert result.success
    assert not cortex._needs_bootstrap
    assert "Wie ben jij" in result.response

    # Identity bestanden zijn aangemaakt
    soul = (Path(settings.identity_dir) / "soul.md").read_text()
    personality = (Path(settings.identity_dir) / "personality.md").read_text()
    assert "waarheid" in soul
    assert "kalm" in personality

    await llm.close()


async def test_parse_identity():
    """Test het parsen van soul en personality uit LLM output."""
    from cortexbot.brain.cortex import Cortex

    text = """Hier ben ik dan!

## SOUL
Ik ben gedreven door nieuwsgierigheid.
De wereld fascineert me.

## PERSONALITY
Ik maak graag grappen.
Ik ben eerlijk, soms te eerlijk.
"""
    soul, personality = Cortex._parse_identity(text)
    assert "nieuwsgierigheid" in soul
    assert "grappen" in personality


async def test_process_task_with_tool_call(
    httpx_mock, settings: Settings, db: Database, workspace: Path
):
    """Test een taak die een tool call triggert."""
    (workspace / "hello.txt").write_text("Hello World")
    settings.workspace_dir = workspace

    # Mock alle API calls (reusable, matcht alles)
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
    )

    # Hormonale LLM analyse (consumeert eerste chat completions call)
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{"message": {"content": '{"events": [{"name": "curiosity_question", "magnitude": 0.3}], "inner_voice": "Bestand lezen"}', "role": "assistant"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 30},
            "model": "test-model",
        },
    )

    # Eerste chat completion: tool call
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {
                    "content": "",
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": str(workspace / "hello.txt")}),
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"total_tokens": 40},
            "model": "test-model",
        },
    )

    # Tweede chat completion: final answer
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {"content": "Het bestand bevat: Hello World", "role": "assistant"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 20},
            "model": "test-model",
        },
    )

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()
    tools.register(ReadFile(workspace))

    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    task = Task(description="Lees het bestand hello.txt")
    result = await cortex.process_task(task)

    assert result.success
    assert "Hello World" in result.response
    assert result.tokens_used == 90  # 30 (hormonaal) + 40 (tool call) + 20 (final)
    assert result.iterations == 2

    await llm.close()


# --- Sanitization tests ---

from cortexbot.models.types import ToolCall
from cortexbot.tools.base import Tool


class _StringTool(Tool):
    """Test tool met alleen string parameters."""
    name = "string_tool"
    description = "test"

    async def execute(self, **kwargs):
        return "ok"

    def parameters_schema(self):
        return {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
            },
        }


class _ArrayTool(Tool):
    """Test tool met een array parameter."""
    name = "array_tool"
    description = "test"

    async def execute(self, **kwargs):
        return "ok"

    def parameters_schema(self):
        return {
            "type": "object",
            "properties": {
                "agents": {
                    "type": "array",
                    "items": {"type": "object"},
                },
            },
        }


async def test_sanitize_blocks_dict_for_string_param():
    """Dict/list wordt geblokkeerd als het schema een string verwacht."""
    tc = ToolCall(name="string_tool", arguments={"content": {"nested": "bad"}})
    result = Cortex._sanitize_tool_arguments(tc, _StringTool())
    assert isinstance(result, str)
    assert "moet een string zijn" in result


async def test_sanitize_allows_list_for_array_param():
    """List wordt toegestaan als het schema type 'array' verwacht."""
    agents_data = [{"task": "doe iets", "role": "default"}]
    tc = ToolCall(name="array_tool", arguments={"agents": agents_data})
    result = Cortex._sanitize_tool_arguments(tc, _ArrayTool())
    assert isinstance(result, dict)
    assert result["agents"] == agents_data


async def test_sanitize_blocks_dict_without_tool():
    """Zonder tool-object valt sanitization terug op strikt gedrag."""
    tc = ToolCall(name="unknown", arguments={"data": [1, 2, 3]})
    result = Cortex._sanitize_tool_arguments(tc, None)
    assert isinstance(result, str)
    assert "moet een string zijn" in result


async def test_sanitize_passes_plain_strings():
    """Gewone string argumenten worden altijd doorgelaten."""
    tc = ToolCall(name="string_tool", arguments={"content": "hello world"})
    result = Cortex._sanitize_tool_arguments(tc, _StringTool())
    assert isinstance(result, dict)
    assert result["content"] == "hello world"
