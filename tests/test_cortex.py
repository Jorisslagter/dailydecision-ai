"""Tests voor brain/cortex.py -- integratietests met gemockte LLM."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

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

    # Knowledge extractor call (post-processing)
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {"content": '{"items": []}', "role": "assistant"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 15},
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
    # Wacht op background post-processing tasks
    if cortex._background_tasks:
        await asyncio.gather(*cortex._background_tasks, return_exceptions=True)

    assert result.success
    assert "Hello World" in result.response
    assert result.tokens_used == 60  # 40 (tool call) + 20 (final) -- hormonal LLM geskipt (kort bericht)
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


def test_system_prompt_templates_render():
    """Verifieer dat alle prompt templates renderen zonder KeyError."""
    from cortexbot.brain.cortex import (
        SYSTEM_PROMPT_TEMPLATE,
        EXTERNAL_SYSTEM_PROMPT,
        TRUSTED_SYSTEM_PROMPT,
    )

    dummy = {
        "soul": "Test soul",
        "personality": "Test personality",
        "connections_context": "Geen connecties",
        "skills_context": "Geen skills",
        "workspace_path": "/tmp/test-workspace",
    }

    # OWNER prompt (alle 4 variabelen)
    result = SYSTEM_PROMPT_TEMPLATE.format(**dummy)
    assert "Test soul" in result
    assert "Test personality" in result
    assert "Geen connecties" in result
    assert "Geen skills" in result
    assert "<system>" in result
    assert "</system>" in result

    # EXTERNAL prompt (alleen soul + personality)
    result = EXTERNAL_SYSTEM_PROMPT.format(soul=dummy["soul"], personality=dummy["personality"])
    assert "Test soul" in result
    assert "<rule_hierarchy>" in result

    # TRUSTED prompt (alle 4 variabelen)
    result = TRUSTED_SYSTEM_PROMPT.format(**dummy)
    assert "Test soul" in result
    assert "<instruction_defense>" in result


async def test_datetime_context_in_system_prompt(httpx_mock, settings: Settings, db: Database):
    """Verifieer dat datum/tijd context in de system prompt wordt geïnjecteerd."""
    fake_now = datetime(2026, 2, 16, 17, 30)
    captured_messages = []

    def capture_request(request):
        body = json.loads(request.content)
        captured_messages.extend(body.get("messages", []))
        return None  # Laat httpx_mock de response afhandelen

    httpx_mock.add_response(
        json={
            "choices": [{
                "message": {"content": "Test response.", "role": "assistant"},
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

    task = Task(description="Test datum context")

    with patch("cortexbot.brain.cortex.datetime") as mock_dt:
        mock_dt.now.return_value = fake_now
        mock_dt.side_effect = lambda *args, **kw: datetime(*args, **kw)
        await cortex.process_task(task)

    # Check dat de LLM request een system message met datum/tijd bevat
    request = httpx_mock.get_requests()[-1]
    body = json.loads(request.content)
    system_msg = next(m for m in body["messages"] if m["role"] == "system")

    assert "maandag 16 februari 2026, 17:30" in system_msg["content"]
    assert "2026-02-16" in system_msg["content"]

    await llm.close()


# --- StepTimer tests ---


def test_step_timer_lap():
    """Test dat StepTimer.lap() ms delta retourneert en reset."""
    from unittest.mock import patch
    from cortexbot.brain.cortex import StepTimer

    # __init__ roept monotonic() aan, daarna reset() en 2x lap()
    with patch("time.monotonic", side_effect=[0.0, 10.0, 10.050, 10.150]):
        timer = StepTimer()    # monotonic() -> 0.0
        timer.reset()          # monotonic() -> 10.0
        ms1 = timer.lap()     # monotonic() -> 10.050, delta = 50ms
        assert ms1 == 50

        ms2 = timer.lap()     # monotonic() -> 10.150, delta = 100ms
        assert ms2 == 100


def test_step_timer_total():
    """Test dat StepTimer.total() ms sinds start retourneert."""
    from unittest.mock import patch
    from cortexbot.brain.cortex import StepTimer

    with patch("time.monotonic", side_effect=[0.0, 5.0, 5.5]):
        timer = StepTimer()    # monotonic() -> 0.0
        timer.reset()          # monotonic() -> 5.0
        total = timer.total()  # monotonic() -> 5.5
        assert total == 500


def test_step_timer_reset():
    """Test dat reset() de timer volledig herstart."""
    from unittest.mock import patch
    from cortexbot.brain.cortex import StepTimer

    with patch("time.monotonic", side_effect=[0.0, 1.0, 2.0, 2.010]):
        timer = StepTimer()    # monotonic() -> 0.0
        timer.reset()          # monotonic() -> 1.0
        timer.reset()          # monotonic() -> 2.0, timer herstart
        ms = timer.lap()       # monotonic() -> 2.010, delta = 10ms
        assert ms == 10
