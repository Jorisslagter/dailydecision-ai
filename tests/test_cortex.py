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
    httpx_mock.add_response(json={
        "choices": [{
            "message": {"content": "Hallo! Ik ben CortexBot.", "role": "assistant"},
            "finish_reason": "stop",
        }],
        "usage": {"total_tokens": 30},
        "model": "test-model",
    })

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


async def test_process_task_with_tool_call(
    httpx_mock, settings: Settings, db: Database, workspace: Path
):
    """Test een taak die een tool call triggert."""
    (workspace / "hello.txt").write_text("Hello World")
    settings.workspace_dir = workspace

    # Eerste response: tool call
    httpx_mock.add_response(json={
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
    })

    # Tweede response: final answer
    httpx_mock.add_response(json={
        "choices": [{
            "message": {"content": "Het bestand bevat: Hello World", "role": "assistant"},
            "finish_reason": "stop",
        }],
        "usage": {"total_tokens": 20},
        "model": "test-model",
    })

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
    assert result.tokens_used == 60
    assert result.iterations == 2

    await llm.close()
