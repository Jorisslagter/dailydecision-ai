"""Tests voor tussentijdse voortgangsberichten (on_progress)."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from cortexbot.brain.amygdala import Amygdala
from cortexbot.brain.cortex import Cortex
from cortexbot.brain.llm import LLMClient
from cortexbot.brain.subcortex import SubCortex
from cortexbot.bus.queue import MessageBus
from cortexbot.config import Settings
from cortexbot.models.types import BudgetState, LLMResponse, ToolCall
from cortexbot.store.database import Database
from cortexbot.tools.base import Tool
from cortexbot.tools.registry import ToolRegistry


# --- Helpers ---


def _make_llm_response(content: str = "klaar", tokens: int = 50) -> LLMResponse:
    return LLMResponse(content=content, tool_calls=[], model="test", tokens_used=tokens)


def _make_llm_response_with_tool(
    tool_name: str, args: dict, content: str = "", tokens: int = 30
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=[ToolCall(name=tool_name, arguments=args, id="tc_1")],
        model="test",
        tokens_used=tokens,
    )


class DummyTool(Tool):
    name = "dummy_tool"
    description = "Test tool"

    async def execute(self, input: str = "", **kwargs) -> str:
        return f"dummy: {input}"

    def parameters_schema(self):
        return {"type": "object", "properties": {"input": {"type": "string"}}}


def _make_cortex(settings: Settings, db: Database) -> Cortex:
    """Maak een Cortex met minimale mocks voor _progress tests."""
    llm = MagicMock(spec=LLMClient)
    bus = MessageBus()
    tools = ToolRegistry()
    return Cortex(settings, db, llm, bus, tools)


# --- Cortex._progress tests ---


async def test_progress_calls_callback(settings, db):
    """_progress roept on_progress aan als het gezet is."""
    cortex = _make_cortex(settings, db)

    received = []
    cortex.on_progress = AsyncMock(side_effect=lambda msg: received.append(msg))

    await cortex._progress("test bericht")

    assert received == ["test bericht"]
    cortex.on_progress.assert_awaited_once_with("test bericht")


async def test_progress_skipped_when_no_callback(settings, db):
    """_progress doet niets als on_progress None is."""
    cortex = _make_cortex(settings, db)
    cortex.on_progress = None

    # Mag geen exception geven
    await cortex._progress("test bericht")


async def test_progress_throttling(settings, db):
    """_progress stuurt max 1 bericht per 5 seconden."""
    cortex = _make_cortex(settings, db)

    received = []
    cortex.on_progress = AsyncMock(side_effect=lambda msg: received.append(msg))
    cortex._last_progress_time = 0.0

    # Eerste bericht: direct verstuurd
    await cortex._progress("bericht 1")
    assert len(received) == 1

    # Tweede bericht: gethrottled (minder dan 5s later)
    await cortex._progress("bericht 2")
    assert len(received) == 1  # Nog steeds 1

    # Simuleer dat er 5+ seconden voorbij zijn
    cortex._last_progress_time = time.monotonic() - 6.0
    await cortex._progress("bericht 3")
    assert len(received) == 2
    assert received == ["bericht 1", "bericht 3"]


async def test_progress_error_is_swallowed(settings, db):
    """Fouten in on_progress worden gelogd maar niet doorgegooid."""
    cortex = _make_cortex(settings, db)

    cortex.on_progress = AsyncMock(side_effect=RuntimeError("bus down"))
    cortex._last_progress_time = 0.0

    # Mag geen exception geven
    await cortex._progress("test bericht")


async def test_progress_throttle_resets_per_message(settings, db):
    """_last_progress_time wordt gereset zodat eerste bericht altijd door komt."""
    cortex = _make_cortex(settings, db)

    # Simuleer dat er net een bericht is geweest (throttle actief)
    cortex._last_progress_time = time.monotonic()

    received = []
    cortex.on_progress = AsyncMock(side_effect=lambda msg: received.append(msg))

    # Dit zou gethrottled worden
    await cortex._progress("zou niet moeten")
    assert len(received) == 0

    # Reset throttle (zoals handle_message doet)
    cortex._last_progress_time = 0.0
    await cortex._progress("eerste van nieuw bericht")
    assert len(received) == 1


# --- SubCortex on_progress tests ---


async def test_subcortex_progress_fires_on_iteration_2():
    """SubCortex stuurt progress vanaf iteratie 2."""
    mock_llm = AsyncMock(spec=LLMClient)
    mock_llm.chat.side_effect = [
        # Iteratie 1: tool call
        _make_llm_response_with_tool("dummy_tool", {"input": "hello"}),
        # Iteratie 2: tool call (progress zou moeten vuren)
        _make_llm_response_with_tool("dummy_tool", {"input": "world"}),
        # Iteratie 3: klaar
        _make_llm_response("done"),
    ]

    budget = BudgetState(daily_limit=10_000, task_limit=10_000)
    progress_calls = []

    async def track_progress(msg: str) -> None:
        progress_calls.append(msg)

    subcortex = SubCortex(
        llm=mock_llm,
        tools={"dummy_tool": DummyTool()},
        amygdala=Amygdala(),
        parent_budget=budget,
        model="test-model",
        depth=0,
        on_progress=track_progress,
    )
    result = await subcortex.run("doe iets", role="default")

    assert result.success
    # Iteratie 0: geen progress, iteratie 1+: progress
    assert len(progress_calls) == 2
    assert "stap 2" in progress_calls[0].lower()
    assert "stap 3" in progress_calls[1].lower()


async def test_subcortex_no_progress_without_callback():
    """SubCortex zonder on_progress geeft geen errors."""
    mock_llm = AsyncMock(spec=LLMClient)
    mock_llm.chat.return_value = _make_llm_response()

    budget = BudgetState(daily_limit=10_000, task_limit=10_000)
    subcortex = SubCortex(
        llm=mock_llm,
        tools={"dummy_tool": DummyTool()},
        amygdala=Amygdala(),
        parent_budget=budget,
        model="test-model",
        depth=0,
        on_progress=None,
    )
    result = await subcortex.run("simpele vraag")

    assert result.success
