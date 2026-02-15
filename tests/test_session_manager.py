"""Tests voor SessionManager: sessies, history, context en compaction."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import AsyncMock

import pytest

from cortexbot.brain.session_manager import SessionManager
from cortexbot.config import Settings
from cortexbot.store.database import Database


@pytest.fixture
async def session_mgr(db: Database, settings: Settings) -> SessionManager:
    return SessionManager(db, settings)


# --- Session lifecycle ---


@pytest.mark.asyncio
async def test_get_or_create_new_session(session_mgr: SessionManager) -> None:
    sid = await session_mgr.get_or_create("cli", "", "user1")
    assert len(sid) == 12

    session = await session_mgr.get_session(sid)
    assert session is not None
    assert session["source"] == "cli"
    assert session["message_count"] == 0


@pytest.mark.asyncio
async def test_get_or_create_returns_same_id(session_mgr: SessionManager) -> None:
    sid1 = await session_mgr.get_or_create("cli", "", "user1")
    sid2 = await session_mgr.get_or_create("cli", "", "user1")
    assert sid1 == sid2


@pytest.mark.asyncio
async def test_different_sources_get_different_sessions(session_mgr: SessionManager) -> None:
    sid1 = await session_mgr.get_or_create("cli", "", "user1")
    sid2 = await session_mgr.get_or_create("discord", "channel-123", "user1")
    assert sid1 != sid2


@pytest.mark.asyncio
async def test_list_sessions(session_mgr: SessionManager) -> None:
    await session_mgr.get_or_create("cli", "", "user1")
    await session_mgr.get_or_create("discord", "ch1", "user2")

    sessions = await session_mgr.list_sessions()
    assert len(sessions) == 2


# --- Conversation history ---


@pytest.mark.asyncio
async def test_add_message_increments_count(session_mgr: SessionManager) -> None:
    sid = await session_mgr.get_or_create("cli", "", "test")
    await session_mgr.add_message(sid, "user", "Hallo wereld")
    await session_mgr.add_message(sid, "assistant", "Hoi!")

    session = await session_mgr.get_session(sid)
    assert session["message_count"] == 2


@pytest.mark.asyncio
async def test_get_context_returns_messages(session_mgr: SessionManager) -> None:
    sid = await session_mgr.get_or_create("cli", "", "test")
    await session_mgr.add_message(sid, "user", "Vraag 1")
    await session_mgr.add_message(sid, "assistant", "Antwoord 1")
    await session_mgr.add_message(sid, "user", "Vraag 2")

    messages, needs_compaction = await session_mgr.get_context(sid, max_tokens=4000)
    assert len(messages) == 3
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Vraag 1"
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "Vraag 2"
    assert not needs_compaction


@pytest.mark.asyncio
async def test_get_context_trims_to_max_tokens(session_mgr: SessionManager) -> None:
    sid = await session_mgr.get_or_create("cli", "", "test")
    # Elk bericht ~100 tokens (400 chars / 4)
    for i in range(10):
        await session_mgr.add_message(sid, "user", "x" * 400)

    # Max 250 tokens -> past ~2-3 berichten
    messages, _ = await session_mgr.get_context(sid, max_tokens=250)
    assert len(messages) < 10
    assert len(messages) >= 2


@pytest.mark.asyncio
async def test_get_context_min_messages_guarantee(
    session_mgr: SessionManager, settings: Settings
) -> None:
    """Minimaal session_min_messages berichten behouden, ook bij laag token budget."""
    settings.session_min_messages = 6
    sid = await session_mgr.get_or_create("cli", "", "test")

    # 10 berichten van ~100 tokens elk
    for i in range(10):
        await session_mgr.add_message(sid, "user", "x" * 400)

    # Budget zo laag dat normaal maar ~1 bericht past, maar minimum is 6
    messages, _ = await session_mgr.get_context(sid, max_tokens=50)
    assert len(messages) >= 6


@pytest.mark.asyncio
async def test_get_context_signals_compaction(
    session_mgr: SessionManager, settings: Settings
) -> None:
    settings.compaction_message_threshold = 5
    sid = await session_mgr.get_or_create("cli", "", "test")

    for i in range(7):
        await session_mgr.add_message(sid, "user", f"Bericht {i}")

    _, needs_compaction = await session_mgr.get_context(sid, max_tokens=4000)
    assert needs_compaction


@pytest.mark.asyncio
async def test_tool_messages_in_history(session_mgr: SessionManager) -> None:
    sid = await session_mgr.get_or_create("cli", "", "test")
    await session_mgr.add_message(
        sid, "assistant", "",
        tool_calls=[{"id": "tc1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
    )
    await session_mgr.add_message(sid, "tool", "file contents", tool_call_id="tc1")

    messages, _ = await session_mgr.get_context(sid, max_tokens=4000)
    assert len(messages) == 2
    assert messages[0]["tool_calls"] is not None
    assert messages[1]["tool_call_id"] == "tc1"


# --- Compaction ---


@dataclass
class FakeLLMResponse:
    content: str
    tokens_used: int = 0
    tool_calls: list = None

    def __post_init__(self):
        if self.tool_calls is None:
            self.tool_calls = []


@pytest.mark.asyncio
async def test_compaction_flow(session_mgr: SessionManager, settings: Settings) -> None:
    settings.compaction_recent_keep = 2
    sid = await session_mgr.get_or_create("cli", "", "test")

    # Voeg genoeg berichten toe
    for i in range(6):
        await session_mgr.add_message(sid, "user", f"Bericht {i}")

    # Mock LLM
    mock_llm = AsyncMock()
    mock_llm.chat = AsyncMock(side_effect=[
        FakeLLMResponse(content="Feit 1: gebruiker heet Test"),
        FakeLLMResponse(content="Samenvatting van het gesprek"),
    ])

    await session_mgr._compact(sid, mock_llm)

    # Check: summary opgeslagen
    summary = await session_mgr.get_latest_summary(sid)
    assert summary == "Samenvatting van het gesprek"

    # Check: oude berichten gemarkeerd als gecompacteerd
    messages, _ = await session_mgr.get_context(sid, max_tokens=4000)
    assert len(messages) == 2  # Alleen de recent_keep berichten


@pytest.mark.asyncio
async def test_compaction_lock_prevents_double_run(
    session_mgr: SessionManager, settings: Settings
) -> None:
    """Verify dat de lock dubbele compaction voorkomt."""
    import asyncio

    settings.compaction_recent_keep = 2
    sid = await session_mgr.get_or_create("cli", "", "test")

    for i in range(6):
        await session_mgr.add_message(sid, "user", f"Bericht {i}")

    call_count = 0

    async def slow_chat(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.1)
        return FakeLLMResponse(content="result")

    mock_llm = AsyncMock()
    mock_llm.chat = slow_chat

    # Start twee compactions tegelijk
    await asyncio.gather(
        session_mgr._compact(sid, mock_llm),
        session_mgr._compact(sid, mock_llm),
    )

    # Alleen de eerste zou berichten moeten compacten
    # De tweede vindt <= recent_keep berichten en stopt
    assert call_count == 2  # Eerste doet 2 calls, tweede vindt niks


@pytest.mark.asyncio
async def test_no_summary_returns_none(session_mgr: SessionManager) -> None:
    sid = await session_mgr.get_or_create("cli", "", "test")
    summary = await session_mgr.get_latest_summary(sid)
    assert summary is None


@pytest.mark.asyncio
async def test_compaction_cumulative_summary(
    session_mgr: SessionManager, settings: Settings, db: Database
) -> None:
    """Verify dat een tweede compaction de vorige summary meeneemt."""
    settings.compaction_recent_keep = 2
    sid = await session_mgr.get_or_create("cli", "", "test")

    # Eerste batch berichten + compaction
    for i in range(6):
        await session_mgr.add_message(sid, "user", f"Ronde1 bericht {i}")

    call_args: list[list] = []

    async def capture_chat(messages, **kwargs):
        call_args.append(messages)
        return FakeLLMResponse(content="Samenvatting ronde 1")

    mock_llm = AsyncMock()
    mock_llm.chat = capture_chat

    await session_mgr._compact(sid, mock_llm)
    assert await session_mgr.get_latest_summary(sid) == "Samenvatting ronde 1"

    # Tweede batch berichten + compaction
    for i in range(6):
        await session_mgr.add_message(sid, "user", f"Ronde2 bericht {i}")

    call_args.clear()

    async def capture_chat_2(messages, **kwargs):
        call_args.append(messages)
        return FakeLLMResponse(content="Cumulatieve samenvatting")

    mock_llm.chat = capture_chat_2
    await session_mgr._compact(sid, mock_llm)

    # De summarize prompt (2e call) moet de vorige summary bevatten
    summarize_call = call_args[1][0]["content"]
    assert "Samenvatting ronde 1" in summarize_call

    # Cleanup: alleen de nieuwste summary overblijft
    rows = await db.query("compaction_summaries", where="session_id = ?", params=(sid,))
    assert len(rows) == 1
    assert rows[0]["summary"] == "Cumulatieve samenvatting"


# --- Reset context ---


@pytest.mark.asyncio
async def test_reset_context_clears_summary(
    session_mgr: SessionManager, settings: Settings
) -> None:
    """Na reset_context moet get_latest_summary() None retourneren (clean slate)."""
    sid = await session_mgr.get_or_create("cli", "", "test")

    # Voeg berichten toe
    for i in range(4):
        await session_mgr.add_message(sid, "user", f"Bericht {i}")

    # Eerst een compaction om een summary te creeren
    mock_llm = AsyncMock()
    mock_llm.chat = AsyncMock(side_effect=[
        FakeLLMResponse(content="Feit: test data"),
        FakeLLMResponse(content="Compaction samenvatting"),
    ])
    settings.compaction_recent_keep = 2
    await session_mgr._compact(sid, mock_llm)

    # Verifieer dat er een summary is
    assert await session_mgr.get_latest_summary(sid) is not None

    # Nu reset_context aanroepen
    mock_llm.chat = AsyncMock(return_value=FakeLLMResponse(content="Reset samenvatting"))
    result = await session_mgr.reset_context(sid, "user_clear", mock_llm)
    assert "gereset" in result.lower() or "samengevat" in result.lower()

    # Na reset moet get_latest_summary() None retourneren
    assert await session_mgr.get_latest_summary(sid) is None


# --- Token estimation ---


def test_estimate_tokens() -> None:
    assert SessionManager._estimate_tokens("hello world") == 2  # 11 // 4
    assert SessionManager._estimate_tokens("") == 0
    assert SessionManager._estimate_tokens("a" * 100) == 25
