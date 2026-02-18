"""Tests voor notify_user tool (tussentijdse voortgangsberichten via LLM)."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from cortexbot.bus.events import OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.models.context import ExecutionContext, set_current_context
from cortexbot.tools.interaction import NotifyUser


def _set_ctx(source: str = "", reply_to: str = "", session_id: str = "test-sess") -> None:
    """Helper: zet een ExecutionContext voor tests."""
    set_current_context(ExecutionContext(
        session_id=session_id, source=source, reply_to=reply_to,
    ))


# --- NotifyUser tool tests ---


async def test_notify_user_publishes_outbound():
    """notify_user publiceert een OutboundMessage met notification_type='progress'."""
    bus = MessageBus()
    bus.register_adapter("test")
    tool = NotifyUser(bus)
    _set_ctx(source="test", reply_to="user123")

    result = await tool.execute(message="Even bezig...")

    assert result == "ok"
    # Haal het bericht op van de bus
    msg = await asyncio.wait_for(bus.get_outbound(adapter_id="test"), timeout=1.0)
    assert msg.notification_type == "progress"
    assert msg.content == "Even bezig..."
    assert msg.source == "test"
    assert msg.reply_to == "user123"


async def test_notify_user_requires_message():
    """notify_user geeft een foutmelding als message leeg is."""
    bus = MessageBus()
    tool = NotifyUser(bus)

    result = await tool.execute(message="")
    assert "error" in result.lower()


async def test_notify_user_truncates_long_message():
    """Berichten langer dan 500 tekens worden afgekapt."""
    bus = MessageBus()
    bus.register_adapter("test")
    tool = NotifyUser(bus)
    _set_ctx(source="test")

    long_msg = "x" * 600
    result = await tool.execute(message=long_msg)

    assert result == "ok"
    msg = await asyncio.wait_for(bus.get_outbound(adapter_id="test"), timeout=1.0)
    assert len(msg.content) == 500


async def test_notify_user_survives_bus_error():
    """Als de bus faalt, crasht de tool niet."""
    bus = MessageBus()
    tool = NotifyUser(bus)
    _set_ctx(source="test")

    # Mock publish_outbound om een fout te gooien
    with patch.object(bus, "publish_outbound", side_effect=RuntimeError("bus down")):
        result = await tool.execute(message="dit faalt")

    # Tool moet "ok" teruggeven ondanks de fout
    assert result == "ok"


async def test_notify_user_schema():
    """parameters_schema bevat verplicht 'message' veld."""
    bus = MessageBus()
    tool = NotifyUser(bus)

    schema = tool.parameters_schema()
    assert "message" in schema["properties"]
    assert schema["required"] == ["message"]
