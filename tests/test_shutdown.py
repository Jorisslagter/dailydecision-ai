"""Tests voor ShutdownServer en CancelShutdown tools."""

import asyncio

from cortexbot.bus.queue import MessageBus
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.server import CancelShutdown, ShutdownServer


def _make_shutdown(
    shutdown_event: asyncio.Event | None = None,
    bus: MessageBus | None = None,
) -> ShutdownServer:
    """Helper om een ShutdownServer met defaults aan te maken."""
    # Reset class-level state tussen tests
    ShutdownServer._countdown_task = None
    ShutdownServer._is_shutting_down = False
    return ShutdownServer(
        shutdown_event=shutdown_event or asyncio.Event(),
        bus=bus or MessageBus(),
    )


async def test_shutdown_permission_is_admin():
    tool = _make_shutdown()
    assert tool.required_permission == PermissionLevel.ADMIN


async def test_direct_shutdown_sets_event():
    event = asyncio.Event()
    tool = _make_shutdown(shutdown_event=event)
    result = await tool.execute(reason="test")
    assert event.is_set()
    assert "test" in result


async def test_direct_shutdown_without_reason():
    event = asyncio.Event()
    tool = _make_shutdown(shutdown_event=event)
    result = await tool.execute()
    assert event.is_set()
    assert "geen reden opgegeven" in result


async def test_shutdown_with_countdown():
    event = asyncio.Event()
    bus = MessageBus()
    bus.register_adapter("test-adapter")
    tool = _make_shutdown(shutdown_event=event, bus=bus)

    result = await tool.execute(reason="onderhoud", delay=2)
    assert "countdown" in result.lower() or "2s" in result
    assert not event.is_set()  # Nog niet afgesloten

    # Wacht tot countdown klaar is
    await asyncio.sleep(3)
    assert event.is_set()


async def test_shutdown_countdown_broadcasts():
    event = asyncio.Event()
    bus = MessageBus()
    bus.register_adapter("adapter-a")
    bus.register_adapter("adapter-b")
    tool = _make_shutdown(shutdown_event=event, bus=bus)

    await tool.execute(reason="test", delay=2)

    # Er moeten broadcasts in beide adapter queues staan
    msg_a = await asyncio.wait_for(
        bus.get_outbound(adapter_id="adapter-a"), timeout=1.0
    )
    msg_b = await asyncio.wait_for(
        bus.get_outbound(adapter_id="adapter-b"), timeout=1.0
    )
    assert "shutdown" in msg_a.content.lower() or "test" in msg_a.content.lower()
    assert msg_a.notification_type == "system_info"
    assert msg_b.notification_type == "system_info"

    # Cleanup: wacht tot countdown klaar is
    await asyncio.sleep(3)


async def test_cancel_shutdown():
    event = asyncio.Event()
    tool = _make_shutdown(shutdown_event=event)
    cancel = CancelShutdown()

    await tool.execute(reason="test", delay=10)
    assert ShutdownServer._is_shutting_down

    result = await cancel.execute()
    assert "geannuleerd" in result.lower()
    assert not ShutdownServer._is_shutting_down
    assert not event.is_set()


async def test_cancel_without_active_shutdown():
    # Reset state
    ShutdownServer._countdown_task = None
    ShutdownServer._is_shutting_down = False

    cancel = CancelShutdown()
    result = await cancel.execute()
    assert "geen actieve shutdown" in result.lower()


async def test_double_shutdown_rejected():
    tool = _make_shutdown()
    await tool.execute(reason="eerste", delay=10)

    result = await tool.execute(reason="tweede")
    assert "loopt al" in result.lower()

    # Cleanup
    if ShutdownServer._countdown_task:
        ShutdownServer._countdown_task.cancel()
        try:
            await ShutdownServer._countdown_task
        except asyncio.CancelledError:
            pass


async def test_invalid_reason_rejected():
    tool = _make_shutdown()
    result = await tool.execute(reason="<script>alert('xss')</script>")
    assert "ongeldige reden" in result.lower()


async def test_reason_truncated():
    event = asyncio.Event()
    tool = _make_shutdown(shutdown_event=event)
    long_reason = "a" * 300
    await tool.execute(reason=long_reason)
    # Moet geaccepteerd worden (truncated, niet rejected)
    assert event.is_set()


async def test_delay_clamped_to_max():
    event = asyncio.Event()
    tool = _make_shutdown(shutdown_event=event)
    # Delay groter dan max wordt geclamped
    result = await tool.execute(delay=999)
    assert "300" in result or "countdown" in result.lower()
    # Cleanup
    if ShutdownServer._countdown_task:
        ShutdownServer._countdown_task.cancel()
        try:
            await ShutdownServer._countdown_task
        except asyncio.CancelledError:
            pass


async def test_delay_string_converted():
    event = asyncio.Event()
    tool = _make_shutdown(shutdown_event=event)
    result = await tool.execute(delay="5")  # type: ignore[arg-type]
    assert "countdown" in result.lower() or "5s" in result
    # Cleanup
    if ShutdownServer._countdown_task:
        ShutdownServer._countdown_task.cancel()
        try:
            await ShutdownServer._countdown_task
        except asyncio.CancelledError:
            pass


async def test_delay_invalid_string_rejected():
    tool = _make_shutdown()
    result = await tool.execute(delay="abc")  # type: ignore[arg-type]
    assert "ongeldige delay" in result.lower()


async def test_schema_has_required_fields():
    tool = _make_shutdown()
    schema = tool.parameters_schema()
    assert "reason" in schema["properties"]
    assert "delay" in schema["properties"]
    assert schema["properties"]["delay"]["type"] == "integer"

    cancel = CancelShutdown()
    cancel_schema = cancel.parameters_schema()
    assert cancel_schema["properties"] == {}
