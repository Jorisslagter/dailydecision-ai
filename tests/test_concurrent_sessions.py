"""Tests voor concurrent sessie-support: ExecutionContext isolatie en parallel dispatch."""

from __future__ import annotations

import asyncio

from cortexbot.bus.events import InboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.models.context import ExecutionContext, get_current_context, set_current_context
from cortexbot.models.types import Task
from cortexbot.tools.base import Tool


# --- ExecutionContext isolatie tests ---


async def test_contextvars_isolation_between_tasks():
    """Twee async tasks krijgen elk hun eigen ExecutionContext."""
    results: dict[str, str] = {}

    async def worker(name: str, source: str):
        set_current_context(ExecutionContext(
            session_id=f"sess-{name}", source=source, reply_to=f"reply-{name}",
        ))
        # Simuleer async werk
        await asyncio.sleep(0.01)
        ctx = get_current_context()
        results[name] = ctx.source if ctx else "NONE"

    await asyncio.gather(
        worker("a", "discord"),
        worker("b", "whatsapp"),
    )

    assert results["a"] == "discord"
    assert results["b"] == "whatsapp"


async def test_tool_ctx_property_returns_correct_context():
    """Tool.ctx retourneert de context van de huidige async task."""

    class DummyTool(Tool):
        name = "dummy"
        description = "test"

        async def execute(self, **kwargs):
            return self.ctx.source if self.ctx else "NONE"

        def parameters_schema(self):
            return {"type": "object", "properties": {}}

    tool = DummyTool()
    results: dict[str, str] = {}

    async def run_tool(name: str, source: str):
        set_current_context(ExecutionContext(
            session_id=f"sess-{name}", source=source, reply_to="",
        ))
        results[name] = await tool.execute()

    await asyncio.gather(
        run_tool("a", "discord"),
        run_tool("b", "whatsapp"),
    )

    # Dezelfde tool instance, maar verschillende contexten
    assert results["a"] == "discord"
    assert results["b"] == "whatsapp"


async def test_context_not_leaked_between_sequential_calls():
    """Na een call is de context van de vorige call niet meer actief."""
    set_current_context(ExecutionContext(
        session_id="sess-1", source="discord", reply_to="chan-1",
    ))
    ctx1 = get_current_context()
    assert ctx1 and ctx1.session_id == "sess-1"

    set_current_context(ExecutionContext(
        session_id="sess-2", source="whatsapp", reply_to="chat-2",
    ))
    ctx2 = get_current_context()
    assert ctx2 and ctx2.session_id == "sess-2"


# --- MessageBus concurrent dispatch tests ---


async def test_bus_dispatches_different_sessions_concurrently():
    """Berichten voor verschillende sessies worden parallel verwerkt."""
    bus = MessageBus()
    bus.configure_debounce(default_seconds=0.05, max_wait_seconds=0.1)

    processing_order: list[str] = []

    async def slow_handler(msg: InboundMessage):
        session = msg.session_id or "unknown"
        processing_order.append(f"start-{session}")
        if session == "slow":
            # Wacht tot fast klaar is -- als het sequentieel was, zou dit deadlocken
            await asyncio.sleep(0.15)
        else:
            await asyncio.sleep(0.02)
        processing_order.append(f"end-{session}")

    bus.on_inbound(slow_handler)

    # Start dispatch in background
    dispatch_task = asyncio.create_task(bus.dispatch_inbound())

    # Publiceer twee berichten voor verschillende sessies
    await bus.publish_inbound(InboundMessage(
        task=Task(description="slow task"),
        session_id="slow",
        source="discord",
        reply_to="chan-1",
    ))
    await bus.publish_inbound(InboundMessage(
        task=Task(description="fast task"),
        session_id="fast",
        source="whatsapp",
        reply_to="chat-2",
    ))

    # Wacht lang genoeg voor beide handlers
    await asyncio.sleep(0.5)

    dispatch_task.cancel()
    try:
        await dispatch_task
    except asyncio.CancelledError:
        pass

    # Bij concurrent dispatch: fast moet klaar zijn voordat slow klaar is
    assert "start-slow" in processing_order
    assert "start-fast" in processing_order
    assert "end-fast" in processing_order
    assert "end-slow" in processing_order

    # Fast moet klaar zijn voor slow eindigt
    fast_end = processing_order.index("end-fast")
    slow_end = processing_order.index("end-slow")
    assert fast_end < slow_end


async def test_bus_same_session_stays_sequential():
    """Berichten voor dezelfde sessie worden NIET parallel verwerkt."""
    bus = MessageBus()
    bus.configure_debounce(default_seconds=0.05, max_wait_seconds=0.1)

    call_count = 0
    max_concurrent = 0
    current_concurrent = 0

    async def counting_handler(msg: InboundMessage):
        nonlocal call_count, max_concurrent, current_concurrent
        current_concurrent += 1
        max_concurrent = max(max_concurrent, current_concurrent)
        call_count += 1
        await asyncio.sleep(0.05)
        current_concurrent -= 1

    bus.on_inbound(counting_handler)

    dispatch_task = asyncio.create_task(bus.dispatch_inbound())

    # Twee berichten voor dezelfde sessie
    for i in range(2):
        await bus.publish_inbound(InboundMessage(
            task=Task(description=f"msg {i}"),
            session_id="same-session",
            source="discord",
            reply_to="chan-1",
        ))

    await asyncio.sleep(0.5)

    dispatch_task.cancel()
    try:
        await dispatch_task
    except asyncio.CancelledError:
        pass

    # Maximaal 1 concurrent handler per sessie
    assert max_concurrent <= 1


# --- Hippocampus working memory isolation ---


async def test_hippocampus_working_memory_session_scoped():
    """Working memory is gescoped per session_id."""
    from cortexbot.brain.hippocampus import Hippocampus
    from cortexbot.config import Settings
    from unittest.mock import AsyncMock

    db = AsyncMock()
    hippo = Hippocampus(Settings(_env_file=None), db)

    hippo.working_set("key", "value-a", session_id="sess-a")
    hippo.working_set("key", "value-b", session_id="sess-b")

    assert hippo.working_get("key", session_id="sess-a") == "value-a"
    assert hippo.working_get("key", session_id="sess-b") == "value-b"

    hippo.clear_session("sess-a")
    assert hippo.working_get("key", session_id="sess-a") is None
    assert hippo.working_get("key", session_id="sess-b") == "value-b"


async def test_hippocampus_working_memory_uses_context():
    """Working memory gebruikt automatisch de session_id uit ExecutionContext."""
    from cortexbot.brain.hippocampus import Hippocampus
    from cortexbot.config import Settings
    from unittest.mock import AsyncMock

    db = AsyncMock()
    hippo = Hippocampus(Settings(_env_file=None), db)

    set_current_context(ExecutionContext(
        session_id="ctx-session", source="test", reply_to="",
    ))

    hippo.working_set("foo", "bar")
    assert hippo.working_get("foo") == "bar"

    # Andere sessie ziet het niet
    assert hippo.working_get("foo", session_id="other") is None
