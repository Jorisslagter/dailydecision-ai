"""Tests voor bus/queue.py en bus/events.py."""

import asyncio

from cortexbot.bus.events import InboundMessage, OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.models.types import Task


async def test_publish_and_get_inbound():
    bus = MessageBus()
    task = Task(description="test")
    msg = InboundMessage(task=task)

    await bus.publish_inbound(msg)
    assert not bus.inbound_empty

    received = await bus.get_inbound(timeout=1)
    assert received.task.description == "test"
    assert bus.inbound_empty


async def test_publish_and_get_outbound():
    bus = MessageBus()
    msg = OutboundMessage(content="antwoord", task_id="t1")

    await bus.publish_outbound(msg)
    received = await bus.get_outbound(timeout=1)
    assert received.content == "antwoord"
    assert received.task_id == "t1"


async def test_dispatch_calls_handlers():
    bus = MessageBus()
    results: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)

    bus.on_inbound(handler)

    task = Task(description="dispatch test")
    await bus.publish_inbound(InboundMessage(task=task))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    await asyncio.sleep(0.05)
    dispatch.cancel()

    assert results == ["dispatch test"]
