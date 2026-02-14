"""Async message bus op basis van asyncio.Queue."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Coroutine

from cortexbot.bus.events import InboundMessage, OutboundMessage


class MessageBus:
    def __init__(self) -> None:
        self._inbound: asyncio.Queue[InboundMessage] = asyncio.Queue()
        self._outbound: asyncio.Queue[OutboundMessage] = asyncio.Queue()
        self._handlers: list[Callable[[InboundMessage], Coroutine[Any, Any, None]]] = []

    async def publish_inbound(self, message: InboundMessage) -> None:
        await self._inbound.put(message)

    async def publish_outbound(self, message: OutboundMessage) -> None:
        await self._outbound.put(message)

    async def get_inbound(self, timeout: float | None = None) -> InboundMessage:
        if timeout:
            return await asyncio.wait_for(self._inbound.get(), timeout=timeout)
        return await self._inbound.get()

    async def get_outbound(self, timeout: float | None = None) -> OutboundMessage:
        if timeout:
            return await asyncio.wait_for(self._outbound.get(), timeout=timeout)
        return await self._outbound.get()

    def on_inbound(self, handler: Callable[[InboundMessage], Coroutine[Any, Any, None]]) -> None:
        self._handlers.append(handler)

    async def dispatch_inbound(self) -> None:
        """Luister continu op inbound berichten en dispatch naar handlers."""
        while True:
            message = await self._inbound.get()
            for handler in self._handlers:
                await handler(message)

    @property
    def inbound_empty(self) -> bool:
        return self._inbound.empty()

    @property
    def outbound_empty(self) -> bool:
        return self._outbound.empty()
