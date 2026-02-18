"""Abstract base class voor connection adapters."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable

from loguru import logger

if TYPE_CHECKING:
    from cortexbot.bus.events import OutboundMessage
    from cortexbot.bus.queue import MessageBus
    from cortexbot.models.agents import AgentProfile, ConnectionConfig

# Type alias voor contact resolver: (platform_id, platform) -> contact dict | None
ContactResolverFn = Callable[[str, str], dict[str, Any] | None]
# Type alias voor contact creator: (platform_id, platform, display_name) -> None
ContactCreatorFn = Callable[[str, str, str], None]
# Type alias voor outbound error callback: (error, task_id, adapter_id) -> None
OutboundErrorFn = Callable[[Exception, str, str], Any]


class ConnectionAdapter(ABC):
    """Basis adapter voor een platform-connectie.

    Elke adapter heeft een unieke ID, type, en agent profile.
    De bus wordt gebruikt voor inbound/outbound berichtenverkeer.
    """

    def __init__(
        self,
        config: ConnectionConfig,
        bus: MessageBus,
        agent_profile: AgentProfile,
    ) -> None:
        self.adapter_id = config.id
        self.adapter_type = config.adapter_type
        self.config = config
        self.agent_profile = agent_profile
        self._bus = bus
        self._outbound_task: asyncio.Task | None = None

        # Contact resolver callback: (platform_id, platform) -> contact dict | None
        self.contact_resolver: ContactResolverFn | None = None
        # Contact creator callback: (platform_id, platform, display_name) -> None
        self.contact_creator: ContactCreatorFn | None = None
        # Outbound error callback: (error, task_id, adapter_id) -> None
        self.on_outbound_error: OutboundErrorFn | None = None

        # Registreer deze adapter bij de bus
        self._bus.register_adapter(self.adapter_id)

    @abstractmethod
    async def start(self) -> None:
        """Start de adapter (connect naar platform, begin met luisteren)."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop de adapter en ruim resources op."""

    @abstractmethod
    async def send_response(self, message: OutboundMessage) -> None:
        """Stuur een outbound bericht naar het platform."""

    async def listen_outbound(self) -> None:
        """Luister op de outbound queue en stuur berichten door.

        Default implementatie: poll de adapter-specifieke queue.
        Kan overschreven worden door adapters die dit anders doen (bijv. CLI).
        """
        logger.debug("Outbound listener gestart voor {}", self.adapter_id)
        while True:
            try:
                message = await self._bus.get_outbound(adapter_id=self.adapter_id)
                await self.send_response(message)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Fout bij outbound verwerking voor {}: {}", self.adapter_id, e)
                if self.on_outbound_error:
                    try:
                        task_id = getattr(message, "task_id", "")
                        result = self.on_outbound_error(e, task_id, self.adapter_id)
                        if asyncio.iscoroutine(result):
                            await result
                    except Exception:
                        logger.debug("on_outbound_error callback mislukt")

    def start_outbound_listener(self) -> None:
        """Start de outbound listener als background task."""
        if self._outbound_task is None or self._outbound_task.done():
            self._outbound_task = asyncio.create_task(self.listen_outbound())

    def stop_outbound_listener(self) -> None:
        """Stop de outbound listener."""
        if self._outbound_task and not self._outbound_task.done():
            self._outbound_task.cancel()
            self._outbound_task = None
