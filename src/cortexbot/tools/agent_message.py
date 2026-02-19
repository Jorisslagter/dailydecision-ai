"""SendToAgent tool -- stuur berichten naar andere agents (lokaal of via NATS)."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, Any, Callable

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.models.agents import AgentProfile

# Validatie: agent naam mag alleen alfanumeriek, underscore en koppelteken zijn
_VALID_AGENT_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_MAX_MESSAGE_LEN = 16_384


class SendToAgent(Tool):
    name = "send_to_agent"
    description = (
        "Stuur een taak of bericht naar een andere agent in het team. "
        "Gebruik dit bij: (1) code-taken -> agent='developer', "
        "(2) langlopende achtergrondtaken -> agent='worker', "
        "(3) berichten schrijven of samenvatten -> agent='assistant', "
        "(4) terugrapporteren aan de hoofdagent -> agent='main'. "
        "wait_for_reply=True voor directe resultaten, False voor vuur-en-vergeet. "
        "as_interrupt=True om iemand tijdens een actieve taak te onderbreken."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(
        self,
        bus: Any,
        nats_bus_getter: Callable[[], Any | None],
        register_result_future: Callable[[str, asyncio.Future], None],
        unregister_result_future: Callable[[str], None],
    ) -> None:
        self._bus = bus
        self._get_nats = nats_bus_getter
        self._register_result_future = register_result_future
        self._unregister_result_future = unregister_result_future
        self._agents: dict[str, AgentProfile] = {}

    def update_agents(self, agents: dict[str, Any]) -> None:
        """Update de beschikbare agentprofielen (na manager.load_config())."""
        self._agents = agents

    def _validate_inputs(self, agent: str, message: str) -> str | None:
        """Valideer agent naam en bericht. Retourneert foutmelding of None als alles OK is."""
        if not _VALID_AGENT_NAME.match(agent):
            return (
                f"Ongeldige agent naam '{agent}'. "
                "Alleen letters, cijfers, _ en - zijn toegestaan (max 64 tekens)."
            )
        if len(message) > _MAX_MESSAGE_LEN:
            return f"Bericht te lang ({len(message)} tekens, max {_MAX_MESSAGE_LEN})."
        if "\x00" in message:
            return "Bericht bevat ongeldige tekens (null bytes)."
        return None

    async def execute(
        self,
        agent: str,
        message: str,
        node_id: str = "",
        as_interrupt: bool = False,
        wait_for_reply: bool = False,
        timeout: float = 30.0,
    ) -> str:
        err = self._validate_inputs(agent, message)
        if err:
            return f"Fout: {err}"

        if node_id:
            return await self._send_via_nats(node_id, agent, message, timeout)
        if as_interrupt:
            return await self._send_as_interrupt(agent, message)
        return await self._send_local(agent, message, wait_for_reply, timeout)

    async def _send_as_interrupt(self, agent: str, message: str) -> str:
        """Injecteer als interrupt in de actieve sessie van de doelagent."""
        from cortexbot.bus.events import Interrupt

        ctx = self.ctx
        from_name = ctx.agent_profile.name if ctx and ctx.agent_profile else "unknown"
        interrupt = Interrupt(
            content=f"[{from_name}]: {message}",
            source=f"agent:{from_name}",
            urgency="normal",
            target_agent=agent,
        )
        await self._bus.publish_interrupt(interrupt)
        logger.debug("Interrupt verstuurd naar agent '{}' van '{}'", agent, from_name)
        return f"Interrupt verstuurd naar agent '{agent}'."

    async def _send_local(
        self, agent: str, message: str, wait_for_reply: bool, timeout: float
    ) -> str:
        """Verwerk lokaal in de eigen sessie van de doelagent."""
        import uuid

        from cortexbot.bus.events import InboundMessage
        from cortexbot.models.types import Task

        ctx = self.ctx
        from_name = ctx.agent_profile.name if ctx and ctx.agent_profile else "unknown"
        profile = self._agents.get(agent)
        if not profile:
            return (
                f"Agent '{agent}' niet gevonden in de configuratie. "
                f"Bekende agents: {', '.join(self._agents.keys()) or '(geen)'}."
            )

        correlation_id = uuid.uuid4().hex[:12]
        task = Task(
            description=message,
            context={"from_agent": from_name},
        )
        msg = InboundMessage(
            task=task,
            source=f"agent:{from_name}",
            correlation_id=correlation_id,
            agent_profile=profile,
            bypass_debounce=True,
        )

        if wait_for_reply:
            loop = asyncio.get_event_loop()
            future: asyncio.Future[Any] = loop.create_future()
            self._register_result_future(correlation_id, future)
            await self._bus.publish_inbound(msg)
            try:
                outbound = await asyncio.wait_for(future, timeout=timeout)
                reply_content = outbound.content if hasattr(outbound, "content") else str(outbound)
                logger.debug("Reply ontvangen van agent '{}': {:.80}", agent, reply_content)
                return f"[{agent}]: {reply_content}"
            except asyncio.TimeoutError:
                self._unregister_result_future(correlation_id)
                logger.warning(
                    "Timeout wachten op reply van agent '{}' na {}s", agent, timeout
                )
                return f"Timeout: agent '{agent}' reageerde niet binnen {timeout:.0f}s."
        else:
            await self._bus.publish_inbound(msg)
            logger.debug("Bericht verstuurd naar agent '{}' van '{}'", agent, from_name)
            return f"Bericht verstuurd naar agent '{agent}'."

    async def _send_via_nats(
        self, node_id: str, agent: str, message: str, timeout: float
    ) -> str:
        """Stuur via het NATS mesh netwerk naar een andere node."""
        nats_bus = self._get_nats()
        if not nats_bus:
            return (
                f"NATS niet beschikbaar; kan agent '{agent}' op node '{node_id}' niet bereiken. "
                "Controleer of de NATS extensie geladen en verbonden is."
            )
        try:
            result = await nats_bus.request(
                node_id,
                {"tool": "agent_message", "args": {"agent": agent, "message": message}},
                timeout=timeout,
            )
            if result.get("success"):
                return result.get("result", f"Bericht afgeleverd op node '{node_id}'.")
            return f"Fout op node '{node_id}': {result.get('error', 'onbekend')}"
        except RuntimeError as e:
            logger.warning("NATS fout bij verzenden naar {}/{}: {}", node_id, agent, e)
            return f"NATS fout: {e}"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "description": "Naam van de doelagent (zoals gedefinieerd in connections.json)",
                },
                "message": {
                    "type": "string",
                    "description": "De taak of het bericht voor de agent",
                },
                "node_id": {
                    "type": "string",
                    "description": "Node-ID voor remote agents via NATS (leeg = lokaal)",
                },
                "as_interrupt": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "True = injecteer in de actieve sessie als notificatie, "
                        "False = verwerk in de eigen agentsessie (aanbevolen)"
                    ),
                },
                "wait_for_reply": {
                    "type": "boolean",
                    "default": False,
                    "description": "Wacht op de reactie van de doelagent (max timeout seconden)",
                },
                "timeout": {
                    "type": "number",
                    "default": 30.0,
                    "description": "Maximale wachttijd in seconden bij wait_for_reply=True",
                },
            },
            "required": ["agent", "message"],
        }
