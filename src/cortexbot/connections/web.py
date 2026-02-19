"""Web connection adapter -- chat via de dashboard WebSocket hub."""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING

from loguru import logger

from cortexbot.bus.events import InboundMessage
from cortexbot.connections.base import ConnectionAdapter
from cortexbot.models.types import Task

if TYPE_CHECKING:
    from cortexbot.bus.events import OutboundMessage
    from cortexbot.bus.queue import MessageBus
    from cortexbot.models.agents import AgentProfile, ConnectionConfig
    from cortexbot.web.ws import WebSocketHub

# Input validatie limieten
_MAX_MESSAGE_LENGTH = 4000
_SESSION_ID_PATTERN = re.compile(r"^web-[a-zA-Z0-9_-]{1,64}$")


class WebAdapter(ConnectionAdapter):
    """Adapter voor chat via het web dashboard.

    Gebruikt de bestaande WebSocketHub voor transport in plaats van
    een externe service. Berichten gaan door de volledige Cortex pipeline.
    """

    def __init__(
        self,
        config: ConnectionConfig,
        bus: MessageBus,
        agent_profile: AgentProfile,
    ) -> None:
        super().__init__(config, bus, agent_profile)
        self._ws_hub: WebSocketHub | None = None
        logger.info("Web adapter '{}' geconfigureerd", self.adapter_id)

    def set_ws_hub(self, hub: WebSocketHub) -> None:
        """Koppel de WebSocket hub (aangeroepen door DashboardServer)."""
        self._ws_hub = hub

    async def start(self) -> None:
        """Start de outbound listener."""
        self.start_outbound_listener()
        logger.info("Web adapter '{}' gestart", self.adapter_id)

    async def stop(self) -> None:
        """Stop de outbound listener."""
        self.stop_outbound_listener()
        logger.info("Web adapter '{}' gestopt", self.adapter_id)

    async def handle_chat_message(
        self,
        client_id: str,
        content: str,
        session_id: str,
    ) -> None:
        """Verwerk een chatbericht van de dashboard WebSocket.

        Valideert input, bouwt een InboundMessage en publiceert naar de bus.
        """
        # Input validatie
        if not content or not content.strip():
            logger.debug("Web chat: leeg bericht genegeerd")
            return

        if len(content) > _MAX_MESSAGE_LENGTH:
            logger.warning(
                "Web chat: bericht te lang ({} chars), afgekapt",
                len(content),
            )
            content = content[:_MAX_MESSAGE_LENGTH]

        if not _SESSION_ID_PATTERN.match(session_id):
            logger.warning("Web chat: ongeldige session_id '{}', genegeerd", session_id[:80])
            return

        # Sanitize content (strip HTML tags)
        content = html.escape(content)

        task = Task(description=content)
        task.context = {
            "web_client_id": client_id,
            "web_session_id": session_id,
        }

        inbound = InboundMessage(
            task=task,
            session_id=session_id,
            source=self.adapter_id,
            reply_to=session_id,
            agent_profile=self.agent_profile,
        )

        logger.info("[{}] Web chat ({}): {}", self.adapter_id, session_id, content[:120])
        await self._bus.publish_inbound(inbound)

    async def send_response(self, message: OutboundMessage) -> None:
        """Stuur een outbound bericht via de WebSocket hub."""
        if not self._ws_hub:
            logger.warning("Web adapter: geen WS hub gekoppeld, bericht verloren")
            return

        # Achtergrondnotificaties overslaan
        if message.notification_type:
            logger.debug("Web adapter: notificatie '{}' overgeslagen", message.notification_type)
            return

        session_id = message.reply_to or message.metadata.get("web_session_id", "")
        if not session_id:
            logger.warning("Web adapter: geen session_id in outbound message")
            return

        self._ws_hub.broadcast(
            "web_chat",
            {
                "session_id": session_id,
                "content": message.content,
                "done": True,
            },
        )
