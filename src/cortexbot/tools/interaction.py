"""Interaction tools: ask_user, notify_user en respond_to_user."""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger

from cortexbot.bus.events import OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool


class AskUser(Tool):
    name = "ask_user"
    description = (
        "Stel een vraag aan de gebruiker en wacht op antwoord. "
        "Gebruik dit wanneer je input of verduidelijking nodig hebt "
        "voordat je verder gaat met een taak."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, bus: MessageBus) -> None:
        self._bus = bus
        # Wordt gezet door Cortex via handle_message context
        self.active_source: str = ""
        self.active_reply_to: str = ""

    async def execute(
        self,
        question: str = "",
        choices: list[str] | None = None,
        timeout: int = 120,
        **kwargs: Any,
    ) -> str:
        if not question:
            return "Error: question is vereist"

        timeout = min(max(timeout, 10), 300)  # 10s - 5min

        # Registreer reply waiter
        correlation_id, future = self._bus.register_reply_waiter()

        metadata: dict[str, Any] = {"ask_user": True, "timeout": timeout}
        if choices:
            metadata["choices"] = choices

        # Stuur vraag naar gebruiker via outbound message
        await self._bus.publish_outbound(OutboundMessage(
            content=question,
            source=self.active_source,
            reply_to=self.active_reply_to,
            correlation_id=correlation_id,
            metadata=metadata,
        ))

        # Wacht op antwoord met timeout
        try:
            reply = await asyncio.wait_for(future, timeout=timeout)
            return reply
        except asyncio.TimeoutError:
            self._bus.cancel_reply_waiter(correlation_id)
            return f"Geen antwoord ontvangen binnen {timeout} seconden."
        except asyncio.CancelledError:
            self._bus.cancel_reply_waiter(correlation_id)
            return "Vraag geannuleerd."

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "De vraag die aan de gebruiker gesteld wordt",
                },
                "choices": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optionele keuzelijst. Indien opgegeven krijgt de gebruiker een selectiemenu.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconden (default 120, max 300)",
                },
            },
            "required": ["question"],
        }


class NotifyUser(Tool):
    """Stuur een tussentijds bericht naar de gebruiker zonder op antwoord te wachten."""

    name = "notify_user"
    description = (
        "Stuur een kort tussentijds bericht naar de gebruiker. "
        "Gebruik dit bij langere taken om te laten weten wat je aan het doen bent. "
        "Dit is puur informatief en blokkeert niet -- ga direct door met je volgende stap."
    )
    required_permission = PermissionLevel.READ

    _MAX_MESSAGE_LENGTH = 500

    def __init__(self, bus: MessageBus) -> None:
        self._bus = bus
        self.active_source: str = ""
        self.active_reply_to: str = ""

    async def execute(self, message: str = "", **kwargs: Any) -> str:
        if not message:
            return "Error: message is vereist"

        if len(message) > self._MAX_MESSAGE_LENGTH:
            message = message[: self._MAX_MESSAGE_LENGTH]

        try:
            await self._bus.publish_outbound(OutboundMessage(
                content=message,
                source=self.active_source,
                reply_to=self.active_reply_to,
                notification_type="progress",
            ))
        except Exception as e:
            logger.warning("notify_user mislukt: {}", e)

        return "ok"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "Het bericht om naar de gebruiker te sturen (max 500 tekens)",
                },
            },
            "required": ["message"],
        }


class RespondToUser(Tool):
    """Stuur het eindantwoord naar de gebruiker. Stopt de agent loop."""

    name = "respond_to_user"
    description = (
        "Stuur je eindantwoord naar de gebruiker. "
        "Gebruik dit ALTIJD als laatste stap om je antwoord te geven. "
        "Na deze tool call stopt de verwerking."
    )
    required_permission = PermissionLevel.READ

    async def execute(self, message: str = "", **kwargs: Any) -> str:
        if not message:
            return "Error: message is vereist"
        # De daadwerkelijke response wordt afgehandeld door de agent loop.
        # Deze tool is een signaal om te stoppen.
        return "ok"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "Je volledige eindantwoord aan de gebruiker",
                },
            },
            "required": ["message"],
        }
