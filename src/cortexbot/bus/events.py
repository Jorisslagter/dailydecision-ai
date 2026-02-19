"""Berichttypen voor de interne message bus."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from cortexbot.models.types import Attachment, Task

if TYPE_CHECKING:
    from cortexbot.models.agents import AgentProfile


@dataclass
class InboundMessage:
    """Binnenkomend bericht van gebruiker naar Cortex."""

    task: Task
    session_id: str = ""
    source: str = ""  # Connection ID ("discord-main", "cli")
    reply_to: str = ""  # Platform-specifieke bestemming (channel ID, DM ID)
    correlation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    source_message_id: str = ""  # Platform-specifiek message ID (voor reply-to)
    agent_profile: AgentProfile | None = None
    bypass_debounce: bool = False  # True = direct doorsturen, geen 1,5s buffer
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class Interrupt:
    """Cross-session notificatie: bericht van andere source terwijl een sessie actief is."""

    content: str
    source: str  # Connection ID
    urgency: str = "normal"  # "low", "normal", "urgent"
    target_agent: str = ""  # Leeg = broadcast, gezet = alleen die agent ontvangt de interrupt
    persist: bool = True  # False = ephemeer, niet opslaan in DB en geen outbound notificatie
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class OutboundMessage:
    """Uitgaand bericht van Cortex naar gebruiker."""

    content: str
    task_id: str = ""
    source: str = ""  # Terug naar welke connection
    reply_to: str = ""  # Platform-specifieke bestemming
    correlation_id: str = ""
    success: bool = True
    notification_type: str = ""  # "", "background_complete", "system_info"
    metadata: dict = field(default_factory=dict)
    source_message_id: str = ""  # Platform-specifiek message ID (voor reply-to)
    attachments: list[Attachment] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
