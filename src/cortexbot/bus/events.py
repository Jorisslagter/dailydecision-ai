"""Berichttypen voor de interne message bus."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from cortexbot.models.types import Task


@dataclass
class InboundMessage:
    """Binnenkomend bericht van gebruiker naar Cortex."""
    task: Task
    session_id: str = ""
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class OutboundMessage:
    """Uitgaand bericht van Cortex naar gebruiker."""
    content: str
    task_id: str = ""
    success: bool = True
    metadata: dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
