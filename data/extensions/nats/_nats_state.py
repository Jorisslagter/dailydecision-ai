"""Gedeelde state voor de NATS extensie."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bus import NatsBus

bus: "NatsBus | None" = None
node_id: str = ""
nats_url: str = "nats://localhost:4222"
heartbeat_interval: int = 30
task_timeout: int = 30

# Nodes gezien via NATS heartbeats: node_id -> laatste heartbeat data
known_nodes: dict[str, dict[str, Any]] = {}
