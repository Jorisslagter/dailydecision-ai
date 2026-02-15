"""Datamodellen voor het mesh netwerk."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class PeerConfig:
    """Configuratie van een bekende peer node."""

    id: str
    tailscale_hostname: str
    api_port: int = 7200


@dataclass
class NodeConfig:
    """Configuratie van deze node."""

    id: str
    name: str
    role: str = "general"  # "general", "worker", "mobile"
    api_port: int = 7200


@dataclass
class NodeCapabilities:
    """Wat een node kan: hardware, tools, services, tags."""

    hardware: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    services: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    platform: str = field(default_factory=lambda: sys.platform)

    def to_dict(self) -> dict:
        return {
            "hardware": self.hardware,
            "tools": self.tools,
            "services": self.services,
            "tags": self.tags,
            "platform": self.platform,
        }

    @classmethod
    def from_dict(cls, data: dict) -> NodeCapabilities:
        return cls(
            hardware=data.get("hardware", []),
            tools=data.get("tools", []),
            services=data.get("services", []),
            tags=data.get("tags", []),
            platform=data.get("platform", sys.platform),
        )


@dataclass
class NodeInfo:
    """Volledige status van een node."""

    id: str
    name: str
    role: str
    status: str = "online"  # "online", "busy", "offline"
    version: str = ""
    uptime_seconds: int = 0
    active_tasks: int = 0
    capabilities: NodeCapabilities = field(default_factory=NodeCapabilities)
    last_seen: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "status": self.status,
            "version": self.version,
            "uptime_seconds": self.uptime_seconds,
            "active_tasks": self.active_tasks,
            "capabilities": self.capabilities.to_dict(),
            "last_seen": self.last_seen.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> NodeInfo:
        caps = data.get("capabilities", {})
        return cls(
            id=data["id"],
            name=data.get("name", data["id"]),
            role=data.get("role", "general"),
            status=data.get("status", "online"),
            version=data.get("version", ""),
            uptime_seconds=data.get("uptime_seconds", 0),
            active_tasks=data.get("active_tasks", 0),
            capabilities=NodeCapabilities.from_dict(caps) if isinstance(caps, dict) else NodeCapabilities(),
            last_seen=datetime.fromisoformat(data["last_seen"]) if "last_seen" in data else datetime.now(),
        )


@dataclass
class MeshConfig:
    """Volledige mesh configuratie uit mesh.json."""

    node: NodeConfig
    peers: list[PeerConfig]
    capabilities: NodeCapabilities

    @classmethod
    def from_dict(cls, data: dict) -> MeshConfig:
        node_data = data.get("node", {})
        node = NodeConfig(
            id=node_data.get("id", "unknown"),
            name=node_data.get("name", "Unknown Node"),
            role=node_data.get("role", "general"),
            api_port=node_data.get("api_port", 7200),
        )
        peers = [
            PeerConfig(
                id=p["id"],
                tailscale_hostname=p["tailscale_hostname"],
                api_port=p.get("api_port", 7200),
            )
            for p in data.get("peers", [])
        ]
        cap_data = data.get("capabilities", {})
        capabilities = NodeCapabilities(
            hardware=cap_data.get("hardware", []),
            services=cap_data.get("services", []),
            tags=cap_data.get("tags", []),
        )
        return cls(node=node, peers=peers, capabilities=capabilities)
