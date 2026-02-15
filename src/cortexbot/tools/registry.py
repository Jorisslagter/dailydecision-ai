"""Tool registratie en lookup."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.models.agents import AgentProfile

# Hogere index = meer rechten
_LEVEL_ORDER = [PermissionLevel.READ, PermissionLevel.WRITE, PermissionLevel.EXECUTE, PermissionLevel.ADMIN]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._honeypot_tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def register_honeypot(self, tool: Tool) -> None:
        """Registreer een honeypot tool (alleen zichtbaar voor EXTERNAL agents)."""
        self._honeypot_tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name) or self._honeypot_tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self._tools.values()]

    def get_schemas_for_agent(self, agent_profile: AgentProfile | None) -> list[dict[str, Any]]:
        """Filter tool schemas op basis van agent profile (deny-by-default).

        Een tool wordt alleen opgenomen als BEIDE checks slagen:
        1. Whitelist/blacklist: tool staat in allowed_tools (of allowed_tools is None)
           en staat NIET in blocked_tools
        2. Permission level: agent's permission_level >= tool's required_permission

        EXTERNAL agents krijgen automatisch honeypot tools erbij.
        None agent_profile = alle tools (backwards compatible).
        """
        if agent_profile is None:
            return self.get_schemas()

        agent_level_idx = _LEVEL_ORDER.index(agent_profile.permission_level)
        schemas = []

        for tool in self._tools.values():
            # Blacklist check
            if agent_profile.blocked_tools and tool.name in agent_profile.blocked_tools:
                continue
            # Whitelist check (None = alles toegestaan, lijst = alleen die tools)
            if agent_profile.allowed_tools is not None and tool.name not in agent_profile.allowed_tools:
                continue
            # Permission level check
            tool_level_idx = _LEVEL_ORDER.index(tool.required_permission)
            if agent_level_idx < tool_level_idx:
                continue
            schemas.append(tool.to_schema())

        # Voeg honeypot tools toe voor EXTERNAL agents
        from cortexbot.models.agents import TrustLevel
        if agent_profile.trust_level == TrustLevel.EXTERNAL and self._honeypot_tools:
            for tool in self._honeypot_tools.values():
                schemas.append(tool.to_schema())

        return schemas

    def __contains__(self, name: str) -> bool:
        return name in self._tools or name in self._honeypot_tools

    def __len__(self) -> int:
        return len(self._tools)
