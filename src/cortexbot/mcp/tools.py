"""MCPTool -- wrapper die een MCP server tool omzet naar een CortexBot Tool."""

from __future__ import annotations

from typing import Any

from cortexbot.mcp.client import MCPClient
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool


class MCPTool(Tool):
    """Wrapper: vertaalt een MCP server tool naar een CortexBot Tool instantie."""

    def __init__(
        self,
        client: MCPClient,
        tool_spec: dict[str, Any],
        permission_level: PermissionLevel = PermissionLevel.READ,
    ) -> None:
        self._client = client
        self._tool_spec = tool_spec
        self.name = f"mcp_{client.server_id}_{tool_spec['name']}"
        self.description = tool_spec.get("description", f"MCP tool: {tool_spec['name']}")
        self.required_permission = permission_level

    async def execute(self, **kwargs: Any) -> str:
        """Roep de onderliggende MCP tool aan."""
        return await self._client.call_tool(self._tool_spec["name"], kwargs)

    def parameters_schema(self) -> dict[str, Any]:
        """Gebruik het schema van de MCP tool, of een permissieve fallback."""
        input_schema = self._tool_spec.get("inputSchema")
        if input_schema and isinstance(input_schema, dict):
            return input_schema
        # Fallback: accepteer alles
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }
