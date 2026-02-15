"""MCPManager -- beheert meerdere MCP server verbindingen."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger

from cortexbot.mcp.client import MCPClient
from cortexbot.mcp.tools import MCPTool
from cortexbot.mcp.transport import StdioTransport
from cortexbot.tools.base import Tool
from cortexbot.tools.registry import ToolRegistry


class MCPManager:
    """Laadt MCP configuratie en beheert server verbindingen."""

    def __init__(self, config_path: Path) -> None:
        self._config_path = Path(config_path)
        self._clients: dict[str, MCPClient] = {}

    async def initialize(self, registry: ToolRegistry) -> int:
        """Laad config, verbind met servers, en registreer tools. Retourneert aantal tools."""
        if not self._config_path.exists():
            logger.debug("Geen MCP config gevonden op {}", self._config_path)
            return 0

        try:
            data = json.loads(self._config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.error("Fout bij laden MCP config: {}", e)
            return 0

        servers = data.get("servers", [])
        total_tools = 0

        for server_config in servers:
            if not server_config.get("enabled", True):
                continue

            server_id = server_config.get("id", "")
            command = server_config.get("command", "")
            if not server_id or not command:
                logger.warning("MCP server config onvolledig: {}", server_config)
                continue

            args = server_config.get("args", [])
            env = server_config.get("env")
            timeout = float(server_config.get("timeout", 30))

            # Permission level per server (default: READ voor veiligheid)
            perm_str = server_config.get("permission_level", "read")
            try:
                from cortexbot.models.types import PermissionLevel
                server_permission = PermissionLevel(perm_str)
            except ValueError:
                logger.warning("Onbekend permission_level '{}' voor MCP server '{}', fallback naar READ", perm_str, server_id)
                from cortexbot.models.types import PermissionLevel
                server_permission = PermissionLevel.READ

            try:
                transport = StdioTransport(command, args, env=env, timeout=timeout)
                client = MCPClient(server_id, transport)
                await client.connect()
                self._clients[server_id] = client

                # Registreer tools in de ToolRegistry met server-specifieke permissions
                for tool_spec in client.tools:
                    mcp_tool = MCPTool(client, tool_spec, permission_level=server_permission)
                    registry.register(mcp_tool)
                    total_tools += 1

                logger.info(
                    "MCP server '{}' gestart: {} tools",
                    server_id,
                    len(client.tools),
                )
            except Exception as e:
                logger.error("MCP server '{}' kon niet starten: {}", server_id, e)

        return total_tools

    async def shutdown(self) -> None:
        """Sluit alle MCP server verbindingen netjes af."""
        for server_id, client in self._clients.items():
            try:
                await client.close()
                logger.debug("MCP server '{}' gestopt", server_id)
            except Exception as e:
                logger.warning("Fout bij sluiten MCP server '{}': {}", server_id, e)
        self._clients.clear()

    @property
    def connected_servers(self) -> list[str]:
        """Retourneer IDs van verbonden servers."""
        return [sid for sid, client in self._clients.items() if client.is_connected]

    def get_client(self, server_id: str) -> MCPClient | None:
        return self._clients.get(server_id)
