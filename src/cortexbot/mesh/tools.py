"""Mesh tools voor de LLM agent."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.mesh.registry import NodeRegistry


class QueryNodes(Tool):
    """Vraag de status op van alle bekende nodes in het mesh netwerk."""

    name = "query_nodes"
    description = (
        "Toon alle bekende nodes in het mesh netwerk met hun status, "
        "capabilities en actieve taken. Gebruik dit om te zien welke "
        "nodes online zijn en wat ze kunnen."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, registry: NodeRegistry, local_node_id: str) -> None:
        self._registry = registry
        self._local_node_id = local_node_id

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "status_filter": {
                    "type": "string",
                    "enum": ["all", "online", "offline"],
                    "description": "Filter op status (default: all)",
                },
            },
            "required": [],
        }

    async def execute(self, **kwargs: Any) -> str:
        status_filter = kwargs.get("status_filter", "all")

        nodes = self._registry.list_all()
        if not nodes:
            return "Geen nodes bekend in het mesh netwerk."

        if status_filter == "online":
            nodes = [n for n in nodes if n.status != "offline"]
        elif status_filter == "offline":
            nodes = [n for n in nodes if n.status == "offline"]

        if not nodes:
            return f"Geen nodes met status '{status_filter}'."

        lines: list[str] = [f"Mesh netwerk: {len(nodes)} node(s)\n"]
        for node in sorted(nodes, key=lambda n: n.id):
            is_local = " (this node)" if node.id == self._local_node_id else ""
            status_icon = {"online": "+", "busy": "~", "offline": "-"}.get(node.status, "?")
            lines.append(f"[{status_icon}] {node.name} ({node.id}){is_local}")
            lines.append(f"    Role: {node.role} | Status: {node.status}")
            if node.version:
                lines.append(f"    Version: {node.version}")
            lines.append(f"    Uptime: {node.uptime_seconds}s | Active tasks: {node.active_tasks}")

            caps = node.capabilities
            if caps.hardware:
                lines.append(f"    Hardware: {', '.join(caps.hardware)}")
            if caps.services:
                lines.append(f"    Services: {', '.join(caps.services)}")
            if caps.tags:
                lines.append(f"    Tags: {', '.join(caps.tags)}")
            if caps.tools:
                # Toon max 10 tools, rest als "... en N meer"
                shown = caps.tools[:10]
                extra = len(caps.tools) - len(shown)
                tool_str = ", ".join(shown)
                if extra > 0:
                    tool_str += f" ... en {extra} meer"
                lines.append(f"    Tools: {tool_str}")
            lines.append("")

        return "\n".join(lines)
