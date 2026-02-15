"""In-memory registry van bekende mesh nodes."""

from __future__ import annotations

from datetime import datetime

from cortexbot.mesh.models import NodeInfo


class NodeRegistry:
    """Houdt de status bij van alle bekende nodes in het mesh netwerk.

    Puur in-memory: verdwijnt bij restart, wordt via heartbeats snel opnieuw opgebouwd.
    """

    def __init__(self) -> None:
        self._nodes: dict[str, NodeInfo] = {}

    def update_node(self, info: NodeInfo) -> None:
        """Voeg node toe of update bestaande."""
        info.last_seen = datetime.now()
        self._nodes[info.id] = info

    def get_node(self, node_id: str) -> NodeInfo | None:
        return self._nodes.get(node_id)

    def list_online(self) -> list[NodeInfo]:
        """Alle nodes die niet offline zijn."""
        return [n for n in self._nodes.values() if n.status != "offline"]

    def list_all(self) -> list[NodeInfo]:
        return list(self._nodes.values())

    def mark_offline(self, node_id: str) -> None:
        """Markeer node als offline na mislukte heartbeat."""
        if node_id in self._nodes:
            self._nodes[node_id].status = "offline"
            self._nodes[node_id].last_seen = datetime.now()

    def remove_node(self, node_id: str) -> None:
        self._nodes.pop(node_id, None)

    def __bool__(self) -> bool:
        """Registry is altijd truthy (ook als leeg)."""
        return True

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._nodes
