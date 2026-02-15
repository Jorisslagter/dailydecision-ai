"""ManageMemory tool -- laat de LLM bewust geheugen opslaan, zoeken en beheren."""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

from cortexbot.brain.hippocampus import Hippocampus
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

_MAX_CONTENT_LENGTH = 2000
_MAX_QUERY_LENGTH = 200
_MAX_TAG_LENGTH = 50
_MAX_TAGS = 10


def _sanitize_text(text: str, max_length: int) -> str:
    """Strip en limiteer tekstlengte."""
    return text.strip()[:max_length]


class ManageMemory(Tool):
    """Beheer het geheugen: sla informatie op, zoek, bekijk en verwijder herinneringen."""

    name = "manage_memory"
    description = (
        "Beheer het geheugen van de bot. "
        "Acties: store (sla informatie op), recall (zoek herinneringen), "
        "list (toon recente herinneringen), forget (verwijder een herinnering), "
        "stats (geheugen statistieken)."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(self, hippocampus: Hippocampus) -> None:
        self._hippocampus = hippocampus

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "store": self._store,
            "recall": self._recall,
            "list": self._list,
            "forget": self._forget,
            "stats": self._stats,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return await actions[action](**kwargs)

    async def _store(
        self,
        content: str = "",
        layer: str = "long_term",
        importance: float = 0.7,
        category: str = "",
        tags: list[str] | None = None,
        **_: Any,
    ) -> str:
        if not content:
            return "Parameter 'content' is vereist."

        content = _sanitize_text(content, _MAX_CONTENT_LENGTH)
        if not content:
            return "Content mag niet leeg zijn na opschoning."

        # Clamp importance
        importance = max(0.0, min(1.0, float(importance)))

        # Valideer layer
        if layer not in ("short_term", "long_term"):
            layer = "long_term"

        # Bouw metadata
        metadata: dict[str, Any] = {"source": "user_request"}
        if category:
            metadata["category"] = _sanitize_text(category, _MAX_TAG_LENGTH)
        if tags:
            metadata["tags"] = [
                _sanitize_text(t, _MAX_TAG_LENGTH) for t in tags[:_MAX_TAGS]
            ]

        if layer == "short_term":
            memory_id = await self._hippocampus.store_short_term(
                content=content, importance=importance, metadata=metadata
            )
        else:
            memory_id = await self._hippocampus.store_long_term(
                content=content, importance=importance, metadata=metadata
            )

        logger.info("Memory opgeslagen via tool: {} (layer={})", memory_id, layer)
        return f"Opgeslagen in {layer} geheugen (id: {memory_id})."

    async def _recall(
        self,
        query: str = "",
        limit: int = 5,
        **_: Any,
    ) -> str:
        if not query:
            return "Parameter 'query' is vereist."

        query = _sanitize_text(query, _MAX_QUERY_LENGTH)
        limit = max(1, min(limit, 20))

        memories = await self._hippocampus.recall(query, limit=limit)
        if not memories:
            return f"Geen herinneringen gevonden voor '{query}'."

        results = []
        for m in memories:
            entry: dict[str, Any] = {
                "id": m.id,
                "content": m.content,
                "layer": m.layer,
                "importance": m.importance,
            }
            if m.metadata:
                entry["metadata"] = m.metadata
            results.append(entry)

        return json.dumps(results, indent=2, ensure_ascii=False)

    async def _list(self, limit: int = 10, **_: Any) -> str:
        limit = max(1, min(limit, 25))

        memories = await self._hippocampus.get_recent(limit=limit)
        if not memories:
            return "Geen herinneringen opgeslagen."

        lines = []
        for m in memories:
            lines.append(
                f"- [{m.id}] ({m.layer}, belang: {m.importance}) {m.content[:80]}"
            )
        return "\n".join(lines)

    async def _forget(self, memory_id: str = "", **_: Any) -> str:
        if not memory_id:
            return "Parameter 'memory_id' is vereist."

        memory_id = memory_id.strip()
        deleted = await self._hippocampus.delete(memory_id)
        if not deleted:
            return f"Memory '{memory_id}' niet gevonden."
        return f"Memory '{memory_id}' verwijderd."

    async def _stats(self, **_: Any) -> str:
        stats = await self._hippocampus.get_stats()
        return (
            f"Geheugen statistieken:\n"
            f"  Working memory: {stats['working']} items\n"
            f"  Short-term: {stats['short_term']} herinneringen\n"
            f"  Long-term: {stats['long_term']} herinneringen\n"
            f"  Totaal: {stats['total']}"
        )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["store", "recall", "list", "forget", "stats"],
                    "description": "De actie om uit te voeren.",
                },
                "content": {
                    "type": "string",
                    "description": "De informatie om op te slaan (voor store actie).",
                },
                "layer": {
                    "type": "string",
                    "enum": ["short_term", "long_term"],
                    "description": "Geheugenlaag: short_term (tijdelijk, 24h) of long_term (permanent). Default: long_term.",
                },
                "importance": {
                    "type": "number",
                    "description": "Belang van de herinnering, 0.0-1.0. Default: 0.7.",
                },
                "category": {
                    "type": "string",
                    "description": "Categorie (bijv. 'preference', 'fact', 'instruction'). Optioneel.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tags voor de herinnering. Optioneel.",
                },
                "query": {
                    "type": "string",
                    "description": "Zoekterm voor recall actie.",
                },
                "memory_id": {
                    "type": "string",
                    "description": "ID van de herinnering (voor forget actie).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max aantal resultaten (default 5 voor recall, 10 voor list).",
                },
            },
            "required": ["action"],
        }
