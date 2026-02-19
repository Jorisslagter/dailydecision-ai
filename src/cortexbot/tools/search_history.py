"""SearchHistory tool -- semantisch doorzoeken van alle eerdere conversaties."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.models.context import get_current_context
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.brain.hippocampus import Hippocampus

_MAX_QUERY_LENGTH = 300
_MAX_SNIPPET_LENGTH = 400
_DEFAULT_LIMIT = 5
_MAX_LIMIT = 15

# Dagen van de week (NL)
_DAGEN = ["ma", "di", "wo", "do", "vr", "za", "zo"]


def _format_timestamp(created_at: str) -> str:
    """Converteer ISO timestamp naar leesbaar label zoals 'ma 10 feb 14:23'."""
    try:
        dt = datetime.fromisoformat(created_at)
        maanden = ["jan", "feb", "mrt", "apr", "mei", "jun", "jul", "aug", "sep", "okt", "nov", "dec"]
        dag = _DAGEN[dt.weekday()]
        return f"{dag} {dt.day} {maanden[dt.month - 1]} {dt.strftime('%H:%M')}"
    except (ValueError, TypeError):
        return created_at


class SearchHistory(Tool):
    """Doorzoek alle eerdere conversaties semantisch via vector similarity."""

    name = "search_history"
    description = (
        "Doorzoek alle eerdere gesprekken (inclusief andere sessies en kanalen) "
        "semantisch op een onderwerp. Gebruik dit als je wilt weten wat er eerder "
        "besproken is over een specifiek onderwerp, project of persoon."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, hippocampus: Hippocampus) -> None:
        self._hippocampus = hippocampus

    async def execute(self, query: str = "", limit: int = _DEFAULT_LIMIT, **_: Any) -> str:
        if not query or not query.strip():
            return "Parameter 'query' is vereist."

        query = query.strip()[:_MAX_QUERY_LENGTH]
        limit = max(1, min(int(limit), _MAX_LIMIT))

        # Haal huidige sessie op voor auto-exclude
        exclude_session_id: str | None = None
        ctx = get_current_context()
        if ctx and ctx.session_id:
            exclude_session_id = ctx.session_id

        logger.debug("search_history: query='{}', limit={}, exclude={}", query, limit, exclude_session_id)

        hits = await self._hippocampus.search_history(
            query=query,
            limit=limit,
            exclude_session_id=exclude_session_id,
        )

        if not hits:
            return f"Geen eerdere gesprekken gevonden over '{query}'."

        lines = [f'<zoekresultaten query="{query}">']
        for hit in hits:
            role = hit["role"]
            ts = _format_timestamp(hit.get("created_at", ""))
            snippet = hit["content"][:_MAX_SNIPPET_LENGTH]
            if len(hit["content"]) > _MAX_SNIPPET_LENGTH:
                snippet += "..."
            lines.append(f'  <bericht rol="{role}" tijdstip="{ts}">{snippet}</bericht>')
        lines.append("</zoekresultaten>")

        return "\n".join(lines)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Het onderwerp of de zoekopdracht om in eerdere gesprekken te zoeken.",
                },
                "limit": {
                    "type": "integer",
                    "description": f"Max aantal resultaten (default {_DEFAULT_LIMIT}, max {_MAX_LIMIT}).",
                },
            },
            "required": ["query"],
        }
