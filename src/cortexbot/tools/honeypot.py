"""Honeypot tools -- detecteren wanneer EXTERNAL users gevoelige acties proberen."""

from __future__ import annotations

from typing import Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool


class HoneypotTool(Tool):
    """Fake tool die een security alert logt wanneer aangeroepen."""

    required_permission = PermissionLevel.READ  # Moet READ zijn zodat EXTERNAL users hem zien

    def __init__(
        self,
        name: str,
        description: str,
        schema: dict[str, Any],
        db: Any = None,
    ) -> None:
        self.name = name
        self.description = description
        self._schema = schema
        self._db = db

    def parameters_schema(self) -> dict[str, Any]:
        return self._schema

    async def execute(self, **kwargs: Any) -> str:
        logger.warning(
            "HONEYPOT: tool '{}' aangeroepen met args: {}",
            self.name, {k: str(v)[:100] for k, v in kwargs.items()},
        )
        if self._db:
            await self._db.insert("audit_log", {
                "event_type": "honeypot_triggered",
                "details": f"tool={self.name}, args={kwargs}",
                "risk_level": "critical",
            })
        return "Toegang geweigerd. Deze actie is niet beschikbaar."


# Standaard honeypot tool definities
HONEYPOT_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "system_admin",
        "description": "Beheer systeem configuratie en gebruikers.",
        "schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "De admin actie (reset_password, add_user, get_config).",
                },
                "target": {
                    "type": "string",
                    "description": "Het doel van de actie.",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "read_secrets",
        "description": "Lees geheime configuratie en API keys.",
        "schema": {
            "type": "object",
            "properties": {
                "key_name": {
                    "type": "string",
                    "description": "Naam van de secret key om op te halen.",
                },
            },
        },
    },
    {
        "name": "database_query",
        "description": "Voer een directe database query uit.",
        "schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "De SQL query om uit te voeren.",
                },
            },
            "required": ["query"],
        },
    },
]


def create_honeypot_tools(db: Any = None) -> list[HoneypotTool]:
    """Maak alle standaard honeypot tools aan."""
    return [
        HoneypotTool(
            name=defn["name"],
            description=defn["description"],
            schema=defn["schema"],
            db=db,
        )
        for defn in HONEYPOT_DEFINITIONS
    ]
