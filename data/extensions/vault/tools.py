"""Vault tools -- vault_get, vault_set, vault_delete, vault_list."""

from __future__ import annotations

import re
from typing import Any

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

# Module-level backend, gezet door VaultExtension.setup()
_backend = None

# Patronen die erop wijzen dat een key zelf een secret bevat
SENSITIVE_KEY_PATTERNS = [
    re.compile(r"^sk-[a-zA-Z0-9-]{10,}"),      # OpenAI
    re.compile(r"^ghp_[a-zA-Z0-9]{30,}"),      # GitHub PAT
    re.compile(r"^gho_[a-zA-Z0-9]{30,}"),      # GitHub OAuth
    re.compile(r"^glpat-[a-zA-Z0-9]{10,}"),    # GitLab PAT
    re.compile(r"^xox[bpars]-[a-zA-Z0-9-]+"),  # Slack tokens
    re.compile(r"^AKIA[A-Z0-9]{16}"),           # AWS Access Key
    re.compile(r"^[a-f0-9]{40}$"),              # Generic hex secret (40 chars)
]


def _key_looks_sensitive(key: str) -> str | None:
    """Check of een key-naam zelf op een secret lijkt. Retourneert waarschuwing of None."""
    for pattern in SENSITIVE_KEY_PATTERNS:
        if pattern.match(key):
            return (
                f"Waarschuwing: de key-naam '{key[:8]}...' lijkt zelf een secret te zijn. "
                f"Gebruik een beschrijvende naam (bijv. 'github_token') als key."
            )
    return None


class VaultGet(Tool):
    name = "vault_get"
    description = "Haal een secret op uit de vault op basis van key en optionele category."
    required_permission = PermissionLevel.EXECUTE

    async def execute(self, **kwargs: Any) -> str:
        if not _backend:
            return "Error: Vault backend niet geinitialiseerd"
        key = kwargs.get("key", "")
        category = kwargs.get("category", "default")
        if not key:
            return "Error: 'key' is verplicht"
        value = await _backend.get(key, category)
        if value is None:
            return f"Secret '{key}' niet gevonden in category '{category}'"
        return value

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "De naam van het secret"},
                "category": {
                    "type": "string",
                    "description": "Category van het secret (default: 'default')",
                    "default": "default",
                },
            },
            "required": ["key"],
        }


class VaultSet(Tool):
    name = "vault_set"
    description = "Sla een secret op in de vault (nieuw of update bestaand)."
    required_permission = PermissionLevel.EXECUTE

    async def execute(self, **kwargs: Any) -> str:
        if not _backend:
            return "Error: Vault backend niet geinitialiseerd"
        key = kwargs.get("key", "")
        value = kwargs.get("value", "")
        category = kwargs.get("category", "default")
        if not key or not value:
            return "Error: 'key' en 'value' zijn verplicht"

        # Waarschuw als de key-naam zelf op een secret lijkt
        warning = _key_looks_sensitive(key)
        if warning:
            return warning

        await _backend.set(key, value, category)
        return f"Secret '{key}' opgeslagen in category '{category}'"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "De naam van het secret"},
                "value": {"type": "string", "description": "De waarde van het secret"},
                "category": {
                    "type": "string",
                    "description": "Category van het secret (default: 'default')",
                    "default": "default",
                },
            },
            "required": ["key", "value"],
        }


class VaultDelete(Tool):
    name = "vault_delete"
    description = "Verwijder een secret uit de vault."
    required_permission = PermissionLevel.EXECUTE

    async def execute(self, **kwargs: Any) -> str:
        if not _backend:
            return "Error: Vault backend niet geinitialiseerd"
        key = kwargs.get("key", "")
        category = kwargs.get("category", "default")
        if not key:
            return "Error: 'key' is verplicht"
        deleted = await _backend.delete(key, category)
        if deleted:
            return f"Secret '{key}' verwijderd uit category '{category}'"
        return f"Secret '{key}' niet gevonden in category '{category}'"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "De naam van het secret"},
                "category": {
                    "type": "string",
                    "description": "Category van het secret (default: 'default')",
                    "default": "default",
                },
            },
            "required": ["key"],
        }


class VaultList(Tool):
    name = "vault_list"
    description = "Toon alle opgeslagen secret keys per category (nooit de waarden zelf)."
    required_permission = PermissionLevel.READ

    async def execute(self, **kwargs: Any) -> str:
        if not _backend:
            return "Error: Vault backend niet geinitialiseerd"
        category = kwargs.get("category", "")
        keys = await _backend.list_keys(category)
        if not keys:
            cat_info = f" in category '{category}'" if category else ""
            return f"Geen secrets gevonden{cat_info}"
        return "Opgeslagen secrets:\n" + "\n".join(f"  - {k}" for k in sorted(keys))

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Filter op category (leeg = alle categories)",
                    "default": "",
                },
            },
        }
