"""MentionResolver -- resolvet @type:value patronen in berichten."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.models.types import ResolvedMention
from cortexbot.store.database import Database

if TYPE_CHECKING:
    from cortexbot.brain.hippocampus import Hippocampus

# Strikte regex: alleen alfanumeriek, underscores en hyphens (geen speciale tekens)
_MENTION_RE = re.compile(r"@(contact:role|contact|agent|memory):([a-zA-Z0-9_-]{1,60})")


class MentionResolver:
    """Resolvet @mentions in berichten tegen de database en configuratie.

    Ondersteunde patronen:
    - @contact:<naam>        -> Contact info + agent profile
    - @contact:role:<profile> -> Alle contacten met dat profile
    - @agent:<naam>          -> Agent profile details
    - @memory:<id>           -> Memory content uit hippocampus
    """

    def __init__(
        self,
        db: Database,
        config_path: Path,
        hippocampus: Hippocampus | None = None,
    ) -> None:
        self._db = db
        self._config_path = Path(config_path)
        self._hippocampus = hippocampus

    async def resolve(self, text: str) -> tuple[str, list[ResolvedMention]]:
        """Parset en resolvet @mentions in de tekst.

        Returns:
            Tuple van (originele tekst, lijst van resolved mentions).
        """
        mentions: list[ResolvedMention] = []
        seen: set[str] = set()

        for match in _MENTION_RE.finditer(text):
            raw = match.group(0)
            if raw in seen:
                continue
            seen.add(raw)

            mention_type = match.group(1)
            key = match.group(2)

            try:
                if mention_type == "contact":
                    mention = await self._resolve_contact(raw, key)
                elif mention_type == "contact:role":
                    mention = await self._resolve_contact_role(raw, key)
                elif mention_type == "agent":
                    mention = self._resolve_agent(raw, key)
                elif mention_type == "memory":
                    mention = await self._resolve_memory(raw, key)
                else:
                    continue

                mentions.append(mention)
            except Exception as e:
                logger.warning("Mention resolve fout voor {}: {}", raw, e)
                mentions.append(ResolvedMention(
                    raw=raw,
                    mention_type=mention_type,
                    key=key,
                    resolved=f"Fout bij resolven: {e}",
                    metadata={"status": "error"},
                ))

        return text, mentions

    async def _resolve_contact(self, raw: str, key: str) -> ResolvedMention:
        """Resolve een @contact:<naam> mention."""
        contact = await self._db.fetch_one(
            "SELECT * FROM contacts WHERE display_name = ? COLLATE NOCASE",
            (key,),
        )
        if not contact:
            return ResolvedMention(
                raw=raw,
                mention_type="contact",
                key=key,
                resolved=f"Contact '{key}' niet gevonden",
                metadata={"status": "not_found"},
            )

        resolved = (
            f"{contact['display_name']} ({contact['agent_profile']}, {contact['platform']})"
        )
        return ResolvedMention(
            raw=raw,
            mention_type="contact",
            key=key,
            resolved=resolved,
            metadata={
                "status": "found",
                "platform_id": contact["platform_id"],
                "platform": contact["platform"],
                "agent_profile": contact["agent_profile"],
                "notes": contact.get("notes", ""),
            },
        )

    async def _resolve_contact_role(self, raw: str, key: str) -> ResolvedMention:
        """Resolve een @contact:role:<profile> mention."""
        contacts = await self._db.query(
            "contacts",
            where="agent_profile = ?",
            params=(key,),
            order_by="display_name",
        )
        if not contacts:
            return ResolvedMention(
                raw=raw,
                mention_type="contact:role",
                key=key,
                resolved=f"Geen contacten met profile '{key}'",
                metadata={"status": "not_found"},
            )

        names = [c["display_name"] for c in contacts]
        resolved = f"{len(contacts)} contact(en) met profile '{key}': {', '.join(names)}"
        return ResolvedMention(
            raw=raw,
            mention_type="contact:role",
            key=key,
            resolved=resolved,
            metadata={"status": "found", "count": len(contacts), "names": names},
        )

    def _resolve_agent(self, raw: str, key: str) -> ResolvedMention:
        """Resolve een @agent:<naam> mention."""
        if not self._config_path.exists():
            return ResolvedMention(
                raw=raw,
                mention_type="agent",
                key=key,
                resolved=f"Agent '{key}' niet gevonden (geen configuratie)",
                metadata={"status": "not_found"},
            )

        data = json.loads(self._config_path.read_text(encoding="utf-8"))
        agents = data.get("agents", {})

        if key not in agents:
            return ResolvedMention(
                raw=raw,
                mention_type="agent",
                key=key,
                resolved=f"Agent profile '{key}' niet gevonden",
                metadata={"status": "not_found"},
            )

        profile = agents[key]
        resolved = (
            f"Agent '{key}': trust={profile.get('trust_level', '?')}, "
            f"permission={profile.get('permission_level', '?')}"
        )
        return ResolvedMention(
            raw=raw,
            mention_type="agent",
            key=key,
            resolved=resolved,
            metadata={"status": "found", **profile},
        )

    async def _resolve_memory(self, raw: str, key: str) -> ResolvedMention:
        """Resolve een @memory:<id> mention."""
        if not self._hippocampus:
            return ResolvedMention(
                raw=raw,
                mention_type="memory",
                key=key,
                resolved=f"Memory systeem niet beschikbaar",
                metadata={"status": "unavailable"},
            )

        # Zoek memory op ID
        memory = await self._db.fetch_one(
            "SELECT * FROM memories WHERE id = ?", (key,),
        )
        if not memory:
            return ResolvedMention(
                raw=raw,
                mention_type="memory",
                key=key,
                resolved=f"Memory '{key}' niet gevonden",
                metadata={"status": "not_found"},
            )

        content_preview = memory["content"][:200]
        resolved = f"Memory [{memory['layer']}]: {content_preview}"
        return ResolvedMention(
            raw=raw,
            mention_type="memory",
            key=key,
            resolved=resolved,
            metadata={
                "status": "found",
                "layer": memory["layer"],
                "importance": memory["importance"],
                "content": memory["content"],
            },
        )
