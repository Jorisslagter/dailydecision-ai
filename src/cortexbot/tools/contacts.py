"""ManageContacts tool -- beheer contacten in de CortexBot database."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.store.database import Database
from cortexbot.tools.base import Tool

# Validatie constanten
_DISPLAY_NAME_RE = re.compile(r"^[\w\s\-]{1,50}$")
_VALID_PLATFORMS = {"discord", "cli", "whatsapp", "email"}
_DEFAULT_PROFILE = "guest"


class ManageContacts(Tool):
    name = "manage_contacts"
    description = (
        "Beheer contacten in de CortexBot database. "
        "Acties: list (toon contacten), get (details van 1 contact), "
        "add (nieuw contact), update (wijzig contact), remove (verwijder contact). "
        "Contacten koppelen platform-gebruikers aan agent profiles."
    )
    # Laagste drempel: list/get vereisen WRITE, add/update/remove checken intern
    required_permission = PermissionLevel.WRITE

    def __init__(
        self,
        db: Database,
        config_path: Path,
        on_contacts_changed: Callable[[], None] | None = None,
    ) -> None:
        self._db = db
        self._config_path = Path(config_path)
        self._on_contacts_changed = on_contacts_changed

    # Wordt gezet door Cortex bij tool execution
    active_agent_profile: Any = None

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "list": self._list,
            "get": self._get,
            "add": self._add,
            "update": self._update,
            "remove": self._remove,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return await actions[action](**kwargs)

    # --- Acties ---

    async def _list(self, platform: str = "", agent_profile: str = "", **_: Any) -> str:
        where_parts: list[str] = []
        params: list[str] = []
        if platform:
            where_parts.append("platform = ?")
            params.append(platform)
        if agent_profile:
            where_parts.append("agent_profile = ?")
            params.append(agent_profile)

        where = " AND ".join(where_parts) if where_parts else ""
        contacts = await self._db.query(
            "contacts", where=where, params=tuple(params), order_by="display_name"
        )

        if not contacts:
            return "Geen contacten gevonden."

        lines = []
        for c in contacts:
            # Haal gerelateerd contact naam op
            related_info = ""
            if c.get("related_to_contact_id"):
                related = await self._db.fetch_one(
                    "SELECT display_name FROM contacts WHERE id = ?",
                    (c["related_to_contact_id"],),
                )
                if related:
                    rel_type = c.get("relation_type", "")
                    rel_ctx = c.get("relation_context", "")
                    if rel_type:
                        related_info = f" | {rel_type} van {related['display_name']}"
                        if rel_ctx:
                            related_info += f" ({rel_ctx})"
                    else:
                        related_info = f" | gerelateerd aan {related['display_name']}"
            
            lines.append(
                f"- {c['display_name']}: platform={c['platform']}, "
                f"profile={c['agent_profile']}, platform_id={c['platform_id']}{related_info}"
            )
        return "\n".join(lines)

    async def _get(self, name: str = "", platform_id: str = "", platform: str = "", **_: Any) -> str:
        if name:
            contact = await self._db.fetch_one(
                "SELECT * FROM contacts WHERE display_name = ? COLLATE NOCASE",
                (name,),
            )
        elif platform_id and platform:
            contact = await self._db.fetch_one(
                "SELECT * FROM contacts WHERE platform_id = ? AND platform = ?",
                (platform_id, platform),
            )
        else:
            return "Parameter 'name' of 'platform_id' + 'platform' is vereist."

        if not contact:
            return "Contact niet gevonden."

        return json.dumps(
            {k: v for k, v in dict(contact).items() if k != "id"},
            indent=2,
            ensure_ascii=False,
        )

    async def _add(
        self,
        display_name: str = "",
        platform_id: str = "",
        platform: str = "",
        agent_profile: str = "",
        notes: str = "",
        added_by: str = "",
        relation_to: str = "",
        relation_type: str = "",
        relation_context: str = "",
        **_: Any,
    ) -> str:
        if not display_name or not platform_id or not platform:
            return "Parameters 'display_name', 'platform_id' en 'platform' zijn vereist."

        agent_profile = agent_profile or _DEFAULT_PROFILE

        # Validatie
        if err := self._validate_display_name(display_name):
            return err
        if err := self._validate_platform(platform):
            return err
        if err := self._validate_agent_profile(agent_profile):
            return err

        # Valideer relationele velden
        related_contact_id = None
        if relation_to:
            # Zoek het contact waar dit contact aan gerelateerd moet worden
            related = await self._db.fetch_one(
                "SELECT id FROM contacts WHERE display_name = ? COLLATE NOCASE",
                (relation_to,),
            )
            if not related:
                return f"Gerelateerd contact '{relation_to}' niet gevonden. Maak eerst dat contact aan."
            related_contact_id = related["id"]

            # Valideer relation_type
            valid_types = {"partner", "leverancier", "klant", "familie", "vriend", "collega", "bekende", "overig"}
            if relation_type and relation_type.lower() not in valid_types:
                return f"Ongeldig relation_type '{relation_type}'. Kies uit: {', '.join(sorted(valid_types))}"

        # Permissiecheck: elevated profiles vereisen ADMIN
        if agent_profile != _DEFAULT_PROFILE:
            if not self._has_admin():
                return (
                    f"ADMIN rechten vereist om een contact met profile '{agent_profile}' "
                    f"toe te voegen. Gebruik profile '{_DEFAULT_PROFILE}' of vraag de owner."
                )

        # Uniciteit check
        existing = await self._db.fetch_one(
            "SELECT id FROM contacts WHERE platform_id = ? AND platform = ?",
            (platform_id, platform),
        )
        if existing:
            return (
                f"Contact met platform_id '{platform_id}' op '{platform}' bestaat al. "
                "Gebruik action='update' om te wijzigen."
            )

        contact_id = uuid.uuid4().hex[:12]
        await self._db.insert("contacts", {
            "id": contact_id,
            "platform_id": platform_id,
            "platform": platform,
            "display_name": display_name,
            "agent_profile": agent_profile,
            "notes": notes,
            "added_by": added_by,
            "related_to_contact_id": related_contact_id,
            "relation_type": relation_type.lower() if relation_type else "",
            "relation_context": relation_context,
        })

        self._notify_changed()
        
        # Geef relationele info terug in het antwoord
        relation_info = ""
        if relation_to and relation_type:
            relation_info = f" | Relatie: {relation_type} van {relation_to}"
        elif relation_to:
            relation_info = f" | Gerelateerd aan: {relation_to}"
        
        return f"Contact '{display_name}' aangemaakt met profile '{agent_profile}'.{relation_info}"

    async def _update(
        self,
        name: str = "",
        platform_id: str = "",
        platform: str = "",
        **kwargs: Any,
    ) -> str:
        # Zoek contact
        contact = None
        if name:
            contact = await self._db.fetch_one(
                "SELECT * FROM contacts WHERE display_name = ? COLLATE NOCASE",
                (name,),
            )
        elif platform_id and platform:
            contact = await self._db.fetch_one(
                "SELECT * FROM contacts WHERE platform_id = ? AND platform = ?",
                (platform_id, platform),
            )

        if not contact:
            return "Contact niet gevonden."

        # Verzamel updates
        updates: dict[str, Any] = {}
        if "display_name" in kwargs and kwargs["display_name"] is not None:
            if err := self._validate_display_name(kwargs["display_name"]):
                return err
            updates["display_name"] = kwargs["display_name"]

        if "agent_profile" in kwargs and kwargs["agent_profile"] is not None:
            new_profile = kwargs["agent_profile"]
            if err := self._validate_agent_profile(new_profile):
                return err
            # Upgrade naar hoger profile vereist ADMIN
            if new_profile != contact["agent_profile"] and new_profile != _DEFAULT_PROFILE:
                if not self._has_admin():
                    return (
                        f"ADMIN rechten vereist om agent_profile te wijzigen naar '{new_profile}'."
                    )
            updates["agent_profile"] = new_profile

        if "notes" in kwargs and kwargs["notes"] is not None:
            updates["notes"] = kwargs["notes"]

        if not updates:
            return "Geen velden opgegeven om te wijzigen."

        updates["updated_at"] = "datetime('now')"

        # Bouw UPDATE query
        set_parts = []
        params = []
        for key, val in updates.items():
            if val == "datetime('now')":
                set_parts.append(f"{key} = datetime('now')")
            else:
                set_parts.append(f"{key} = ?")
                params.append(val)
        params.append(contact["id"])

        await self._db.execute(
            f"UPDATE contacts SET {', '.join(set_parts)} WHERE id = ?",
            tuple(params),
        )

        self._notify_changed()
        return f"Contact '{contact['display_name']}' bijgewerkt."

    async def _remove(self, name: str = "", platform_id: str = "", platform: str = "", **_: Any) -> str:
        # ADMIN vereist voor remove
        if not self._has_admin():
            return "ADMIN rechten vereist om contacten te verwijderen."

        contact = None
        if name:
            contact = await self._db.fetch_one(
                "SELECT * FROM contacts WHERE display_name = ? COLLATE NOCASE",
                (name,),
            )
        elif platform_id and platform:
            contact = await self._db.fetch_one(
                "SELECT * FROM contacts WHERE platform_id = ? AND platform = ?",
                (platform_id, platform),
            )

        if not contact:
            return "Contact niet gevonden."

        await self._db.execute("DELETE FROM contacts WHERE id = ?", (contact["id"],))

        self._notify_changed()
        return f"Contact '{contact['display_name']}' verwijderd."

    # --- Validatie ---

    @staticmethod
    def _validate_display_name(name: str) -> str | None:
        if not _DISPLAY_NAME_RE.match(name):
            return (
                f"Ongeldige display_name '{name}'. "
                "Vereist: 1-50 tekens, alleen letters, cijfers, spaties en hyphens."
            )
        return None

    @staticmethod
    def _validate_platform(platform: str) -> str | None:
        if platform not in _VALID_PLATFORMS:
            return f"Ongeldig platform '{platform}'. Kies uit: {', '.join(sorted(_VALID_PLATFORMS))}"
        return None

    def _validate_agent_profile(self, profile: str) -> str | None:
        """Valideer dat het agent profile bestaat in connections.json."""
        if not self._config_path.exists():
            return f"Agent profile '{profile}' kan niet gevalideerd worden: connections.json niet gevonden."
        data = json.loads(self._config_path.read_text(encoding="utf-8"))
        agents = data.get("agents", {})
        if profile not in agents:
            return f"Agent profile '{profile}' bestaat niet. Beschikbaar: {', '.join(sorted(agents.keys()))}"
        return None

    def _has_admin(self) -> bool:
        """Check of de actieve agent ADMIN rechten heeft."""
        if self.active_agent_profile is None:
            return True  # Geen agent context = CLI/owner
        return self.active_agent_profile.permission_level == PermissionLevel.ADMIN

    def _notify_changed(self) -> None:
        if self._on_contacts_changed:
            self._on_contacts_changed()

    # --- Schema ---

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "get", "add", "update", "remove"],
                    "description": "De actie om uit te voeren.",
                },
                "name": {
                    "type": "string",
                    "description": "Display naam van het contact (voor get/update/remove).",
                },
                "display_name": {
                    "type": "string",
                    "description": "Display naam (voor add/update). 1-50 tekens.",
                },
                "platform_id": {
                    "type": "string",
                    "description": "Platform-specifieke user ID (bijv. Discord user ID, e-mailadres).",
                },
                "platform": {
                    "type": "string",
                    "enum": ["discord", "cli", "whatsapp", "email"],
                    "description": "Het platform (discord, cli, whatsapp, email).",
                },
                "agent_profile": {
                    "type": "string",
                    "description": "Naam van het agent profile voor dit contact (voor add/update/list filter).",
                },
                "notes": {
                    "type": "string",
                    "description": "Vrije tekst notities over het contact.",
                },
                "added_by": {
                    "type": "string",
                    "description": "Wie heeft dit contact toegevoegd.",
                },
                "relation_to": {
                    "type": "string",
                    "description": "Naam van het contact waarmee dit contact gerelateerd is (bijv. 'Joris').",
                },
                "relation_type": {
                    "type": "string",
                    "enum": ["partner", "leverancier", "klant", "familie", "vriend", "collega", "bekende", "overig"],
                    "description": "Type relatie: partner, leverancier, klant, familie, vriend, collega, bekende, overig.",
                },
                "relation_context": {
                    "type": "string",
                    "description": "Context van de relatie, bijv. 'voor Stucadoorswerk' of 'van partner'.",
                },
            },
            "required": ["action"],
        }


# --- DOB hashing helpers ---

_DOB_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _hash_dob(dob: str, salt: str | None = None) -> tuple[str, str]:
    """Hash een geboortedatum met SHA-256 + random salt.

    Returns: (hash_hex, salt_hex)
    """
    if salt is None:
        salt = os.urandom(16).hex()
    h = hashlib.sha256(f"{salt}:{dob}".encode()).hexdigest()
    return h, salt


class VerifyContact(Tool):
    """Verifieer een contact op basis van geboortedatum (gehasht opgeslagen).

    Note: required_permission is READ ondanks dat er state wordt bijgewerkt
    (dob_hash, verified, last_verified_at). Dit is acceptabel omdat:
    - De tool geen destructieve acties uitvoert
    - Het een beperkte, niet-gevoelige state update is
    - EXTERNAL agents deze tool nodig hebben in de receptionist flow
    """

    name = "verify_contact"
    description = (
        "Verifieer een contact aan de hand van hun geboortedatum. "
        "Bij een nieuw contact wordt de geboortedatum veilig opgeslagen. "
        "Bij een terugkerend contact wordt de opgegeven datum vergeleken. "
        "Geef platform_id, platform en date_of_birth (YYYY-MM-DD) op."
    )
    required_permission = PermissionLevel.READ

    def __init__(
        self,
        db: Database,
        on_contacts_changed: Callable[[], None] | None = None,
    ) -> None:
        self._db = db
        self._on_contacts_changed = on_contacts_changed

    # Wordt gezet door Cortex bij tool execution
    active_agent_profile: Any = None

    async def execute(
        self,
        platform_id: str = "",
        platform: str = "",
        date_of_birth: str = "",
        **kwargs: Any,
    ) -> str:
        if not platform_id or not platform:
            return "Parameters 'platform_id' en 'platform' zijn vereist."
        if not date_of_birth:
            return "Parameter 'date_of_birth' (YYYY-MM-DD) is vereist."

        # Valideer DOB formaat
        date_of_birth = date_of_birth.strip()
        if not _DOB_RE.match(date_of_birth):
            return "Ongeldige datum. Gebruik het formaat YYYY-MM-DD (bijv. 1990-01-15)."

        # Zoek contact
        contact = await self._db.fetch_one(
            "SELECT * FROM contacts WHERE platform_id = ? AND platform = ?",
            (platform_id, platform),
        )

        if not contact:
            return json.dumps({
                "verified": False,
                "contact_name": None,
                "is_new": True,
                "message": "Contact niet gevonden. Maak eerst een contact aan.",
            }, ensure_ascii=False)

        existing_hash = contact.get("dob_hash")
        contact_name = contact["display_name"]

        if not existing_hash:
            # Eerste keer: sla DOB gehasht op + markeer als geverifieerd
            dob_hash, dob_salt = _hash_dob(date_of_birth)
            await self._db.execute(
                "UPDATE contacts SET dob_hash = ?, dob_salt = ?, verified = 1, "
                "last_verified_at = datetime('now'), updated_at = datetime('now') "
                "WHERE id = ?",
                (dob_hash, dob_salt, contact["id"]),
            )
            if self._on_contacts_changed:
                self._on_contacts_changed()

            logger.info("Contact '{}' geverifieerd (eerste DOB registratie)", contact_name)
            return json.dumps({
                "verified": True,
                "contact_name": contact_name,
                "is_new": True,
                "message": f"Geboortedatum opgeslagen en {contact_name} is geverifieerd.",
            }, ensure_ascii=False)

        # Terugkerend: vergelijk hash
        existing_salt = contact.get("dob_salt", "")
        check_hash, _ = _hash_dob(date_of_birth, salt=existing_salt)

        if check_hash == existing_hash:
            # Match: update verificatie timestamp
            await self._db.execute(
                "UPDATE contacts SET verified = 1, last_verified_at = datetime('now'), "
                "updated_at = datetime('now') WHERE id = ?",
                (contact["id"],),
            )
            if self._on_contacts_changed:
                self._on_contacts_changed()

            logger.info("Contact '{}' succesvol geverifieerd", contact_name)
            return json.dumps({
                "verified": True,
                "contact_name": contact_name,
                "is_new": False,
                "message": f"Verificatie geslaagd. Welkom terug, {contact_name}!",
            }, ensure_ascii=False)

        # Mismatch
        logger.warning("Verificatie mislukt voor contact '{}' (DOB mismatch)", contact_name)
        return json.dumps({
            "verified": False,
            "contact_name": contact_name,
            "is_new": False,
            "message": "De opgegeven geboortedatum komt niet overeen met onze gegevens.",
        }, ensure_ascii=False)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "platform_id": {
                    "type": "string",
                    "description": "Platform-specifieke user ID van het contact.",
                },
                "platform": {
                    "type": "string",
                    "enum": ["discord", "cli", "whatsapp", "email"],
                    "description": "Het platform waarop het contact bekend is.",
                },
                "date_of_birth": {
                    "type": "string",
                    "description": "Geboortedatum in YYYY-MM-DD formaat.",
                },
            },
            "required": ["platform_id", "platform", "date_of_birth"],
        }
