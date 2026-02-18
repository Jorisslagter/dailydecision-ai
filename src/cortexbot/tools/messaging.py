"""Cross-connection messaging tools."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.bus.events import OutboundMessage
from cortexbot.models.types import Attachment, PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.brain.session_manager import SessionManager
    from cortexbot.bus.queue import MessageBus
    from cortexbot.models.agents import AgentProfile
    from cortexbot.store.database import Database

# Validatie: alleen alfanumeriek, spaties, hyphens (voorkomt SQL injection)
_RECIPIENT_NAME_RE = re.compile(r"^[\w\s\-]{1,50}$")

# Max bericht lengte voor relay (voorkomt misbruik)
_RELAY_MAX_LENGTH = 2000

# SaveMemo limieten
_MEMO_SUBJECT_MAX = 100
_MEMO_BODY_MAX = 2000
_VALID_URGENCIES = {"low", "normal", "high", "urgent"}


class SendMessage(Tool):
    """Stuur een bericht naar een specifieke connectie via de message bus."""

    name = "send_message"
    description = (
        "Stuur een bericht en/of bestand naar een andere connectie (bijv. Discord, WhatsApp). "
        "Geef de connection_id op en content en/of file_path. "
        "Met file_path kun je audio, afbeeldingen of documenten als bijlage meesturen. "
        "Optioneel: reply_to voor een specifiek kanaal of DM, of recipient "
        "voor een contact naam (wordt opgezocht in de database). "
        "Zonder reply_to/recipient wordt automatisch de owner's DM gebruikt."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(
        self,
        bus: MessageBus,
        known_connections: list[str] | None = None,
        db: Database | None = None,
    ) -> None:
        self._bus = bus
        self._db = db
        self._known_connections = known_connections or []
        self._connection_agent_map: dict[str, str] = {}
        self._connection_settings: dict[str, dict[str, Any]] = {}
        # Wordt gezet per request door Cortex._execute_tool_call
        self.active_agent_profile: AgentProfile | None = None

    def update_known_connections(self, connections: list[str]) -> None:
        """Update de lijst van bekende connecties (wordt gezet na startup)."""
        self._known_connections = connections

    def update_connection_agent_map(self, mapping: dict[str, str]) -> None:
        """Update de mapping van connection_id -> agent profile naam."""
        self._connection_agent_map = mapping

    def update_connection_settings(self, settings: dict[str, dict[str, Any]]) -> None:
        """Update de mapping van connection_id -> connection settings."""
        self._connection_settings = settings

    async def execute(
        self,
        connection_id: str = "",
        content: str = "",
        reply_to: str = "",
        recipient: str = "",
        file_path: str = "",
        **kwargs: Any,
    ) -> str:
        if not connection_id:
            return f"Geef een connection_id op. Beschikbaar: {', '.join(self._known_connections) or 'geen'}"
        if not content and not file_path:
            return "Geef een bericht (content) of bestand (file_path) op om te sturen."

        if self._known_connections and connection_id not in self._known_connections:
            return (
                f"Onbekende connectie: {connection_id}. "
                f"Beschikbaar: {', '.join(self._known_connections)}"
            )

        # Contact control: check of de actieve agent de doelagent mag contacteren
        if self.active_agent_profile and self._connection_agent_map:
            target_agent = self._connection_agent_map.get(connection_id)
            if target_agent and self.active_agent_profile.can_contact is not None:
                if target_agent not in self.active_agent_profile.can_contact:
                    return (
                        f"Agent '{self.active_agent_profile.name}' mag agent "
                        f"'{target_agent}' niet contacteren."
                    )

        metadata: dict[str, Any] = {}

        active_source = self.ctx.source if self.ctx else ""
        active_reply_to = self.ctx.reply_to if self.ctx else ""

        # Outbound filter (Fix 2): blokkeer berichten naar ignore/blocked JIDs
        conn_settings = self._connection_settings.get(connection_id, {})
        blocked_set = (
            set(conn_settings.get("ignore_jids", []))
            | set(conn_settings.get("blocked_jids", []))
            | set(conn_settings.get("blocked_group_jids", []))
        )
        if reply_to and blocked_set and reply_to in blocked_set:
            logger.warning("Outbound geblokkeerd: {} staat op blocklist van {}", reply_to, connection_id)
            return f"Kan niet versturen: de ontvanger ({reply_to}) staat op de blocklist."

        # Resolve reply_to via recipient lookup of active context
        if not reply_to and recipient:
            reply_to, metadata, err = await self._resolve_recipient(recipient, connection_id)
            if err:
                return err
        elif not reply_to and connection_id == active_source:
            # Zelfde connectie: gebruik reply_to van het inbound bericht
            reply_to = active_reply_to

        # Post-resolve outbound filter: reply_to kan nu via resolve/fallback gezet zijn
        if reply_to and blocked_set and reply_to in blocked_set:
            logger.warning("Outbound geblokkeerd (post-resolve): {} op blocklist van {}", reply_to, connection_id)
            return f"Kan niet versturen: de ontvanger ({reply_to}) staat op de blocklist."

        # Fallback: gebruik owner_id uit connection settings als DM bestemming
        if not reply_to and not metadata.get("recipient_id"):
            owner_id = conn_settings.get("owner_id")
            if owner_id:
                metadata["recipient_id"] = owner_id

        # Bouw attachment van file_path
        attachments: list[Attachment] = []
        if file_path:
            attachment, err = self._build_attachment(file_path)
            if err:
                return err
            attachments.append(attachment)

        msg = OutboundMessage(
            content=content or "",
            source=connection_id,
            reply_to=reply_to,
            metadata=metadata,
            attachments=attachments,
        )
        await self._bus.publish_outbound(msg)

        parts = [f"Bericht gestuurd naar {connection_id}"]
        if attachments:
            parts.append(f" (met bijlage: {attachments[0].filename})")
        logger.info("Bericht gestuurd naar {}: {}", connection_id, content[:80])
        return "".join(parts) + "."

    @staticmethod
    def _build_attachment(file_path: str) -> tuple[Attachment, str]:
        """Bouw een Attachment van een bestandspad.

        Returns: (attachment, error_message). Bij succes is error_message leeg.
        """
        import base64

        path = Path(file_path)
        if not path.is_file():
            return Attachment(), f"Error: bestand niet gevonden: {file_path}"

        suffix = path.suffix.lower()
        content_type = _ATTACH_MIME_MAP.get(suffix)
        if not content_type:
            return Attachment(), (
                f"Error: niet-ondersteund bestandstype '{suffix}'. "
                f"Ondersteund: {', '.join(sorted(_ATTACH_MIME_MAP))}"
            )

        size = path.stat().st_size
        if size > _ATTACH_MAX_BYTES:
            return Attachment(), (
                f"Error: bestand te groot ({size // 1024}KB, max "
                f"{_ATTACH_MAX_BYTES // 1024 // 1024}MB)."
            )

        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return Attachment(
            filename=path.name,
            content_type=content_type,
            data=data,
            size_bytes=size,
            file_path=str(path),
        ), ""

    async def _resolve_recipient(
        self, recipient: str, connection_id: str
    ) -> tuple[str, dict[str, Any], str]:
        """Zoek een contact op naam en resolve naar platform_id.

        Returns: (reply_to, metadata, error_message)
        """
        # Input validatie
        if not _RECIPIENT_NAME_RE.match(recipient):
            return "", {}, (
                f"Ongeldige recipient naam '{recipient}'. "
                "Alleen letters, cijfers, spaties en hyphens (max 50 tekens)."
            )

        if not self._db:
            return "", {}, "Geen database beschikbaar voor contact lookup."

        # Bepaal platform op basis van connection_id
        platform = self._guess_platform(connection_id)

        # Zoek contact in database (case-insensitive)
        contacts = await self._db.query(
            "contacts",
            where="display_name = ? COLLATE NOCASE AND platform = ?",
            params=(recipient, platform),
        )

        if not contacts:
            return "", {}, (
                f"Contact '{recipient}' niet gevonden op platform '{platform}'. "
                "Voeg het contact eerst toe via manage_contacts."
            )

        if len(contacts) > 1:
            names = ", ".join(c["display_name"] for c in contacts)
            return "", {}, (
                f"Meerdere contacten gevonden voor '{recipient}' op '{platform}': {names}. "
                "Gebruik een exactere naam."
            )

        contact = contacts[0]
        platform_id = contact["platform_id"]
        logger.info(
            "Recipient '{}' resolved naar platform_id={} ({})",
            recipient, platform_id, platform,
        )
        return "", {"recipient_id": platform_id}, ""

    @staticmethod
    def _guess_platform(connection_id: str) -> str:
        """Leid platform af uit connection_id (bijv. 'discord-main' -> 'discord')."""
        if "discord" in connection_id.lower():
            return "discord"
        if "whatsapp" in connection_id.lower():
            return "whatsapp"
        if "cli" in connection_id.lower():
            return "cli"
        return connection_id.split("-")[0] if "-" in connection_id else connection_id

    def parameters_schema(self) -> dict[str, Any]:
        desc = "ID van de doelconnectie"
        if self._known_connections:
            desc += f" (beschikbaar: {', '.join(self._known_connections)})"
        return {
            "type": "object",
            "properties": {
                "connection_id": {
                    "type": "string",
                    "description": desc,
                },
                "content": {
                    "type": "string",
                    "description": "Het bericht om te sturen. Mag leeg zijn als file_path is opgegeven.",
                },
                "reply_to": {
                    "type": "string",
                    "description": "Platform-specifieke bestemming (kanaal ID, DM ID). Laat leeg voor automatische detectie.",
                },
                "recipient": {
                    "type": "string",
                    "description": "Naam van het contact (wordt opgezocht in de database). Gebruik dit als je geen reply_to hebt.",
                },
                "file_path": {
                    "type": "string",
                    "description": (
                        "Absoluut pad naar een bestand om als bijlage mee te sturen. "
                        "Ondersteunde types: audio (mp3, wav, ogg, m4a, flac), "
                        "afbeeldingen (png, jpg, gif, webp), documenten (pdf, txt, json)."
                    ),
                },
                "track_follow_up": {
                    "type": "boolean",
                    "description": (
                        "Volg dit bericht voor follow-up als er geen reactie komt. "
                        "Wordt automatisch geactiveerd voor externe contacten."
                    ),
                },
                "follow_up_hours": {
                    "type": "number",
                    "description": "Wachttijd in uren voordat een follow-up wordt gestuurd (default: 24).",
                },
                "max_follow_ups": {
                    "type": "integer",
                    "description": "Maximum aantal follow-up herinneringen (default: 2).",
                },
                "escalate_to_owner": {
                    "type": "boolean",
                    "description": "Na max follow-ups de eigenaar notificeren (default: false).",
                },
                "follow_up_style": {
                    "type": "string",
                    "enum": ["friendly", "formal", "urgent"],
                    "description": "Toon van de follow-up berichten (default: friendly).",
                },
                "follow_up_instruction": {
                    "type": "string",
                    "description": "Optionele custom instructie voor het follow-up bericht.",
                },
            },
            "required": ["connection_id"],
        }


class SaveMemo(Tool):
    """Sla een memo op voor de eigenaar met persistente tracking."""

    name = "save_memo"
    description = (
        "Sla een memo op voor je eigenaar. Gebruik dit als iemand iets vraagt "
        "dat je niet zelf kunt afhandelen. De memo wordt opgeslagen en je "
        "eigenaar wordt genotificeerd. Geef een duidelijk subject (korte "
        "samenvatting) en een gedetailleerde body."
    )
    required_permission = PermissionLevel.READ

    def __init__(
        self,
        bus: MessageBus,
        db: Database,
        connections_config_path: str,
    ) -> None:
        self._bus = bus
        self._db = db
        self._connections_config_path = connections_config_path
        self.active_agent_profile: AgentProfile | None = None

    def _find_owner_connection(self) -> dict[str, Any] | None:
        """Zoek de primaire owner connectie uit config.

        Prefereert non-CLI connecties zodat notificaties in serve mode
        (zonder CLI adapter) ook aankomen. Retourneert de volledige
        connection config dict, of None.
        """
        config_path = Path(self._connections_config_path)
        if not config_path.exists():
            return None

        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

        owner_agents = {
            name
            for name, agent_data in data.get("agents", {}).items()
            if agent_data.get("trust_level") == "owner"
        }
        if not owner_agents:
            return None

        # Verzamel alle owner connecties, prefereer non-CLI
        fallback: dict[str, Any] | None = None
        for conn in data.get("connections", []):
            if conn.get("enabled", True) and conn.get("agent") in owner_agents:
                if conn.get("adapter_type") != "cli":
                    return conn
                if fallback is None:
                    fallback = conn

        return fallback

    async def execute(
        self,
        subject: str = "",
        body: str = "",
        urgency: str = "normal",
        **kwargs: Any,
    ) -> str:
        if not subject:
            return "Geef een subject (korte samenvatting) op voor de memo."
        if not body:
            return "Geef een body (gedetailleerde beschrijving) op voor de memo."

        # Sanitize
        subject = subject.strip()[:_MEMO_SUBJECT_MAX]
        body = body.strip()[:_MEMO_BODY_MAX]
        if urgency not in _VALID_URGENCIES:
            urgency = "normal"

        # Sender info uit ExecutionContext
        ctx = self.ctx
        source_agent = "onbekend"
        sender_platform_id = ""
        sender_platform = (ctx.source if ctx else "") or "unknown"
        sender_name = "Onbekend"

        if self.active_agent_profile:
            source_agent = self.active_agent_profile.name

        # Contact info uit ExecutionContext
        contact_id = None
        contact = ctx.contact if ctx else None
        unknown_user = ctx.unknown_user if ctx else None
        if contact:
            contact_id = contact.get("id")
            sender_platform_id = contact.get("platform_id", "")
            sender_platform = contact.get("platform", sender_platform)
            sender_name = contact.get("name", "Onbekend")
        elif unknown_user:
            sender_platform_id = unknown_user.get("platform_id", "")
            sender_platform = unknown_user.get("platform", sender_platform)
            sender_name = unknown_user.get("display_name", "Onbekend")

        memo_id = uuid.uuid4().hex[:12]
        await self._db.insert("memos", {
            "id": memo_id,
            "contact_id": contact_id,
            "sender_platform_id": sender_platform_id,
            "sender_platform": sender_platform,
            "sender_name": sender_name,
            "subject": subject,
            "body": body,
            "urgency": urgency,
            "status": "notified",
            "source_channel": sender_platform,
        })

        # Stuur notificatie naar owner
        owner_conn = self._find_owner_connection()
        if owner_conn:
            connection_id = owner_conn["id"]
            settings = owner_conn.get("settings", {})
            urgency_prefix = ""
            if urgency == "urgent":
                urgency_prefix = "[URGENT] "
            elif urgency == "high":
                urgency_prefix = "[BELANGRIJK] "

            notify_content = (
                f"{urgency_prefix}[memo van {sender_name} via {source_agent}] "
                f"{subject}"
            )

            # Gebruik owner_id uit connection settings voor DM delivery
            metadata: dict[str, Any] = {}
            if settings.get("owner_id"):
                metadata["recipient_id"] = settings["owner_id"]

            # Stuur image attachments mee naar owner (bijv. foto's via WhatsApp)
            active_attachments = ctx.attachments if ctx else []
            image_attachments = [
                a for a in active_attachments
                if a.content_type.startswith("image/") and a.data
            ]

            msg = OutboundMessage(
                content=notify_content,
                source=connection_id,
                notification_type="memo",
                metadata=metadata,
                attachments=image_attachments,
            )
            await self._bus.publish_outbound(msg)
            logger.info("Memo opgeslagen en owner genotificeerd: {}", subject[:60])
        else:
            logger.warning("Memo opgeslagen maar geen owner connectie gevonden voor notificatie")

        return "Ik heb het bericht opgeslagen en doorgegeven aan mijn eigenaar."

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": f"Korte samenvatting van het verzoek (max {_MEMO_SUBJECT_MAX} tekens).",
                },
                "body": {
                    "type": "string",
                    "description": f"Gedetailleerde beschrijving van het verzoek (max {_MEMO_BODY_MAX} tekens).",
                },
                "urgency": {
                    "type": "string",
                    "enum": ["low", "normal", "high", "urgent"],
                    "description": "Urgentie van het verzoek. Default: normal.",
                },
            },
            "required": ["subject", "body"],
        }


class RelayToOwner(Tool):
    """Stuur een direct bericht naar de eigenaar.

    Anders dan SaveMemo: geen memo-opslag, geen reminders, geen expiry.
    Het bericht verschijnt als normaal chatbericht bij de owner zodat
    die direct kan reageren.
    """

    name = "relay_to_owner"
    description = (
        "Stuur een vraag of bericht direct door naar je eigenaar. "
        "Gebruik dit als iemand iets vraagt wat je niet zelf kunt beantwoorden. "
        "Het bericht verschijnt als normaal chatbericht zodat de eigenaar kan reageren. "
        "Voor eenrichtingsboodschappen (bv. 'melk is op') gebruik je save_memo."
    )
    required_permission = PermissionLevel.READ

    def __init__(
        self,
        bus: MessageBus,
        connections_config_path: str,
        save_memo: SaveMemo | None = None,
    ) -> None:
        self._bus = bus
        self._connections_config_path = connections_config_path
        self._save_memo = save_memo  # Bewaard voor backward compat, niet meer gebruikt
        self._session_manager: SessionManager | None = None
        self.active_agent_profile: AgentProfile | None = None

    def set_session_manager(self, sm: SessionManager) -> None:
        """Injecteer session manager (beschikbaar na Cortex creatie)."""
        self._session_manager = sm

    async def execute(self, message: str = "", **kwargs: Any) -> str:
        if not message:
            return "Geef een bericht op om door te geven."

        message = message.strip()
        if len(message) > _RELAY_MAX_LENGTH:
            message = message[:_RELAY_MAX_LENGTH] + "..."

        ctx = self.ctx
        source_agent = "onbekend"
        if self.active_agent_profile:
            source_agent = self.active_agent_profile.name

        # Sender context uit ExecutionContext
        sender_name = "Onbekend"
        sender_platform = (ctx.source if ctx else "") or "unknown"
        contact = ctx.contact if ctx else None
        unknown_user = ctx.unknown_user if ctx else None
        if contact:
            sender_name = contact.get("name", "Onbekend")
        elif unknown_user:
            sender_name = unknown_user.get("display_name", "Onbekend")

        owner_conn = self._find_owner_connection()
        if not owner_conn:
            logger.warning("Relay mislukt: geen owner connectie gevonden")
            return (
                "Kon het bericht niet doorsturen: geen eigenaar connectie beschikbaar. "
                "Het bericht is gelogd voor later."
            )

        connection_id = owner_conn["id"]
        settings = owner_conn.get("settings", {})

        relay_content = (
            f"[{sender_name} via {sender_platform}] {message}"
        )

        # Gebruik owner_id uit connection settings voor DM delivery
        metadata: dict[str, Any] = {}
        if settings.get("owner_id"):
            metadata["recipient_id"] = settings["owner_id"]

        # Geen notification_type: verschijnt als normaal bericht
        msg = OutboundMessage(
            content=relay_content,
            source=connection_id,
            metadata=metadata,
        )
        await self._bus.publish_outbound(msg)

        # Injecteer verrijkte relay in owner sessie zodat Cortex context heeft bij antwoord
        if self._session_manager:
            try:
                # Zoek bestaande owner sessie voor correcte reply_to
                existing = await self._session_manager.get_active_session_by_source(connection_id)
                reply_to = existing[1] if existing else ""
                owner_session_id = await self._session_manager.get_or_create(
                    source=connection_id,
                    reply_to=reply_to,
                    user_id=settings.get("owner_id", ""),
                )

                # Bouw verrijkt bericht met reply-instructies en gesprekscontext
                parts = [f"[RELAY van {sender_name} via {sender_platform}]"]

                # Sessie-ID en reply-instructies uit ExecutionContext
                session_id = ctx.session_id if ctx else ""
                ctx_reply_to = ctx.reply_to if ctx else ""
                if session_id:
                    parts.append(f"Bron sessie: {session_id[:12]}")
                if ctx_reply_to and sender_platform:
                    parts.append(
                        f"Antwoord via: send_message("
                        f"connection_id=\"{sender_platform}\", "
                        f"reply_to=\"{ctx_reply_to}\")"
                    )

                # Gesprekscontext uit bron-sessie
                preview = await self._get_session_preview(session_id)
                if preview:
                    parts.append(f"\nGesprekscontext:\n{preview}")

                parts.append(f"\nBericht: {message}")
                enriched_content = "\n".join(parts)

                await self._session_manager.add_message(
                    owner_session_id,
                    role="user",
                    content=enriched_content,
                )
                logger.debug("Verrijkte relay geïnjecteerd in owner sessie {}", owner_session_id)

                # Sla relay metadata op in owner sessie (Fix 3: overleeft compaction)
                from datetime import datetime, timezone
                await self._session_manager.update_metadata(owner_session_id, {
                    "last_relay": {
                        "sender_name": sender_name,
                        "sender_platform": sender_platform,
                        "reply_to": ctx_reply_to,
                        "connection_id": sender_platform,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                })
            except Exception as e:
                logger.warning("Kon relay niet injecteren in owner sessie: {}", e)

        logger.info("Relay naar owner via {}: {}", connection_id, message[:80])
        return "Bericht is doorgegeven aan mijn eigenaar."

    async def _get_session_preview(self, session_id: str) -> str:
        """Haal laatste berichten uit bron-sessie als context-preview.

        Returns geformatteerde preview string, of lege string bij falen.
        Individuele berichten worden op 500 tekens afgekapt, totaal op 2000.
        """
        if not self._session_manager or not session_id:
            return ""

        try:
            messages, _ = await self._session_manager.get_context(
                session_id, max_tokens=1000,
            )
        except Exception as e:
            logger.warning("Kon sessie-preview niet ophalen: {}", e)
            return ""

        if not messages:
            return ""

        # Neem laatste 5 user/assistant berichten (skip tool/system)
        preview_msgs = [
            m for m in messages
            if m.get("role") in ("user", "assistant")
        ][-5:]

        if not preview_msgs:
            return ""

        lines: list[str] = []
        total_len = 0
        for m in preview_msgs:
            role = "Gebruiker" if m["role"] == "user" else "Cortex"
            content = (m.get("content") or "")[:500]
            line = f"  {role}: {content}"
            if total_len + len(line) > 2000:
                break
            lines.append(line)
            total_len += len(line)

        return "\n".join(lines)

    def _find_owner_connection(self) -> dict[str, Any] | None:
        """Zoek de primaire owner connectie uit config.

        Prefereert non-CLI connecties zodat notificaties in serve mode
        ook aankomen.
        """
        config_path = Path(self._connections_config_path)
        if not config_path.exists():
            return None
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

        owner_agents = {
            name
            for name, agent_data in data.get("agents", {}).items()
            if agent_data.get("trust_level") == "owner"
        }
        if not owner_agents:
            return None

        fallback: dict[str, Any] | None = None
        for conn in data.get("connections", []):
            if conn.get("enabled", True) and conn.get("agent") in owner_agents:
                if conn.get("adapter_type") != "cli":
                    return conn
                if fallback is None:
                    fallback = conn
        return fallback

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "Het bericht om door te geven aan de eigenaar.",
                },
            },
            "required": ["message"],
        }


# -- Bestandsgrootte limiet voor attach_file (5MB)
_ATTACH_MAX_BYTES = 5 * 1024 * 1024

# Toegestane MIME types
_ATTACH_MIME_MAP: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".json": "application/json",
}


class AttachFile(Tool):
    """Voeg een bestand toe als bijlage aan het antwoord (audio, afbeelding, etc.)."""

    name = "attach_file"
    description = (
        "Voeg een bestand van disk toe als bijlage aan je antwoord. "
        "Hiermee kun je audio, afbeeldingen of andere bestanden meesturen. "
        "Het bestand wordt als spraakbericht/bijlage naar de gebruiker gestuurd."
    )
    required_permission = PermissionLevel.READ

    # Wordt gezet door cortex.py voor elke taak
    active_task: Any = None

    async def execute(self, file_path: str = "", **kwargs: Any) -> str:
        if not file_path:
            return "Error: file_path is vereist."

        path = Path(file_path)
        if not path.is_file():
            return f"Error: bestand niet gevonden: {file_path}"

        suffix = path.suffix.lower()
        content_type = _ATTACH_MIME_MAP.get(suffix)
        if not content_type:
            return (
                f"Error: niet-ondersteund bestandstype '{suffix}'. "
                f"Ondersteund: {', '.join(sorted(_ATTACH_MIME_MAP))}"
            )

        size = path.stat().st_size
        if size > _ATTACH_MAX_BYTES:
            return f"Error: bestand te groot ({size // 1024}KB, max {_ATTACH_MAX_BYTES // 1024 // 1024}MB)."

        import base64
        data = base64.b64encode(path.read_bytes()).decode("ascii")

        attachment = Attachment(
            filename=path.name,
            content_type=content_type,
            data=data,
            size_bytes=size,
            file_path=str(path),
        )

        # Sla op in task context zodat cortex.py het meestuurt
        if self.active_task is not None:
            attachments = self.active_task.context.setdefault("_response_attachments", [])
            attachments.append(attachment)
            logger.info("Attachment toegevoegd: {} ({})", path.name, content_type)
            return f"Bijlage '{path.name}' ({size // 1024}KB, {content_type}) wordt meegestuurd met het antwoord."

        return "Waarschuwing: geen actieve task context, bijlage kan niet worden meegestuurd."

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": (
                        "Absoluut pad naar het bestand om bij te voegen. "
                        "Ondersteunde types: audio (mp3, wav, ogg, m4a, flac), "
                        "afbeeldingen (png, jpg, gif, webp), documenten (pdf, txt, json)."
                    ),
                },
            },
            "required": ["file_path"],
        }
