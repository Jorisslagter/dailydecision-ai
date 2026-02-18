"""Discord connection adapter via discord.py."""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Any, Callable

import discord
from loguru import logger

from cortexbot.bus.events import InboundMessage
from cortexbot.connections.base import ConnectionAdapter
from cortexbot.models.agents import ConnectionScope
from cortexbot.models.types import Attachment, Task

if TYPE_CHECKING:
    from cortexbot.bus.events import OutboundMessage
    from cortexbot.bus.queue import MessageBus
    from cortexbot.models.agents import AgentProfile, ConnectionConfig
    from cortexbot.security.rate_limiter import ConnectionRateLimiter


# Discord berichten zijn max 2000 tekens
_DISCORD_MAX_LENGTH = 2000


class DiscordAdapter(ConnectionAdapter):
    """Discord adapter die discord.py gebruikt voor bot-interactie.

    Kenmerken:
    - Vertaalt Discord messages naar InboundMessage
    - Stuurt OutboundMessage terug naar het juiste kanaal
    - Scope-filtering: DM, channel, mention, all (configureerbaar)
    - 2000-char chunking met rate-limit handling
    """

    def __init__(
        self,
        config: ConnectionConfig,
        bus: MessageBus,
        agent_profile: AgentProfile,
    ) -> None:
        super().__init__(config, bus, agent_profile)

        # Lees bot token: eerst os.environ, dan dotenv als fallback
        credential_key = config.settings.get("credential_key", "CORTEX_DISCORD_BOT_TOKEN")
        self._token = os.environ.get(credential_key, "")
        if not self._token:
            from dotenv import dotenv_values
            env_values = dotenv_values(".env")
            self._token = env_values.get(credential_key, "")

        intents = discord.Intents.default()
        intents.message_content = True
        self._client = discord.Client(intents=intents)
        self._scope = config.scope
        self._ready = asyncio.Event()
        self._typing_tasks: dict[str, asyncio.Task[None]] = {}

        # Agent profile resolver: naam -> AgentProfile
        self.agent_resolver: Callable[[str], AgentProfile | None] | None = None

        # Rate limiter: wordt extern gezet door ConnectionManager
        self.rate_limiter: ConnectionRateLimiter | None = None

        # Cache voor DM kanalen: user_id -> DMChannel (voorkomt herhaalde API calls)
        self._dm_cache: dict[int, Any] = {}

        self._setup_handlers()

    def _setup_handlers(self) -> None:
        """Registreer discord.py event handlers."""

        @self._client.event
        async def on_ready() -> None:
            logger.info(
                "Discord adapter '{}' verbonden als {}",
                self.adapter_id,
                self._client.user,
            )
            self._ready.set()

        @self._client.event
        async def on_message(message: discord.Message) -> None:
            # Negeer eigen berichten
            if message.author == self._client.user:
                return

            if not self._should_respond(message):
                return

            # Channel info
            if isinstance(message.channel, discord.DMChannel):
                channel_desc = "DM"
            else:
                channel_desc = f"#{getattr(message.channel, 'name', message.channel.id)}"

            logger.info(
                "[{}] {} ({}) via {}: {}",
                self.adapter_id,
                message.author.display_name,
                message.author.id,
                channel_desc,
                message.content[:120],
            )

            # Contact lookup: bepaal agent profile op basis van contact
            resolved_profile = self.agent_profile
            contact_info = None
            if self.contact_resolver:
                contact_info = self.contact_resolver(
                    str(message.author.id), "discord"
                )
                if contact_info:
                    # Contact gevonden: gebruik diens agent profile
                    from cortexbot.models.agents import AgentProfile as AP, TrustLevel
                    from cortexbot.models.types import PermissionLevel as PL
                    # Probeer het profiel te resolven vanuit de manager
                    resolved_profile = self._resolve_contact_profile(
                        contact_info["agent_profile"]
                    ) or self.agent_profile

            # Vertaal naar InboundMessage + eventuele attachments
            task = Task(description=message.content or "")
            for att in message.attachments:
                task.attachments.append(await DiscordAdapter._build_attachment(att))

            # Media-only bericht: genereer beschrijvende tekst
            if not task.description and task.attachments:
                names = ", ".join(a.filename for a in task.attachments if a.filename)
                task.description = f"[bijlage: {names}]" if names else "[bijlage]"

            inbound = InboundMessage(
                task=task,
                session_id=str(message.author.id),
                source=self.adapter_id,
                reply_to=str(message.channel.id),
                source_message_id=str(message.id),
                agent_profile=resolved_profile,
            )
            # Metadata voor logging/debugging
            inbound.task.context = {
                "discord_user_id": str(message.author.id),
                "discord_username": str(message.author),
                "discord_display_name": message.author.display_name,
                "discord_channel": channel_desc,
            }
            # Quoted message text (als dit een reply is)
            if message.reference and message.reference.message_id:
                try:
                    ref_msg = await message.channel.fetch_message(message.reference.message_id)
                    if ref_msg.content:
                        inbound.task.context["quoted_text"] = ref_msg.content
                except (discord.NotFound, discord.HTTPException):
                    pass
            # Contact info meegeven als context
            if contact_info:
                inbound.task.context["contact"] = {
                    "name": contact_info["display_name"],
                    "agent_profile": contact_info["agent_profile"],
                    "notes": contact_info.get("notes", ""),
                }
            elif self.contact_resolver:
                # Auto-create contact met Discord display name
                display_name = message.author.display_name
                platform_id = str(message.author.id)
                if self.contact_creator:
                    try:
                        self.contact_creator(platform_id, "discord", display_name)
                        contact_info = self.contact_resolver(platform_id, "discord")
                        if contact_info:
                            inbound.task.context["contact"] = {
                                "name": contact_info["display_name"],
                                "agent_profile": contact_info["agent_profile"],
                                "notes": contact_info.get("notes", ""),
                                "auto_created": True,
                                "verified": bool(contact_info.get("verified", 0)),
                            }
                    except Exception:
                        pass

                inbound.task.context["unknown_user"] = {
                    "platform_id": platform_id,
                    "platform": "discord",
                    "display_name": display_name,
                    "username": str(message.author),
                }

            # Rate limit check VOOR processing
            if self.rate_limiter:
                trust = resolved_profile.trust_level.value if resolved_profile else "external"
                rl_result = self.rate_limiter.check(str(message.author.id), trust)
                if not rl_result.allowed:
                    logger.warning(
                        "[{}] Rate limit hit voor {} (trust={})",
                        self.adapter_id, message.author.display_name, trust,
                    )
                    return

            # Start typing indicator terwijl Cortex verwerkt
            self._start_typing(str(message.channel.id), message.channel)

            await self._bus.publish_inbound(inbound)

    # Max 10MB per attachment
    _MAX_ATTACHMENT_SIZE = 10 * 1024 * 1024

    @staticmethod
    async def _build_attachment(att: discord.Attachment) -> Attachment:
        """Bouw een Attachment van een Discord attachment.

        Bestanden groter dan 10MB worden als metadata-only opgeslagen.
        """
        import base64

        if att.size > DiscordAdapter._MAX_ATTACHMENT_SIZE:
            logger.warning("Discord attachment te groot: {} bytes ({})", att.size, att.filename)
            return Attachment(
                filename=att.filename,
                content_type=att.content_type or "application/octet-stream",
                url=att.url,
                size_bytes=att.size,
                width=att.width or 0,
                height=att.height or 0,
                metadata={"source": "discord", "skipped": "too_large"},
            )

        try:
            raw = await att.read()
            return Attachment(
                filename=att.filename,
                content_type=att.content_type or "application/octet-stream",
                data=base64.b64encode(raw).decode(),
                url=att.url,
                size_bytes=att.size,
                width=att.width or 0,
                height=att.height or 0,
                metadata={"source": "discord"},
            )
        except discord.HTTPException as e:
            logger.warning("Discord attachment download mislukt ({}): {}", att.filename, e)
            return Attachment(
                filename=att.filename,
                content_type=att.content_type or "application/octet-stream",
                url=att.url,
                size_bytes=att.size,
                metadata={"source": "discord", "skipped": "download_failed"},
            )

    def _resolve_contact_profile(self, profile_name: str) -> AgentProfile | None:
        """Resolve een agent profile naam naar een AgentProfile object."""
        if self.agent_resolver:
            return self.agent_resolver(profile_name)
        return None

    def _should_respond(self, message: discord.Message) -> bool:
        """Bepaal of de bot moet reageren op dit bericht.

        Check volgorde:
        1. owner_id filter (legacy, enkele gebruiker)
        2. allowed_user_ids whitelist (als gezet, moet user erin staan)
        3. allowed_role_ids whitelist (als gezet, moet user minstens 1 role hebben)
        4. scope filter (DM, channel, mention, all)
        """
        # Owner filter: als ingesteld, alleen reageren op die gebruiker
        owner_id = self.config.settings.get("owner_id")
        if owner_id and str(message.author.id) != owner_id:
            return False

        # User whitelist: als ingesteld, moet de gebruiker erin staan
        allowed_users = self.config.settings.get("allowed_user_ids")
        if allowed_users and str(message.author.id) not in allowed_users:
            return False

        # Role whitelist: als ingesteld, moet de gebruiker minstens 1 role hebben
        allowed_roles = self.config.settings.get("allowed_role_ids")
        if allowed_roles:
            member_role_ids = {str(r.id) for r in getattr(message.author, "roles", [])}
            if not member_role_ids.intersection(allowed_roles):
                return False

        if self._scope == ConnectionScope.ALL:
            return True
        if self._scope == ConnectionScope.DM:
            return isinstance(message.channel, discord.DMChannel)
        if self._scope == ConnectionScope.MENTION:
            return self._client.user in message.mentions
        if self._scope == ConnectionScope.CHANNEL:
            allowed_channels = self.config.settings.get("channel_ids", [])
            return str(message.channel.id) in allowed_channels
        return False

    async def start(self) -> None:
        """Start de Discord client en outbound listener."""
        if not self._token:
            credential_key = self.config.settings.get(
                "credential_key", "CORTEX_DISCORD_BOT_TOKEN"
            )
            logger.error(
                "Discord adapter '{}' kan niet starten: {} niet gevonden in environment",
                self.adapter_id,
                credential_key,
            )
            return

        self.start_outbound_listener()

        logger.info("Discord adapter '{}' wordt gestart...", self.adapter_id)
        await self._client.start(self._token)

    async def stop(self) -> None:
        """Stop de Discord client en outbound listener."""
        # Stop alle actieve typing indicators
        for channel_id in list(self._typing_tasks):
            self._stop_typing(channel_id)
        self.stop_outbound_listener()
        if not self._client.is_closed():
            await self._client.close()
        logger.info("Discord adapter '{}' gestopt", self.adapter_id)

    def _start_typing(self, channel_id: str, channel: Any) -> None:
        """Start een achtergrond typing-indicator voor een kanaal."""
        # Cancel bestaande typing task als die er al is
        self._stop_typing(channel_id)

        async def _typing_loop() -> None:
            try:
                while True:
                    await channel.typing()
                    await asyncio.sleep(8)  # Discord typing duurt ~10s, vernieuw om de 8s
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.debug("Typing indicator gestopt voor {}: {}", channel_id, e)

        self._typing_tasks[channel_id] = asyncio.create_task(_typing_loop())

    def _stop_typing(self, channel_id: str) -> None:
        """Stop de typing-indicator voor een kanaal."""
        task = self._typing_tasks.pop(channel_id, None)
        if task and not task.done():
            task.cancel()

    async def _get_or_create_dm(self, recipient_id: str) -> Any:
        """Haal of maak een DM kanaal voor een Discord user ID (met cache)."""
        try:
            user_id = int(recipient_id)
        except (ValueError, TypeError):
            logger.error("Ongeldig recipient_id: {}", recipient_id)
            return None

        # Check cache
        if user_id in self._dm_cache:
            return self._dm_cache[user_id]

        try:
            user = await self._client.fetch_user(user_id)
            dm = await user.create_dm()
            self._dm_cache[user_id] = dm
            logger.info("DM kanaal geopend voor user {}", user_id)
            return dm
        except discord.NotFound:
            logger.error("Discord user {} niet gevonden", user_id)
            return None
        except discord.HTTPException as e:
            logger.error("Kan geen DM openen voor user {}: {}", user_id, e)
            return None

    async def send_response(self, message: OutboundMessage) -> None:
        """Stuur een outbound bericht naar het Discord kanaal.

        Splitst berichten die langer zijn dan 2000 tekens op in chunks.
        Respecteert Discord rate limits via ingebouwde discord.py retry.

        Fallback volgorde voor bestemming:
        1. reply_to (kanaal/DM ID)
        2. metadata.recipient_id (Discord user ID -> DM aanmaken)
        3. owner_id uit connection settings (DM naar eigenaar)
        """
        # Stop typing indicator voor dit kanaal
        if message.reply_to:
            self._stop_typing(message.reply_to)

        channel = None

        if message.reply_to and message.reply_to.isdigit():
            channel = self._client.get_channel(int(message.reply_to))
            if channel is None:
                try:
                    channel = await self._client.fetch_channel(int(message.reply_to))
                except discord.NotFound:
                    logger.error("Kanaal {} niet gevonden", message.reply_to)
                    return
        elif message.metadata.get("recipient_id"):
            # Cross-connectie: open DM met de recipient
            channel = await self._get_or_create_dm(message.metadata["recipient_id"])

        # Fallback: DM naar owner_id uit connection settings
        if channel is None:
            owner_id = self.config.settings.get("owner_id", "")
            if owner_id and owner_id.isdigit():
                channel = await self._get_or_create_dm(owner_id)

        if channel is None:
            logger.warning("Geen bestemming gevonden in outbound message voor {}", self.adapter_id)
            return

        # Achtergrondnotificaties als cursieve tekst
        content = message.content
        if message.notification_type:
            content = f"*{content}*"

        # Bouw Discord File objecten van attachments (base64 -> bytes)
        discord_files: list[discord.File] = []
        if message.attachments:
            import base64
            import io

            for att in message.attachments:
                if att.data:
                    try:
                        raw = base64.b64decode(att.data)
                        ext = att.content_type.split("/")[-1] if att.content_type else "bin"
                        fname = att.filename or f"attachment.{ext}"
                        discord_files.append(discord.File(io.BytesIO(raw), filename=fname))
                    except Exception as e:
                        logger.warning("Kon attachment niet decoderen: {}", e)

        chunks = self._chunk_message(content)

        # Bouw message reference voor reply-to (alleen eerste chunk)
        msg_ref = None
        if message.source_message_id and message.source_message_id.isdigit() and message.reply_to:
            msg_ref = discord.MessageReference(
                message_id=int(message.source_message_id),
                channel_id=int(message.reply_to),
                fail_if_not_exists=False,
            )

        for idx, chunk in enumerate(chunks):
            try:
                kwargs: dict[str, Any] = {}
                # Stuur files alleen mee bij het eerste chunk
                if idx == 0 and discord_files:
                    kwargs["files"] = discord_files
                # Reply-to alleen op eerste chunk
                if idx == 0 and msg_ref:
                    kwargs["reference"] = msg_ref
                await channel.send(chunk, **kwargs)
            except discord.HTTPException as e:
                logger.error(
                    "Fout bij verzenden naar kanaal {}: {}", message.reply_to, e
                )
                break

    @staticmethod
    def _chunk_message(content: str) -> list[str]:
        """Splits een bericht in chunks van max 2000 tekens.

        Probeert op newlines te splitsen voor leesbare output.
        """
        if len(content) <= _DISCORD_MAX_LENGTH:
            return [content]

        chunks: list[str] = []
        while content:
            if len(content) <= _DISCORD_MAX_LENGTH:
                chunks.append(content)
                break

            # Zoek een goede splitsplek (newline of spatie)
            split_at = content.rfind("\n", 0, _DISCORD_MAX_LENGTH)
            if split_at == -1 or split_at < _DISCORD_MAX_LENGTH // 2:
                split_at = content.rfind(" ", 0, _DISCORD_MAX_LENGTH)
            if split_at == -1:
                split_at = _DISCORD_MAX_LENGTH

            chunks.append(content[:split_at])
            content = content[split_at:].lstrip()

        return chunks
