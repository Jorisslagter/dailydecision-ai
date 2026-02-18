"""Gmail event source: poll-based email detectie via gog CLI."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import time
from typing import TYPE_CHECKING

from loguru import logger

from cortexbot.bus.events import InboundMessage
from cortexbot.connections.base import ConnectionAdapter
from cortexbot.models.types import Task

if TYPE_CHECKING:
    from cortexbot.bus.events import OutboundMessage
    from cortexbot.bus.queue import MessageBus
    from cortexbot.models.agents import AgentProfile, ConnectionConfig

# Email regex voor validatie
_EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")

# Default query: filter promotie/social/updates/forums uit
_DEFAULT_QUERY = "is:unread -category:promotions -category:social -category:updates -category:forums"

# Max backoff bij herhaalde fouten (2 minuten)
_MAX_BACKOFF = 120


class GmailEventSource(ConnectionAdapter):
    """Receive-only adapter die gog CLI pollt op ongelezen emails.

    Bij nieuwe emails publiceert het een InboundMessage met purpose_id: email-check
    context, waardoor de CBS flow email-inbox-handler wordt getriggerd.

    Settings (via connections.json):
        poll_interval: Seconden tussen polls (default 30)
        min_trigger_interval: Minimum seconden tussen triggers per account (default 60)
        accounts: Lijst van email-adressen om te monitoren
        notify_connection: Connection ID voor outbound routing (bijv. "discord-main")
        session_id: Owner user ID voor autonome sessie
        query: Gmail zoekquery (optioneel, default filtert promoties etc.)
    """

    def __init__(
        self,
        config: ConnectionConfig,
        bus: MessageBus,
        agent_profile: AgentProfile,
    ) -> None:
        super().__init__(config, bus, agent_profile)

        self._poll_interval: int = config.settings.get("poll_interval", 30)
        self._min_trigger_interval: int = config.settings.get("min_trigger_interval", 60)
        self._accounts: list[str] = config.settings.get("accounts", [])
        self._notify_connection: str = config.settings.get("notify_connection", "")
        self._session_id: str = config.settings.get("session_id", "")
        self._query: str = config.settings.get("query", _DEFAULT_QUERY)

        # State
        self._seen_ids: dict[str, set[str]] = {}  # account -> message IDs
        self._last_trigger: dict[str, float] = {}  # account -> timestamp
        self._current_backoff: dict[str, int] = {}  # account -> backoff seconds
        self._poll_task: asyncio.Task | None = None
        self._poll_lock = asyncio.Lock()
        self._gog_path: str | None = None

    async def start(self) -> None:
        """Start de Gmail event source: valideer config, seed IDs, start poll loop."""
        # Zoek gog binary
        self._gog_path = shutil.which("gog")
        if not self._gog_path:
            logger.error("Gmail adapter '{}': gog binary niet gevonden in PATH", self.adapter_id)
            return

        # Valideer accounts
        valid_accounts: list[str] = []
        for account in self._accounts:
            if _EMAIL_RE.match(account):
                valid_accounts.append(account)
            else:
                logger.warning("Gmail adapter '{}': ongeldig email-format '{}', overgeslagen", self.adapter_id, account)
        self._accounts = valid_accounts

        if not self._accounts:
            logger.error("Gmail adapter '{}': geen geldige accounts geconfigureerd", self.adapter_id)
            return

        if not self._notify_connection:
            logger.error("Gmail adapter '{}': notify_connection niet ingesteld", self.adapter_id)
            return

        if not self._session_id:
            logger.error("Gmail adapter '{}': session_id niet ingesteld", self.adapter_id)
            return

        # Seed initiële unread IDs (zonder trigger)
        logger.info("Gmail adapter '{}': seeding initiële unread IDs voor {} accounts...", self.adapter_id, len(self._accounts))
        for account in self._accounts:
            ids = await self._fetch_unread_ids(account)
            if ids is not None:
                self._seen_ids[account] = ids
                logger.debug("Gmail seed {}: {} bestaande unread IDs", account, len(ids))
            else:
                self._seen_ids[account] = set()
                logger.warning("Gmail seed {} mislukt, start met lege set", account)

        # Start poll loop
        self._poll_task = asyncio.create_task(self._poll_loop())
        logger.info(
            "Gmail adapter '{}' gestart: {} accounts, poll elke {}s",
            self.adapter_id, len(self._accounts), self._poll_interval,
        )

    async def stop(self) -> None:
        """Stop de poll loop."""
        if self._poll_task and not self._poll_task.done():
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None
        self.stop_outbound_listener()
        logger.info("Gmail adapter '{}' gestopt", self.adapter_id)

    async def send_response(self, message: OutboundMessage) -> None:
        """No-op: Gmail event source is receive-only."""

    async def _poll_loop(self) -> None:
        """Hoofd-poll loop: check alle accounts op nieuwe emails."""
        while True:
            try:
                await asyncio.sleep(self._poll_interval)
                # Lock voorkomt overlappende polls als gog traag is
                if self._poll_lock.locked():
                    logger.debug("Gmail poll overgeslagen: vorige poll nog bezig")
                    continue

                async with self._poll_lock:
                    for account in self._accounts:
                        await self._check_account(account)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Gmail poll loop fout: {}", e)

    async def _check_account(self, account: str) -> None:
        """Check een enkel account op nieuwe ongelezen emails."""
        ids = await self._fetch_unread_ids(account)
        if ids is None:
            # Fout: verhoog backoff
            current = self._current_backoff.get(account, self._poll_interval)
            new_backoff = min(current * 2, _MAX_BACKOFF)
            self._current_backoff[account] = new_backoff
            if new_backoff >= _MAX_BACKOFF:
                logger.warning("Gmail backoff maximaal bereikt voor {} ({}s)", account, _MAX_BACKOFF)
            return

        # Succes: reset backoff
        self._current_backoff.pop(account, None)

        known = self._seen_ids.get(account, set())
        new_ids = ids - known

        if new_ids:
            # Update seen IDs
            self._seen_ids[account] = ids

            # Cooldown check per account
            now = time.monotonic()
            last = self._last_trigger.get(account, 0)
            if now - last < self._min_trigger_interval:
                logger.debug(
                    "Gmail cooldown actief voor {} (nog {}s)",
                    account, int(self._min_trigger_interval - (now - last)),
                )
                return

            self._last_trigger[account] = now
            await self._publish_new_emails(account, len(new_ids))
        else:
            # Update seen IDs (verwijderde/gelezen emails bijwerken)
            self._seen_ids[account] = ids

    async def _fetch_unread_ids(self, account: str) -> set[str] | None:
        """Haal unread message IDs op via gog CLI. Retourneert None bij fout."""
        if not self._gog_path:
            return None

        cmd = [
            self._gog_path,
            "gmail", "messages", "search",
            self._query,
            "--max", "20",
            "--account", account,
            "--json",
        ]

        try:
            result = await asyncio.to_thread(
                subprocess.run,
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode != 0:
                stderr = result.stderr.strip()
                if "invalid_grant" in stderr:
                    logger.warning("Gmail {}: OAuth token verlopen (invalid_grant). Voer 'gog auth' uit.", account)
                else:
                    logger.warning("Gmail {}: gog fout (rc={}): {}", account, result.returncode, stderr[:200])
                return None

            if not result.stdout.strip():
                return set()

            data = json.loads(result.stdout)
            # gog retourneert {"messages": [...]} of een platte lijst
            messages = data.get("messages", data) if isinstance(data, dict) else data
            if isinstance(messages, list):
                return {msg["id"] for msg in messages if "id" in msg}
            return set()

        except subprocess.TimeoutExpired:
            logger.warning("Gmail {}: gog timeout na 30s", account)
            return None
        except json.JSONDecodeError as e:
            logger.warning("Gmail {}: ongeldige JSON van gog: {}", account, e)
            return None
        except Exception as e:
            logger.error("Gmail {}: onverwachte fout: {}", account, e)
            return None

    async def _publish_new_emails(self, account: str, count: int) -> None:
        """Publiceer een InboundMessage voor nieuwe emails.

        Volgt het patroon van _purpose_trigger (cli.py) zodat de CBS flow
        email-inbox-handler wordt getriggerd via purpose_id context.

        De session_id is statisch geconfigureerd (owner Discord user ID)
        omdat dit een autonome trigger is zonder interactieve gebruiker.
        """
        logger.info("Gmail: {} nieuwe email(s) op account {}", count, account)

        task = Task(
            description=f"[gmail-events] {count} nieuw(e) ongelezen bericht(en) op {account}. Verwerk via inbox handler.",
            context={
                "purpose_id": "email-check",
                "source": "gmail-events",
                "new_message_count": count,
                "account": account,
                "_autonomous": True,
            },
        )

        msg = InboundMessage(
            task=task,
            source=self._notify_connection,
            reply_to="__autonomous__",
            session_id=self._session_id,
            agent_profile=self.agent_profile,
        )

        await self._bus.publish_inbound(msg)
