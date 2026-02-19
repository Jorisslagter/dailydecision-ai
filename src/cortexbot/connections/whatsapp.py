"""WhatsApp connection adapter via Baileys bridge (Node.js subprocess)."""

from __future__ import annotations

import asyncio
import atexit
import base64
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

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

# WhatsApp berichten: max 4096 tekens, split op newline/spatie
_WHATSAPP_MAX_LENGTH = 4096
# WhatsApp caption limiet
_WHATSAPP_CAPTION_MAX = 1024
# Max media grootte voor verzending (base64, ~12MB decoded)
_MAX_OUTBOUND_MEDIA_BYTES = 16 * 1024 * 1024

# Timeouts
_BRIDGE_STARTUP_TIMEOUT = 10  # Wacht max 10s op bridge opstart
_SEND_ACK_TIMEOUT = 10  # Wacht max 10s op send ack
_BRIDGE_STOP_TIMEOUT = 5  # Wacht max 5s op bridge shutdown
_RECONNECT_MAX_DELAY = 60  # Max reconnect delay in seconden
_HEARTBEAT_TIMEOUT = 90  # Seconden zonder heartbeat = dode verbinding


@dataclass
class _SendItem:
    """Item in de send queue."""

    req_id: str
    jid: str
    text: str
    attachment: Attachment | None
    quoted_msg_id: str = ""


class WhatsAppAdapter(ConnectionAdapter):
    """WhatsApp adapter die via een Baileys Node.js bridge verbindt.

    Architectuur:
        WhatsApp Web <-> Baileys (Node.js) <-> WebSocket <-> WhatsAppAdapter (Python)

    De bridge wordt automatisch als subprocess gestart en verbonden via WebSocket.
    Auth token beveiligt de WS-verbinding. Heartbeat detecteert dode verbindingen.
    """

    def __init__(
        self,
        config: ConnectionConfig,
        bus: MessageBus,
        agent_profile: AgentProfile,
    ) -> None:
        super().__init__(config, bus, agent_profile)

        self._scope = config.scope
        self._settings = config.settings or {}
        self._bridge_port: int = self._settings.get("bridge_port", 7100)
        self._bridge_dir: str = self._settings.get("bridge_dir", "bridges/whatsapp-baileys")
        self._auth_dir: str | None = self._settings.get("auth_dir")
        self._auth_token: str = secrets.token_urlsafe(32)

        # Filter lists
        self._allowed_jids: set[str] = set(self._settings.get("allowed_jids", []))
        self._blocked_jids: set[str] = set(self._settings.get("blocked_jids", []))
        self._allowed_group_jids: set[str] = set(self._settings.get("allowed_group_jids", []))
        self._blocked_group_jids: set[str] = set(self._settings.get("blocked_group_jids", []))
        self._ignore_jids: set[str] = set(self._settings.get("ignore_jids", []))
        self._mark_read_enabled: bool = self._settings.get("mark_read", False)

        # State
        self._bridge_process: asyncio.subprocess.Process | None = None
        self._ws: Any = None  # websockets.WebSocketClientProtocol
        self._ws_listener_task: asyncio.Task[None] | None = None
        self._ready = asyncio.Event()
        self._pending_acks: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._reconnect_delay = 1.0
        self._running = False
        self._stop_event = asyncio.Event()
        self._send_queue: asyncio.Queue[_SendItem] = asyncio.Queue()
        self._send_worker_task: asyncio.Task[None] | None = None
        self._typing_jids: set[str] = set()
        self._last_heartbeat: float = 0.0
        self._heartbeat_monitor_task: asyncio.Task[None] | None = None
        self._last_qr_render: float = 0.0
        self._qr_count: int = 0

        # Agent profile resolver
        self.agent_resolver: Callable[[str], AgentProfile | None] | None = None

        # Rate limiter: wordt extern gezet door ConnectionManager
        self.rate_limiter: ConnectionRateLimiter | None = None

        # Atexit handler: kill bridge als Python crasht
        atexit.register(self._atexit_cleanup)

        logger.info("WhatsApp adapter '{}' geconfigureerd (bridge port {})", self.adapter_id, self._bridge_port)

    def _atexit_cleanup(self) -> None:
        """Kill bridge process bij onverwachte exit."""
        if self._bridge_process and self._bridge_process.returncode is None:
            logger.warning("Atexit: killing bridge process {}", self._bridge_process.pid)
            try:
                self._bridge_process.kill()
            except OSError:
                pass

    async def start(self) -> None:
        """Start de bridge subprocess, verbind WebSocket, begin met luisteren."""
        self._running = True

        # Kill eventueel achtergebleven bridge process op dezelfde poort
        await self._kill_stale_bridge()

        # Start bridge
        await self._start_bridge()

        # Connect WebSocket
        connected = await self._connect_ws()
        if not connected:
            logger.error("WhatsApp adapter '{}' kon niet verbinden met bridge", self.adapter_id)
            return

        # Start outbound listener + send worker + heartbeat monitor
        self.start_outbound_listener()
        self._send_worker_task = asyncio.create_task(self._send_worker())
        self._last_heartbeat = asyncio.get_event_loop().time()
        self._heartbeat_monitor_task = asyncio.create_task(self._heartbeat_monitor())

        logger.info("WhatsApp adapter '{}' gestart", self.adapter_id)

    async def stop(self) -> None:
        """Stop alles: outbound listener, WebSocket, bridge process."""
        self._running = False
        self._stop_event.set()

        # Stop outbound listener + send worker + heartbeat monitor
        self.stop_outbound_listener()
        if self._send_worker_task and not self._send_worker_task.done():
            self._send_worker_task.cancel()
        if self._heartbeat_monitor_task and not self._heartbeat_monitor_task.done():
            self._heartbeat_monitor_task.cancel()

        # Stuur shutdown command naar bridge (via WS)
        try:
            await self._ws_send({"type": "shutdown"})
        except Exception:
            pass

        # Cancel WS listener zodat die niet gaat reconnecten
        await self._close_ws()

        # Kill bridge process + log reader
        await self._stop_bridge()

        # Cancel pending acks
        for fut in self._pending_acks.values():
            if not fut.done():
                fut.cancel()
        self._pending_acks.clear()

        self._typing_jids.clear()
        logger.info("WhatsApp adapter '{}' gestopt", self.adapter_id)

    async def _kill_stale_bridge(self) -> None:
        """Kill eventueel achtergebleven bridge process op dezelfde poort."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "lsof", "-ti", f":{self._bridge_port}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await proc.communicate()
            if stdout:
                pids = stdout.decode().strip().split("\n")
                for pid in pids:
                    pid = pid.strip()
                    if pid.isdigit():
                        logger.warning("Stale process op poort {} gevonden (PID {}), killing...", self._bridge_port, pid)
                        os.kill(int(pid), 9)
                await asyncio.sleep(0.5)
        except Exception as e:
            logger.debug("Kon stale bridge check niet uitvoeren: {}", e)

    async def _start_bridge(self) -> None:
        """Start de Node.js bridge als async subprocess."""
        bridge_path = Path(self._bridge_dir).resolve()
        if not bridge_path.exists():
            logger.error("Bridge directory niet gevonden: {}", bridge_path)
            return

        if self._auth_dir:
            auth_dir = Path(self._auth_dir).resolve()
            # Beveilig tegen directory traversal: auth_dir moet onder project root blijven
            project_root = Path.cwd().resolve()
            if not str(auth_dir).startswith(str(project_root)):
                logger.error(
                    "[{}] auth_dir '{}' valt buiten project root '{}', fallback naar default",
                    self.adapter_id, auth_dir, project_root,
                )
                auth_dir = bridge_path / "auth"
        else:
            auth_dir = bridge_path / "auth"
        auth_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "npx", "tsx", "src/index.ts",
            "--port", str(self._bridge_port),
            "--auth-dir", str(auth_dir),
            "--token", self._auth_token,
        ]

        logger.info("Bridge starten: {}", " ".join(cmd))

        self._bridge_process = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(bridge_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "NODE_ENV": "production"},
        )

        # Start non-blocking log reader
        self._log_reader_task = asyncio.create_task(self._read_bridge_logs())

        # Wacht even tot bridge opstart
        await asyncio.sleep(2)

        if self._bridge_process.returncode is not None:
            logger.error("Bridge process is direct gestopt (exit code {})", self._bridge_process.returncode)
            self._bridge_process = None

    async def _read_bridge_logs(self) -> None:
        """Pipe bridge stdout naar Python logger met prefix (non-blocking)."""
        if not self._bridge_process or not self._bridge_process.stdout:
            return

        try:
            async for line_bytes in self._bridge_process.stdout:
                if not self._running:
                    break
                text = line_bytes.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.info("[{}/bridge] {}", self.adapter_id, text)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _stop_bridge(self) -> None:
        """Stop het bridge process."""
        # Cancel log reader eerst
        if hasattr(self, "_log_reader_task") and self._log_reader_task and not self._log_reader_task.done():
            self._log_reader_task.cancel()
            try:
                await self._log_reader_task
            except asyncio.CancelledError:
                pass

        if not self._bridge_process:
            return

        if self._bridge_process.returncode is None:
            # Probeer SIGTERM
            self._bridge_process.terminate()
            try:
                await asyncio.wait_for(
                    self._bridge_process.wait(),
                    timeout=_BRIDGE_STOP_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.warning("Bridge stopt niet, SIGKILL...")
                self._bridge_process.kill()
                await self._bridge_process.wait()

        self._bridge_process = None

    async def _connect_ws(self) -> bool:
        """Verbind WebSocket client met de bridge."""
        import websockets

        url = f"ws://127.0.0.1:{self._bridge_port}"
        try:
            self._ws = await asyncio.wait_for(
                websockets.connect(url),
                timeout=_BRIDGE_STARTUP_TIMEOUT,
            )

            # Authenticeer met token
            await self._ws_send({"type": "auth", "token": self._auth_token})

            # Start WS event listener
            self._ws_listener_task = asyncio.create_task(self._ws_listener())

            self._reconnect_delay = 1.0
            return True

        except Exception as e:
            logger.error("Kan niet verbinden met bridge op {}: {}", url, e)
            return False

    async def _close_ws(self) -> None:
        """Sluit de WebSocket verbinding."""
        if self._ws_listener_task and not self._ws_listener_task.done():
            self._ws_listener_task.cancel()
            try:
                await self._ws_listener_task
            except (asyncio.CancelledError, RuntimeError, Exception):
                pass
            self._ws_listener_task = None

        ws = self._ws
        self._ws = None
        if ws:
            try:
                await ws.close()
            except (RuntimeError, Exception):
                pass

    async def _ws_send(self, data: dict[str, Any]) -> None:
        """Stuur JSON naar de bridge via WebSocket."""
        if self._ws:
            try:
                await self._ws.send(json.dumps(data))
            except (RuntimeError, Exception) as e:
                logger.debug("WS send fout: {}", e)

    async def _ws_listener(self) -> None:
        """Luister op WebSocket events van de bridge."""
        try:
            async for raw in self._ws:
                try:
                    event = json.loads(raw)
                    await self._handle_bridge_event(event)
                except json.JSONDecodeError:
                    logger.warning("Ongeldig JSON van bridge: {}", raw[:200])
        except asyncio.CancelledError:
            return
        except Exception as e:
            if self._running:
                logger.warning("WebSocket verbinding met bridge verbroken: {}", type(e).__name__)

        # Reconnect als we nog draaien
        if self._running:
            await self._reconnect()

    async def _handle_bridge_event(self, event: dict[str, Any]) -> None:
        """Verwerk een event van de bridge."""
        # Elk event telt als teken van leven
        self._last_heartbeat = asyncio.get_event_loop().time()
        event_type = event.get("type")

        if event_type == "ready":
            phone = event.get("data", {}).get("phone", "?")
            self._ready_phone = phone
            logger.info("[{}] Bridge ready, phone: {}", self.adapter_id, phone)
            print(f"\n  [{self.adapter_id}] WhatsApp verbonden als +{phone}\n")
            self._ready.set()

        elif event_type == "connection":
            data = event.get("data", {})
            status = data.get("status")
            if status == "open":
                logger.info("[{}] WhatsApp verbonden", self.adapter_id)
            elif status == "close":
                logger.warning("[{}] WhatsApp verbinding gesloten", self.adapter_id)
            elif status == "logged_out":
                logger.error("[{}] WhatsApp uitgelogd - verwijder auth dir en scan QR opnieuw", self.adapter_id)
                print(f"\n  [{self.adapter_id}] WhatsApp uitgelogd. Verwijder auth dir en herstart.\n")
            elif status == "connecting":
                qr = data.get("qr")
                if qr:
                    self._qr_count += 1
                    now = time.monotonic()
                    # Eerste QR altijd tonen, daarna max elke 60s
                    if self._qr_count == 1 or (now - self._last_qr_render) >= 60:
                        self._last_qr_render = now
                        logger.info("[{}] WhatsApp QR code #{} beschikbaar", self.adapter_id, self._qr_count)
                        self._render_qr(qr, self.adapter_id)
                    else:
                        logger.debug(
                            "[{}] QR #{} overgeslagen (cooldown, volgende over {:.0f}s)",
                            self.adapter_id, self._qr_count,
                            60 - (now - self._last_qr_render),
                        )

        elif event_type == "message":
            data = event.get("data", {})
            await self._process_inbound(data)

        elif event_type == "send_ack":
            req_id = event.get("id", "")
            fut = self._pending_acks.pop(req_id, None)
            if fut and not fut.done():
                fut.set_result(event)

        elif event_type == "error":
            logger.error("Bridge error: {}", event.get("message", "?"))

        elif event_type == "heartbeat":
            self._last_heartbeat = asyncio.get_event_loop().time()

    async def _reconnect(self) -> None:
        """Reconnect naar de bridge met exponential backoff."""
        if not self._running:
            return

        await self._close_ws()

        # Check of bridge process nog draait
        if self._bridge_process and self._bridge_process.returncode is not None:
            logger.warning("Bridge process crashed (exit {}), herstarten...", self._bridge_process.returncode)
            self._bridge_process = None
            await self._start_bridge()

        while self._running:
            logger.info("Reconnecting naar bridge in {:.0f}s...", self._reconnect_delay)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._reconnect_delay)
                # stop_event gezet -> afsluiten
                return
            except asyncio.TimeoutError:
                pass  # Timeout = sleep afgelopen, ga verder met reconnect
            self._reconnect_delay = min(self._reconnect_delay * 2, _RECONNECT_MAX_DELAY)

            if not self._running:
                return
            if await self._connect_ws():
                return

    async def _heartbeat_monitor(self) -> None:
        """Monitor de bridge heartbeat en trigger reconnect bij timeout."""
        try:
            while self._running:
                await asyncio.sleep(30)  # Check elke 30 seconden
                if not self._running or not self._ws:
                    continue

                elapsed = asyncio.get_event_loop().time() - self._last_heartbeat
                if elapsed > _HEARTBEAT_TIMEOUT:
                    logger.warning(
                        "Bridge heartbeat timeout ({:.0f}s zonder activiteit), reconnecting...",
                        elapsed,
                    )
                    # Cancel de WS listener zodat die de reconnect triggert
                    if self._ws_listener_task and not self._ws_listener_task.done():
                        self._ws_listener_task.cancel()
                    # Reset timer zodat we niet herhaaldelijk reconnecten
                    self._last_heartbeat = asyncio.get_event_loop().time()
        except asyncio.CancelledError:
            pass

    # Max media grootte per type (bytes)
    _MEDIA_SIZE_LIMITS: dict[str, int] = {
        "image": 10 * 1024 * 1024,    # 10MB
        "video": 5 * 1024 * 1024,     # 5MB
        "audio": 25 * 1024 * 1024,    # 25MB
        "document": 10 * 1024 * 1024,  # 10MB
        "sticker": 1 * 1024 * 1024,   # 1MB
    }

    @staticmethod
    def _build_attachment(data: dict[str, Any]) -> Attachment | None:
        """Bouw een Attachment van bridge media velden. Returns None als data ontbreekt."""
        media_data = data.get("mediaData")
        if not media_data:
            return None

        media_type = data.get("mediaType", "document")
        size = data.get("mediaSize", 0)

        # Size limit check
        limit = WhatsAppAdapter._MEDIA_SIZE_LIMITS.get(media_type, 10 * 1024 * 1024)
        if size > limit:
            logger.warning(
                "WhatsApp media te groot: {} bytes (limiet {} voor {})",
                size, limit, media_type,
            )
            # Metadata-only attachment (zonder base64 data)
            return Attachment(
                filename=data.get("mediaFileName", ""),
                content_type=data.get("mediaMimeType", "application/octet-stream"),
                size_bytes=size,
                width=data.get("mediaWidth", 0),
                height=data.get("mediaHeight", 0),
                duration_seconds=data.get("mediaDuration", 0.0),
                metadata={"source": "whatsapp", "skipped": "too_large"},
            )

        return Attachment(
            filename=data.get("mediaFileName", ""),
            content_type=data.get("mediaMimeType", "application/octet-stream"),
            data=media_data,
            size_bytes=size,
            width=data.get("mediaWidth", 0),
            height=data.get("mediaHeight", 0),
            duration_seconds=data.get("mediaDuration", 0.0),
            metadata={"source": "whatsapp"},
        )

    # --- Outbound media helpers ---

    _MIME_TO_WA_TYPE: dict[str, str] = {
        "image/jpeg": "image",
        "image/png": "image",
        "image/gif": "image",
        "image/webp": "image",
        "video/mp4": "video",
        "video/3gpp": "video",
        "audio/ogg": "audio",
        "audio/mpeg": "audio",
        "audio/mp4": "audio",
        "audio/aac": "audio",
        "audio/amr": "audio",
        "audio/ogg; codecs=opus": "audio",
        "application/pdf": "document",
        "text/plain": "document",
        "text/csv": "document",
    }

    @staticmethod
    def _map_media_type(content_type: str) -> str:
        """Map MIME type naar WhatsApp media type."""
        ct = content_type.lower().strip()
        if ct in WhatsAppAdapter._MIME_TO_WA_TYPE:
            return WhatsAppAdapter._MIME_TO_WA_TYPE[ct]
        # Fallback op basis van MIME categorie
        major = ct.split("/")[0]
        if major in ("image", "video", "audio"):
            return major
        return "document"

    @staticmethod
    def _is_voice_note(attachment: Attachment) -> bool:
        """Detecteer of een audio attachment een voice note is (korte audio)."""
        if not attachment.content_type.startswith("audio/"):
            return False
        # Voice notes zijn typisch kort (<= 5 min) en ogg/opus
        if attachment.duration_seconds and attachment.duration_seconds <= 300:
            return True
        # ogg met opus codec is vrijwel altijd een voice note
        if "ogg" in attachment.content_type and "opus" in attachment.content_type:
            return True
        return False

    @staticmethod
    def _get_attachment_data(attachment: Attachment) -> str | None:
        """Haal base64 data op uit attachment (memory of disk).

        Returns None als data niet beschikbaar of te groot is.
        """
        data = attachment.data
        if not data and attachment.file_path:
            path = Path(attachment.file_path)
            if path.is_file():
                raw = path.read_bytes()
                if len(raw) > _MAX_OUTBOUND_MEDIA_BYTES:
                    logger.warning(
                        "Attachment te groot voor verzending: {} bytes ({})",
                        len(raw), attachment.filename,
                    )
                    return None
                data = base64.b64encode(raw).decode("ascii")

        if not data:
            return None

        # Size check op base64 string
        if len(data) > _MAX_OUTBOUND_MEDIA_BYTES:
            logger.warning(
                "Attachment base64 te groot: {} bytes ({})",
                len(data), attachment.filename,
            )
            return None

        return data

    async def _process_inbound(self, data: dict[str, Any]) -> None:
        """Verwerk een inbound bericht van de bridge."""
        jid = data.get("jid", "")
        text = data.get("text", "")
        push_name = data.get("pushName", "")
        is_group = data.get("isGroup", False)
        group_jid = data.get("groupJid")
        msg_id = data.get("id", "")
        has_media = data.get("hasMedia", False)

        if not jid:
            return

        # @lid is een WhatsApp multi-device LID -- Baileys v6 kan hier direct naartoe sturen,
        # dus GEEN conversie naar @s.whatsapp.net (dat geeft een ongeldig JID).
        if jid.endswith("@lid"):
            logger.debug("[{}] LID JID ontvangen: {}", self.adapter_id, jid)

        # Media-only berichten zonder tekst: gebruik caption of beschrijving
        if not text and not has_media:
            return
        if not text and has_media:
            text = data.get("mediaCaption") or f"[{data.get('mediaType', 'bestand')}]"

        # Filtering
        if not self._should_respond(jid, is_group, group_jid, text):
            return

        # Parse telefoonnummer uit JID: 31612345678@s.whatsapp.net -> +31612345678
        phone = "+" + jid.split("@")[0]

        logger.info(
            "[{}] {} ({}) via {}: {}",
            self.adapter_id,
            push_name,
            phone,
            "groep" if is_group else "DM",
            text[:120],
        )

        # Contact lookup
        resolved_profile = self.agent_profile
        contact_info = None
        if self.contact_resolver:
            contact_info = self.contact_resolver(phone, "whatsapp")
            if contact_info:
                resolved_profile = self._resolve_contact_profile(
                    contact_info["agent_profile"]
                ) or self.agent_profile

        # Bouw InboundMessage + eventuele media attachment
        task = Task(description=text)
        if has_media:
            attachment = self._build_attachment(data)
            if attachment:
                task.attachments.append(attachment)

        inbound = InboundMessage(
            task=task,
            session_id=phone,
            source=self.adapter_id,
            reply_to=jid,
            source_message_id=msg_id,
            agent_profile=resolved_profile,
        )

        # Context metadata
        quoted_text = data.get("quotedText", "")
        inbound.task.context = {
            "whatsapp_jid": jid,
            "whatsapp_phone": phone,
            "whatsapp_push_name": push_name,
            "whatsapp_message_id": msg_id,
            "whatsapp_is_group": is_group,
        }
        if not self.config.permissions.write:
            inbound.task.context["connection_read_only"] = True
        if quoted_text:
            inbound.task.context["quoted_text"] = quoted_text
        if group_jid:
            inbound.task.context["whatsapp_group_jid"] = group_jid

        # Contact context
        if contact_info:
            inbound.task.context["contact"] = {
                "name": contact_info["display_name"],
                "agent_profile": contact_info["agent_profile"],
                "notes": contact_info.get("notes", ""),
            }
        elif self.contact_resolver:
            # Auto-create contact met pushName als placeholder
            display_name = push_name or phone
            if self.contact_creator:
                try:
                    self.contact_creator(phone, "whatsapp", display_name)
                    logger.info("Auto-created contact '{}' ({}) via WhatsApp", display_name, phone)
                    # Resolve het net aangemaakte contact
                    contact_info = self.contact_resolver(phone, "whatsapp")
                    if contact_info:
                        inbound.task.context["contact"] = {
                            "name": contact_info["display_name"],
                            "agent_profile": contact_info["agent_profile"],
                            "notes": contact_info.get("notes", ""),
                            "auto_created": True,
                            "verified": bool(contact_info.get("verified", 0)),
                        }
                except Exception as e:
                    logger.warning("Auto-create contact mislukt voor {}: {}", phone, e)

            # Alleen unknown_user zetten als de connectie write-rechten heeft,
            # zodat de onboarding flow niet triggert op read-only connecties
            if self.config.permissions.write:
                inbound.task.context["unknown_user"] = {
                    "platform_id": phone,
                    "platform": "whatsapp",
                    "display_name": display_name,
                    "username": phone,
                }

        # Rate limit check VOOR processing
        if self.rate_limiter:
            trust = resolved_profile.trust_level.value if resolved_profile else "external"
            rl_result = self.rate_limiter.check(phone, trust)
            if not rl_result.allowed:
                logger.warning(
                    "[{}] Rate limit hit voor {} (trust={})",
                    self.adapter_id, push_name or phone, trust,
                )
                return

        # Mark as read (alleen als ingeschakeld via 'mark_read' setting)
        if self._mark_read_enabled:
            await self._mark_read(jid, msg_id)
        if self.config.permissions.write:
            await self._send_presence(jid, "composing")
            self._typing_jids.add(jid)

        # Publish naar bus
        await self._bus.publish_inbound(inbound)

    def _should_respond(
        self, jid: str, is_group: bool, group_jid: str | None, text: str
    ) -> bool:
        """Bepaal of de bot moet reageren.

        Check volgorde:
        1. ignore_jids - compleet negeren
        2. blocked_jids / blocked_group_jids - blacklist
        3. allowed_jids / allowed_group_jids - whitelist (als niet leeg)
        4. scope filtering (dm, all, channel, mention)
        """
        # 1. Ignore list
        if jid in self._ignore_jids:
            return False

        # 2. Blacklist
        if jid in self._blocked_jids:
            return False
        if is_group and group_jid and group_jid in self._blocked_group_jids:
            return False

        # 3. Whitelist (als ingesteld, ALLEEN deze JIDs)
        if self._allowed_jids and jid not in self._allowed_jids:
            return False
        if is_group and self._allowed_group_jids and group_jid not in self._allowed_group_jids:
            return False

        # 4. Scope filtering
        if self._scope == ConnectionScope.ALL:
            return True
        if self._scope == ConnectionScope.DM:
            return not is_group
        if self._scope == ConnectionScope.CHANNEL:
            # Alleen groepen uit allowed_group_jids
            return is_group and bool(group_jid and group_jid in self._allowed_group_jids)
        if self._scope == ConnectionScope.MENTION:
            # Alleen als bot's naam wordt genoemd in groepsberichten
            if not is_group:
                return True
            # Check of botname in tekst staat
            phone = self._ready_phone if hasattr(self, "_ready_phone") else ""
            return phone in text or self.adapter_id.lower() in text.lower()

        return True

    def _resolve_contact_profile(self, profile_name: str) -> AgentProfile | None:
        """Resolve een agent profile naam naar een AgentProfile object."""
        if self.agent_resolver:
            return self.agent_resolver(profile_name)
        return None

    async def send_response(self, message: OutboundMessage) -> None:
        """Stuur een outbound bericht naar de WhatsApp recipient.

        Berichten worden via een per-JID queue gestuurd om volgorde te garanderen.
        Media attachments worden meegestuurd waar mogelijk:
        - Image/video: tekst als caption (max 1024 chars), rest als apart bericht
        - Audio/document/sticker: media apart, tekst als apart bericht
        """
        if not self.config.permissions.write:
            logger.debug("[{}] Write disabled, bericht overgeslagen", self.adapter_id)
            return

        if not message.reply_to:
            logger.warning("Geen reply_to in outbound message voor {}", self.adapter_id)
            return

        # Achtergrondnotificaties niet sturen via WhatsApp (compaction, etc.)
        if message.notification_type:
            logger.debug("WhatsApp: notificatie '{}' overgeslagen", message.notification_type)
            return

        jid = message.reply_to

        # Normaliseer raw telefoonnummer naar WhatsApp JID
        # Voorbeeld: +31649146233 -> 31649146233@s.whatsapp.net
        if jid and "@" not in jid:
            jid = jid.lstrip("+") + "@s.whatsapp.net"
        elif jid and jid.startswith("+") and "@" in jid:
            # JID heeft al @ maar nog een leading + (bijv. +31649146233@s.whatsapp.net -> ongeldig)
            jid = jid.lstrip("+")

        # Stop typing indicator
        if jid in self._typing_jids:
            self._typing_jids.discard(jid)
            await self._send_presence(jid, "available")

        content = message.content
        attachment: Attachment | None = None

        # Eerste attachment pakken (meerdere worden gelogd als waarschuwing)
        if message.attachments:
            if len(message.attachments) > 1:
                logger.warning(
                    "WhatsApp: {} attachments in bericht, alleen de eerste wordt verstuurd",
                    len(message.attachments),
                )
            attachment = message.attachments[0]

            # Check of we data kunnen ophalen
            att_data = self._get_attachment_data(attachment)
            if not att_data:
                logger.warning("WhatsApp: attachment '{}' heeft geen bruikbare data", attachment.filename)
                attachment = None
            else:
                attachment.data = att_data  # Zorg dat data beschikbaar is

        # Quoted message ID: alleen eerste item in queue krijgt deze
        quoted = message.source_message_id
        first_sent = False

        def _make_item(text: str, att: Attachment | None) -> _SendItem:
            nonlocal quoted, first_sent
            q = quoted if not first_sent else ""
            first_sent = True
            return _SendItem(
                req_id=secrets.token_hex(8),
                jid=jid,
                text=text,
                attachment=att,
                quoted_msg_id=q,
            )

        if attachment:
            media_type = self._map_media_type(attachment.content_type)

            if media_type in ("image", "video"):
                # Caption-capable types: tekst als caption (max 1024)
                if content and len(content) <= _WHATSAPP_CAPTION_MAX:
                    attachment.metadata["caption"] = content
                    await self._send_queue.put(_make_item("", attachment))
                elif content:
                    await self._send_queue.put(_make_item("", attachment))
                    for chunk in self._chunk_message(content):
                        await self._send_queue.put(_make_item(chunk, None))
                else:
                    await self._send_queue.put(_make_item("", attachment))
            else:
                await self._send_queue.put(_make_item("", attachment))
                if content:
                    for chunk in self._chunk_message(content):
                        await self._send_queue.put(_make_item(chunk, None))
        else:
            chunks = self._chunk_message(content)
            for chunk in chunks:
                await self._send_queue.put(_make_item(chunk, None))

    async def _send_worker(self) -> None:
        """Sequentiele worker voor uitgaande berichten (garandeert volgorde)."""
        while self._running:
            try:
                item = await self._send_queue.get()

                # Register ACK future
                loop = asyncio.get_event_loop()
                fut: asyncio.Future[dict[str, Any]] = loop.create_future()
                self._pending_acks[item.req_id] = fut

                # Bouw command
                cmd: dict[str, Any] = {
                    "type": "send",
                    "id": item.req_id,
                    "jid": item.jid,
                }

                # Quoted message voor reply-to
                if item.quoted_msg_id:
                    cmd["quoted"] = item.quoted_msg_id

                attachment = item.attachment
                text = item.text
                if attachment and attachment.data:
                    media_type = self._map_media_type(attachment.content_type)
                    media_payload: dict[str, Any] = {
                        "type": media_type,
                        "data": attachment.data,
                        "mimetype": attachment.content_type,
                    }
                    if attachment.filename:
                        media_payload["filename"] = attachment.filename
                    if media_type in ("image", "video"):
                        caption = attachment.metadata.get("caption", "")
                        if caption:
                            media_payload["caption"] = caption
                    if media_type == "audio" and self._is_voice_note(attachment):
                        media_payload["ptt"] = True

                    cmd["media"] = media_payload
                elif text:
                    cmd["text"] = text

                # Stuur naar bridge (langere timeout voor media uploads)
                timeout = _SEND_ACK_TIMEOUT * 3 if attachment else _SEND_ACK_TIMEOUT
                await self._ws_send(cmd)

                # Wacht op ACK
                try:
                    ack = await asyncio.wait_for(fut, timeout=timeout)
                    if not ack.get("success"):
                        logger.error(
                            "Send failed voor {}: {}",
                            item.jid,
                            ack.get("error", "unknown"),
                        )
                except asyncio.TimeoutError:
                    logger.warning("Send ACK timeout voor {} (req {})", item.jid, item.req_id)
                    self._pending_acks.pop(item.req_id, None)

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Send worker fout: {}", e)

    async def _send_presence(self, jid: str, state: str) -> None:
        """Stuur typing/available indicator."""
        try:
            await self._ws_send({"type": "presence", "jid": jid, "state": state})
        except Exception:
            pass

    async def _mark_read(self, jid: str, message_id: str) -> None:
        """Markeer bericht als gelezen."""
        if not message_id:
            return
        try:
            await self._ws_send({
                "type": "read",
                "jid": jid,
                "messageIds": [message_id],
            })
        except Exception:
            pass

    @staticmethod
    def _render_qr(qr_data: str, adapter_id: str = "whatsapp") -> None:
        """Render QR code naar de terminal via segno (pure Python, geen extra dep)."""
        try:
            import segno
            qr = segno.make(qr_data)
            print(f"\n  [{adapter_id}] Scan deze QR code met WhatsApp op je telefoon:\n")
            qr.terminal(compact=True)
            print()
        except ImportError:
            print(f"\n  [{adapter_id}] WhatsApp QR code ontvangen.")
            print("  Installeer 'segno' voor terminal QR rendering: uv add segno")
            print(f"  QR data: {qr_data[:80]}...\n")

    @staticmethod
    def _chunk_message(content: str) -> list[str]:
        """Splits een bericht in chunks van max 4096 tekens."""
        if len(content) <= _WHATSAPP_MAX_LENGTH:
            return [content]

        chunks: list[str] = []
        while content:
            if len(content) <= _WHATSAPP_MAX_LENGTH:
                chunks.append(content)
                break

            split_at = content.rfind("\n", 0, _WHATSAPP_MAX_LENGTH)
            if split_at == -1 or split_at < _WHATSAPP_MAX_LENGTH // 2:
                split_at = content.rfind(" ", 0, _WHATSAPP_MAX_LENGTH)
            if split_at == -1:
                split_at = _WHATSAPP_MAX_LENGTH

            chunks.append(content[:split_at])
            content = content[split_at:].lstrip()

        return chunks
