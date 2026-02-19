"""Typer CLI applicatie voor CortexBot."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import typer
from loguru import logger
from rich.console import Console
from rich.markup import escape as rich_escape

from cortexbot.config import settings

app = typer.Typer(
    name="cortex",
    help="CortexBot - Self-learning AI agent",
    no_args_is_help=True,
)
console = Console()


def _setup_logging() -> None:
    """Configureer loguru logging."""
    log_dir = Path(settings.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()  # Verwijder default handler
    logger.add(
        log_dir / "cortexbot.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
    )
    # Alleen WARNING+ naar stderr in productie
    logger.add(sys.stderr, level="WARNING", format="{level}: {message}")


# --- ConnectionManager ---


class ConnectionManager:
    """Laadt connection configuratie en beheert adapter lifecycle."""

    _MAX_CONTACT_CACHE = 500

    def __init__(
        self, bus: Any, settings: Any, db: Any = None, error_capture: Any = None,
    ) -> None:
        from cortexbot.bus.queue import MessageBus
        from cortexbot.security.rate_limiter import ConnectionRateLimiter
        self._bus: MessageBus = bus
        self._settings = settings
        self._db = db
        self._error_capture = error_capture
        self._adapters: dict[str, Any] = {}
        self._agents: dict[str, Any] = {}
        self._tasks: list[asyncio.Task] = []
        self._contact_cache: dict[tuple[str, str], dict[str, Any] | None] = {}
        self._rate_limiter = ConnectionRateLimiter(
            owner_limit=settings.rate_limit_owner,
            trusted_limit=settings.rate_limit_trusted,
            external_limit=settings.rate_limit_external,
        )

    def load_config(self) -> None:
        """Laad connections.json en bouw agent profiles en adapter configs."""
        from cortexbot.models.agents import (
            AgentProfile,
            ConnectionConfig,
            ConnectionPermissions,
            ConnectionScope,
            TrustLevel,
        )
        from cortexbot.models.types import PermissionLevel

        config_path = Path(self._settings.connections_config_path)
        if not config_path.exists():
            logger.warning("Geen connections.json gevonden op {}, gebruik defaults", config_path)
            # Maak een minimal CLI-only config
            self._agents["main"] = AgentProfile(
                name="main",
                trust_level=TrustLevel.OWNER,
                permission_level=PermissionLevel.ADMIN,
            )
            return

        data = json.loads(config_path.read_text(encoding="utf-8"))

        # Parse agent profiles
        for name, agent_data in data.get("agents", {}).items():
            self._agents[name] = AgentProfile(
                name=name,
                description=agent_data.get("description", ""),
                trust_level=TrustLevel(agent_data.get("trust_level", "owner")),
                permission_level=PermissionLevel(agent_data.get("permission_level", "execute")),
                allowed_tools=agent_data.get("allowed_tools"),
                blocked_tools=agent_data.get("blocked_tools", []),
                can_spawn_agents=agent_data.get("can_spawn_agents", []),
                can_contact=agent_data.get("can_contact"),
                max_iterations=agent_data.get("max_iterations", 25),
                max_tokens_per_task=agent_data.get("max_tokens_per_task", 0),
                max_cost_per_task=float(agent_data.get("max_cost_per_task", 0.0)),
                model_override=agent_data.get("model_override"),
            )

        # Parse connection configs
        for conn_data in data.get("connections", []):
            if not conn_data.get("enabled", True):
                continue

            conn_config = ConnectionConfig(
                id=conn_data["id"],
                adapter_type=conn_data["adapter_type"],
                agent=conn_data["agent"],
                enabled=conn_data.get("enabled", True),
                scope=ConnectionScope(conn_data.get("scope", "all")),
                permissions=ConnectionPermissions(
                    read=conn_data.get("permissions", {}).get("read", True),
                    write=conn_data.get("permissions", {}).get("write", True),
                    trigger=conn_data.get("permissions", {}).get("trigger", True),
                    signal=conn_data.get("permissions", {}).get("signal", False),
                ),
                interrupt_policy=conn_data.get("interrupt_policy", "always"),
                settings=conn_data.get("settings", {}),
            )

            agent_profile = self._agents.get(conn_config.agent)
            if not agent_profile:
                logger.error(
                    "Agent profile '{}' niet gevonden voor connectie '{}'",
                    conn_config.agent,
                    conn_config.id,
                )
                continue

            adapter = self._create_adapter(conn_config, agent_profile)
            if adapter:
                self._adapters[conn_config.id] = adapter

    def _create_adapter(self, config: Any, agent_profile: Any) -> Any:
        """Maak een adapter instantie op basis van het type."""
        if config.adapter_type == "cli":
            from cortexbot.connections.cli import CLIConnectionAdapter
            return CLIConnectionAdapter(config, self._bus, agent_profile)
        elif config.adapter_type == "discord":
            from cortexbot.connections.discord import DiscordAdapter
            adapter = DiscordAdapter(config, self._bus, agent_profile)
            adapter.rate_limiter = self._rate_limiter
            return adapter
        elif config.adapter_type == "whatsapp":
            from cortexbot.connections.whatsapp import WhatsAppAdapter
            adapter = WhatsAppAdapter(config, self._bus, agent_profile)
            adapter.rate_limiter = self._rate_limiter
            return adapter
        elif config.adapter_type == "web":
            from cortexbot.connections.web import WebAdapter
            return WebAdapter(config, self._bus, agent_profile)
        elif config.adapter_type == "gmail":
            from cortexbot.connections.gmail import GmailEventSource
            return GmailEventSource(config, self._bus, agent_profile)
        else:
            logger.error("Onbekend adapter type: {}", config.adapter_type)
            return None

    async def start_all(self, exclude_types: set[str] | None = None) -> None:
        """Start alle geregistreerde adapters."""
        exclude = exclude_types or set()
        for adapter_id, adapter in self._adapters.items():
            if adapter.adapter_type in exclude:
                continue
            logger.info("Adapter '{}' ({}) wordt gestart...", adapter_id, adapter.adapter_type)
            task = asyncio.create_task(adapter.start())
            self._tasks.append(task)

    async def stop_all(self) -> None:
        """Stop alle draaiende adapters."""
        for adapter_id, adapter in self._adapters.items():
            logger.info("Adapter '{}' wordt gestopt...", adapter_id)
            await adapter.stop()
        for task in self._tasks:
            if not task.done():
                task.cancel()
        self._tasks.clear()

    def get_adapter(self, adapter_id: str) -> Any:
        return self._adapters.get(adapter_id)

    def get_agent(self, name: str) -> Any:
        return self._agents.get(name)

    @property
    def adapters(self) -> dict[str, Any]:
        return self._adapters

    def reload_agents(self) -> None:
        """Herlaad agent profiles uit connections.json (zonder adapters te herstarten)."""
        from cortexbot.models.agents import AgentProfile, TrustLevel
        from cortexbot.models.types import PermissionLevel

        config_path = Path(self._settings.connections_config_path)
        if not config_path.exists():
            return

        data = json.loads(config_path.read_text(encoding="utf-8"))
        for name, agent_data in data.get("agents", {}).items():
            self._agents[name] = AgentProfile(
                name=name,
                description=agent_data.get("description", ""),
                trust_level=TrustLevel(agent_data.get("trust_level", "owner")),
                permission_level=PermissionLevel(agent_data.get("permission_level", "execute")),
                allowed_tools=agent_data.get("allowed_tools"),
                blocked_tools=agent_data.get("blocked_tools", []),
                can_spawn_agents=agent_data.get("can_spawn_agents", []),
                can_contact=agent_data.get("can_contact"),
                max_iterations=agent_data.get("max_iterations", 25),
                max_tokens_per_task=agent_data.get("max_tokens_per_task", 0),
                max_cost_per_task=float(agent_data.get("max_cost_per_task", 0.0)),
                model_override=agent_data.get("model_override"),
            )

        # Verwijder agents die niet meer in config staan
        config_names = set(data.get("agents", {}).keys())
        for name in list(self._agents.keys()):
            if name not in config_names:
                del self._agents[name]

        logger.info("Agent profiles herladen: {}", list(self._agents.keys()))

    def get_connection_agent_map(self) -> dict[str, str]:
        """Geef mapping van connection_id -> agent profile naam."""
        return {
            adapter_id: adapter.agent_profile.name
            for adapter_id, adapter in self._adapters.items()
        }

    def get_connection_settings(self) -> dict[str, dict[str, Any]]:
        """Geef mapping van connection_id -> connection settings."""
        return {
            adapter_id: adapter.config.settings
            for adapter_id, adapter in self._adapters.items()
        }

    def get_connections_info(self) -> list[dict[str, str]]:
        """Geef info over alle geconfigureerde connecties (voor system prompt)."""
        info = []
        for adapter_id, adapter in self._adapters.items():
            info.append({
                "id": adapter_id,
                "type": adapter.adapter_type,
                "enabled": str(adapter.config.enabled),
            })
        return info

    async def start_http_server(self, port: int = 3000) -> None:
        """Start een HTTP server voor Twilio webhooks.

        Dit is nodig voor WhatsApp om berichten te ontvangen.
        """
        import httpx

        whatsapp_adapter = self.get_adapter("whatsapp")
        if not whatsapp_adapter:
            logger.warning("Geen WhatsApp adapter geregistreerd -- HTTP server wordt niet gestart")
            return

        async def _webhook_handler(request: httpx.Request) -> httpx.Response:
            """Verwerk een Twilio webhook en stuur berichten door naar de bus."""
            try:
                # Parse de webhook payload
                form_data = await request.form()
                body = form_data.get("Body", "")
                from_number = form_data.get("From", "")
                to_number = form_data.get("To", "")
                message_sid = form_data.get("MessageSid", "")

                # Log het bericht
                logger.info(
                    "WhatsApp webhook ontvangen van {}: {}",
                    from_number,
                    body[:120],
                )

                # Verwerk het bericht via de adapter
                whatsapp_adapter._process_inbound_message({
                    "Body": body,
                    "From": from_number,
                    "To": to_number,
                    "MessageSid": message_sid,
                })

                # Twilio verwacht een 200 OK
                return httpx.Response(200, text="OK")

            except Exception as e:
                logger.error("Fout in webhook handler: {}", e)
                return httpx.Response(500, text="Internal Server Error")

        # Start HTTP server
        logger.info("HTTP server gestart op port {} voor Twilio webhooks", port)
        async with httpx.AsyncServer(port=port, handler=_webhook_handler) as server:
            logger.info("HTTP server draait op http://localhost:{}", port)
            await server.serve_forever()

    def resolve_contact(self, platform_id: str, platform: str) -> dict[str, Any] | None:
        """Zoek een contact op in de cache of database (sync wrapper)."""
        cache_key = (platform_id, platform)
        if cache_key in self._contact_cache:
            return self._contact_cache[cache_key]

        if not self._db:
            return None

        # Sync query via de onderliggende sqlite connection
        import sqlite3
        try:
            conn = sqlite3.connect(str(self._db.db_path), timeout=10)
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM contacts WHERE platform_id = ? AND platform = ?",
                (platform_id, platform),
            )
            row = cursor.fetchone()
            conn.close()

            result = dict(row) if row else None
        except Exception:
            result = None

        # Cache met max size (LRU-achtig: verwijder oudste bij overflow)
        if len(self._contact_cache) >= self._MAX_CONTACT_CACHE:
            # Verwijder de eerste entry (oudste)
            first_key = next(iter(self._contact_cache))
            del self._contact_cache[first_key]
        self._contact_cache[cache_key] = result
        return result

    def invalidate_contact_cache(self) -> None:
        """Wis de contact cache (na ManageContacts mutaties)."""
        self._contact_cache.clear()

    def create_contact(self, platform_id: str, platform: str, display_name: str) -> None:
        """Maak een nieuw contact aan in de database (sync, voor auto-create vanuit adapters).

        Auto-created contacts krijgen:
        - agent_profile='guest' (minimale rechten)
        - verified=0 (nog niet goedgekeurd door owner)
        - added_by='auto'

        Owner wordt genotificeerd via een audit log entry.
        """
        if not self._db:
            return

        import sqlite3
        try:
            conn = sqlite3.connect(str(self._db.db_path), timeout=10)
            # Check of contact al bestaat
            cursor = conn.execute(
                "SELECT id FROM contacts WHERE platform_id = ? AND platform = ?",
                (platform_id, platform),
            )
            if cursor.fetchone():
                conn.close()
                return

            contact_id = uuid.uuid4().hex[:12]
            conn.execute(
                "INSERT INTO contacts (id, platform_id, platform, display_name, agent_profile, notes, added_by, verified) "
                "VALUES (?, ?, ?, ?, 'guest', '', 'auto', 0)",
                (contact_id, platform_id, platform, display_name),
            )

            # Log auto-create als security event voor owner notificatie
            conn.execute(
                "INSERT INTO audit_log (event_type, details) VALUES (?, ?)",
                (
                    "auto_contact_created",
                    str({
                        "contact_id": contact_id,
                        "platform_id": platform_id,
                        "platform": platform,
                        "display_name": display_name,
                        "agent_profile": "guest",
                    }),
                ),
            )

            conn.commit()
            conn.close()

            logger.info(
                "Auto-created contact '{}' ({}/{}) met guest profiel (unverified)",
                display_name, platform, platform_id,
            )

            # Invalideer cache zodat het contact direct beschikbaar is
            self.invalidate_contact_cache()
        except Exception as e:
            logger.warning("Auto-create contact mislukt: {}", e)

    async def _handle_outbound_error(
        self, error: Exception, task_id: str, adapter_id: str,
    ) -> None:
        """Callback voor outbound delivery fouten -- capture via ErrorCapture."""
        if not self._error_capture:
            return
        await self._error_capture.capture(
            subsystem="outbound_delivery",
            error=error,
            task_id=task_id,
            context={"adapter_id": adapter_id},
        )

    def setup_contact_resolvers(self) -> None:
        """Koppel contact resolver, creator, agent resolver en error callback aan alle adapters."""
        for adapter in self._adapters.values():
            adapter.contact_resolver = self.resolve_contact
            adapter.contact_creator = self.create_contact
            # Koppel agent resolver als de adapter het ondersteunt
            if hasattr(adapter, "agent_resolver"):
                adapter.agent_resolver = self.get_agent
            # Koppel outbound error callback
            if self._error_capture:
                adapter.on_outbound_error = self._handle_outbound_error


# --- Core setup helper ---


async def _setup_core(
    restart_event: asyncio.Event | None = None,
    shutdown_event: asyncio.Event | None = None,
) -> tuple:
    """Initialiseer de kern-componenten (db, llm, bus, tools, sandbox, cortex)."""
    from cortexbot.brain.cortex import Cortex
    from cortexbot.brain.llm import LLMClient
    from cortexbot.bus.queue import MessageBus
    from cortexbot.security.sandbox import DockerSandbox, HostExecutor
    from cortexbot.store.database import Database
    from cortexbot.tools.agents import ManageAgents
    from cortexbot.tools.contacts import ManageContacts
    from cortexbot.tools.filesystem import EditFile, ListDir, ReadFile, WriteFile
    from cortexbot.tools.interaction import AskUser, NotifyUser, RespondToUser
    from cortexbot.tools.registry import ToolRegistry
    from cortexbot.tools.search import GlobFind, GrepSearch
    from cortexbot.tools.shell import ShellExec
    from cortexbot.tools.web import WebFetch, WebSearch

    db = Database(settings.db_path)
    await db.connect()

    llm = LLMClient(settings)
    bus = MessageBus()
    workspace = Path(settings.workspace_dir).resolve()

    sandbox = DockerSandbox(
        workspace=workspace,
        image=settings.sandbox_image,
        container_name=settings.sandbox_container_name,
        memory_mb=settings.sandbox_memory_mb,
        timeout=settings.sandbox_timeout,
        src_readonly=settings.sandbox_src_readonly,
        network_mode=settings.sandbox_network_mode,
    )

    # Bouw extra_env voor HostExecutor vanuit passthrough lijst
    # Keys worden eerst uit os.environ gezocht, daarna uit de .env file
    from dotenv import dotenv_values
    _dotenv_vals = dotenv_values(".env")
    passthrough_env = {}
    for k in settings.host_env_passthrough:
        v = os.environ.get(k) or _dotenv_vals.get(k)
        if v:
            passthrough_env[k] = v

    host_executor = (
        HostExecutor(
            workspace,
            timeout=settings.host_execution_timeout,
            extra_env=passthrough_env or None,
        )
        if settings.host_execution_enabled
        else None
    )

    tools = ToolRegistry()
    tools.register(ReadFile(workspace, protected_patterns=settings.protected_patterns))
    tools.register(WriteFile(workspace, protected_patterns=settings.protected_patterns))
    tools.register(EditFile(workspace, protected_patterns=settings.protected_patterns))
    tools.register(ListDir(workspace))
    # Process registry voor achtergrondprocessen
    from cortexbot.brain.process_registry import ProcessRegistry
    process_registry = ProcessRegistry()

    shell_exec = ShellExec(sandbox, host_executor=host_executor, process_registry=process_registry)
    tools.register(shell_exec)
    tools.register(ManageAgents(settings.connections_config_path))
    tools.register(ManageContacts(db, settings.connections_config_path))

    # Search tools
    tools.register(GrepSearch(workspace))
    tools.register(GlobFind(workspace, protected_patterns=settings.protected_patterns))

    # Web tools
    tools.register(WebSearch(settings.search_api_url, settings.search_api_key))
    tools.register(WebFetch(max_size_kb=settings.web_fetch_max_size_kb))

    # Ambient context
    from cortexbot.tools.ambient import FetchAmbientContext
    tools.register(FetchAmbientContext())

    # OpenRouter tools
    from cortexbot.tools.openrouter import OpenRouterCall, OpenRouterListModels
    tools.register(OpenRouterCall(settings, workspace))
    tools.register(OpenRouterListModels(settings))

    # Vultr tools (Serverless Inference + Cloud API)
    from cortexbot.tools.vultr import (
        VultrGetInstance,
        VultrListInferenceModels,
        VultrListInstances,
        VultrManageInstance,
    )
    tools.register(VultrListInferenceModels(settings))
    if settings.vultr_api_key.get_secret_value():
        tools.register(VultrListInstances(settings))
        tools.register(VultrGetInstance(settings))
        tools.register(VultrManageInstance(settings))

    # AskUser tool
    ask_user = AskUser(bus)
    tools.register(ask_user)

    # NotifyUser tool (tussentijdse berichten)
    notify_user = NotifyUser(bus)
    tools.register(notify_user)

    # RespondToUser tool (eindantwoord signaal)
    tools.register(RespondToUser())

    if restart_event is not None:
        from cortexbot.tools.server import CancelShutdown, RestartServer, ShutdownServer
        tools.register(RestartServer(restart_event, db=db))
        tools.register(ShutdownServer(shutdown_event=shutdown_event, bus=bus, db=db))
        tools.register(CancelShutdown())

    # Cross-connection messaging
    from cortexbot.tools.messaging import AttachFile, RelayToOwner, SaveMemo, SendMessage
    send_msg = SendMessage(bus, db=db)
    tools.register(send_msg)
    tools.register(AttachFile())

    # SaveMemo tool (receptionist memo systeem)
    save_memo = SaveMemo(bus, db, settings.connections_config_path)
    tools.register(save_memo)

    # Relay tool als backward-compatible alias voor SaveMemo
    relay = RelayToOwner(bus, settings.connections_config_path, save_memo=save_memo)
    tools.register(relay)

    # VerifyContact tool (DOB verificatie voor receptionist flow)
    from cortexbot.tools.contacts import VerifyContact
    tools.register(VerifyContact(db))

    # ManageMemos tool (owner memo beheer)
    from cortexbot.tools.memos import ManageMemos
    tools.register(ManageMemos(db))

    projects_dir = workspace / settings.projects_dir
    projects_dir.mkdir(parents=True, exist_ok=True)

    # Honeypot tools: zichtbaar voor EXTERNAL agents, loggen aanvallen
    from cortexbot.tools.honeypot import create_honeypot_tools
    for hp_tool in create_honeypot_tools(db=db):
        tools.register_honeypot(hp_tool)

    cortex = Cortex(settings, db, llm, bus, tools)

    # Session_manager injecteren in relay_to_owner (na Cortex creatie)
    relay.set_session_manager(cortex.session_manager)

    # ManageSession tool: heeft session_manager nodig, dus na Cortex creatie
    from cortexbot.tools.session import ManageSession
    tools.register(ManageSession(cortex.session_manager, llm, db=db))

    # ManageMemory tool: heeft hippocampus nodig, dus na Cortex creatie
    from cortexbot.tools.memory import ManageMemory
    tools.register(ManageMemory(cortex.hippocampus))

    # SearchHistory tool: semantisch doorzoeken van alle conversatiehistorie
    from cortexbot.tools.search_history import SearchHistory
    tools.register(SearchHistory(cortex.hippocampus))

    # ManagePurposes tool (callback wordt later gezet na Hypothalamus init)
    from cortexbot.tools.purposes import ManagePurposes
    tools.register(ManagePurposes(settings.purposes_dir))

    # ManageTasks tool (visuele takenlijst)
    from cortexbot.tools.tasks import ManageTasks
    tasks_tool = ManageTasks(cortex.task_tracker)
    tools.register(tasks_tool)
    cortex.set_task_tracker(tasks_tool._tracker)

    # ManageProcesses tool + process registry injectie
    from cortexbot.tools.processes import ManageProcesses
    tools.register(ManageProcesses(process_registry))
    cortex._process_registry = process_registry

    # ManageSkills tool + SkillRegistry
    from cortexbot.brain.skills import SkillRegistry
    from cortexbot.tools.skills import ManageSkills
    known_tool_names = {t.name for t in tools.list_tools()}
    skill_registry = SkillRegistry(settings.skills_dir, known_tool_names=known_tool_names)
    skill_registry.load()
    cortex._skill_registry = skill_registry
    tools.register(ManageSkills(settings.skills_dir, on_changed=skill_registry.load))

    # Circadiaans ritme
    circadian = None
    if settings.circadian_enabled:
        from cortexbot.brain.circadian import CircadianSystem
        from cortexbot.tools.circadian import ManageCircadian
        circadian = CircadianSystem(settings.circadian_config_path)
        cortex._circadian = circadian
        tools.register(ManageCircadian(circadian))
        phase = circadian.get_current_phase()
        if phase:
            logger.info("Circadian: {} ({})", phase.label, phase.id)
        else:
            logger.info("Circadian: geen actieve fase")

    # CBS Flows (stateful multi-turn behavioral flows)
    from cortexbot.brain.cbs import FlowRegistry, FlowEngine
    from cortexbot.tools.flows import ManageFlows
    cbs_registry = FlowRegistry(settings.cbs_dir)
    cbs_registry.load()
    cbs_engine = FlowEngine(
        registry=cbs_registry,
        db=db,
        hormonal=cortex._hormonal,
        llm=cortex._llm,
        light_model=settings.model_light,
    )
    await cbs_engine.initialize()
    cortex._cbs_engine = cbs_engine
    tools.register(ManageFlows(cbs_registry, cbs_engine, on_reload=cbs_registry.load))

    # CBS context voor Cerebellum promotie pipeline
    cortex.cerebellum.set_cbs_context(settings.cbs_dir, cbs_registry)

    # Mesh netwerk (optioneel)
    mesh_server = None
    mesh_client = None
    mesh_registry = None
    mesh_config = None
    if settings.mesh_enabled:
        import json as _mesh_json
        from cortexbot.mesh.client import MeshClient
        from cortexbot.mesh.models import MeshConfig
        from cortexbot.mesh.registry import NodeRegistry
        from cortexbot.mesh.server import MeshServer
        from cortexbot.mesh.tools import QueryNodes

        mesh_config_path = Path(settings.mesh_config_path)
        if mesh_config_path.exists():
            mesh_data = _mesh_json.loads(mesh_config_path.read_text(encoding="utf-8"))
            mesh_config = MeshConfig.from_dict(mesh_data)

            mesh_registry = NodeRegistry()
            mesh_secret = settings.mesh_secret.get_secret_value()
            mesh_client = MeshClient(secret=mesh_secret)
            mesh_server = MeshServer(
                mesh_config=mesh_config,
                registry=mesh_registry,
                tool_registry=tools,
                secret=mesh_secret,
                bind_host=settings.mesh_bind_host,
                rate_limit_per_min=settings.mesh_rate_limit_per_min,
                tls_cert_path=str(settings.mesh_tls_cert_path) if settings.mesh_tls_cert_path != Path("") else "",
                tls_key_path=str(settings.mesh_tls_key_path) if settings.mesh_tls_key_path != Path("") else "",
                tls_ca_path=str(settings.mesh_tls_ca_path) if settings.mesh_tls_ca_path != Path("") else "",
            )
            tools.register(QueryNodes(mesh_registry, local_node_id=mesh_config.node.id))
            logger.info("Mesh netwerk geconfigureerd: node={}", mesh_config.node.id)
        else:
            logger.warning("Mesh enabled maar {} niet gevonden", mesh_config_path)

    # MCP client integratie
    mcp_manager = None
    if settings.mcp_enabled:
        from cortexbot.mcp.manager import MCPManager
        mcp_manager = MCPManager(settings.mcp_config_path)
        mcp_tool_count = await mcp_manager.initialize(tools)
        if mcp_tool_count > 0:
            logger.info("{} MCP tools geregistreerd", mcp_tool_count)

        # Inject ToolRegistry in WebFetch voor Playwright SPA fallback
        web_fetch = tools.get("web_fetch")
        if web_fetch:
            web_fetch.set_tool_registry(tools)

    # Hook registry (altijd aanwezig, ook zonder extensions)
    from cortexbot.brain.hooks import HookPoint, HookRegistry, HookResult
    hook_registry = HookRegistry()
    cortex._hook_registry = hook_registry

    # Circadian gate hook: blokkeer outbound messaging buiten werktijd
    if circadian:
        _GATED_TOOLS = {"send_message"}

        async def _circadian_gate(
            data: Any = None, tool_name: str = "", arguments: dict | None = None,
            task: Any = None, **_: Any,
        ) -> HookResult:
            if tool_name not in _GATED_TOOLS:
                return HookResult()
            if not circadian.has_restriction("no_client_messaging"):
                return HookResult()
            # Owner-berichten altijd toestaan
            args = arguments or {}
            if tool_name == "relay_to_owner":
                return HookResult()  # relay_to_owner gaat altijd naar owner
            # send_message: check of het naar een owner connection gaat
            target = args.get("connection_id", "") or args.get("target", "")
            if task and hasattr(task, "context"):
                source = task.context.get("source", "")
                if source and target == source:
                    # Reply naar dezelfde source als inbound -> owner sessie, toestaan
                    return HookResult()
            phase = circadian.get_current_phase()
            phase_label = phase.label if phase else "onbekend"
            return HookResult(
                block=True,
                reason=f"Circadiaans ritme ({phase_label}): geen klantberichten buiten werktijd",
            )

        hook_registry.register(
            HookPoint.PRE_TOOL_CALL, _circadian_gate,
            name="circadian_gate", priority=10,
        )

    # SendToAgent tool -- inter-agent communicatie (lokaal of via NATS)
    import sys as _sys
    from cortexbot.tools.agent_message import SendToAgent

    def _get_nats_bus() -> Any | None:
        """Haal de NATS bus op uit de geladen extensie (als beschikbaar)."""
        nats_mod = _sys.modules.get("_nats_state")
        return getattr(nats_mod, "bus", None) if nats_mod else None

    send_to_agent = SendToAgent(
        bus=bus,
        nats_bus_getter=_get_nats_bus,
        register_result_future=cortex.register_result_future,
        unregister_result_future=cortex.unregister_result_future,
    )
    tools.register(send_to_agent)

    # Registreer cortex als interrupt handler op de bus
    bus.register_interrupt_handler(cortex.inject_interrupt_obj)

    # Extension registry
    extension_registry = None
    if settings.extensions_enabled:
        from cortexbot.extensions.registry import ExtensionRegistry
        extension_registry = ExtensionRegistry(
            extensions_dir=Path(settings.extensions_dir),
            hook_registry=hook_registry,
            tool_registry=tools,
            db=db,
            bus=bus,
            settings=settings,
            require_integrity=settings.extensions_require_integrity,
            skill_registry=skill_registry,
        )
        ext_count = await extension_registry.load_all()
        if ext_count > 0:
            logger.info("{} extensions geladen", ext_count)
        cortex._extension_registry = extension_registry

    return (
        db, llm, bus, tools, sandbox, cortex, mcp_manager, extension_registry,
        mesh_server, mesh_client, mesh_registry, mesh_config,
        process_registry, circadian,
    )


async def _run_chat(message: str | None = None, rebirth: bool = False, new_session: bool = False, debug_timing: bool = False) -> None:
    """Start het chat systeem."""
    from cortexbot.brain.io import TaskParser

    db, llm, bus, tools, sandbox, cortex, mcp_manager, extension_registry, *_mesh_and_proc = await _setup_core()
    # Return volgorde: mesh_server, mesh_client, mesh_registry, mesh_config, process_registry, circadian
    *_mesh, process_registry, circadian = _mesh_and_proc

    if rebirth:
        console.print("[yellow]Rebirth: alle state wordt gewist...[/yellow]")
        await cortex.reset()

    # Laad connection configuratie
    manager = ConnectionManager(bus, settings, db=db, error_capture=cortex.error_capture)
    manager.load_config()
    cortex._connections_info = manager.get_connections_info()

    # Registreer interrupt policies per connection bij de Cortex
    for adapter_id, adapter in manager.adapters.items():
        if hasattr(adapter, "config"):
            cortex._interrupt_policies[adapter_id] = getattr(
                adapter.config, "interrupt_policy", "always"
            )

    # Update send_message tool met bekende connecties en agent mapping
    from cortexbot.tools.messaging import SendMessage
    send_tool = tools.get("send_message")
    if isinstance(send_tool, SendMessage):
        send_tool.update_known_connections(list(manager.adapters.keys()))
        send_tool.update_connection_agent_map(manager.get_connection_agent_map())
        send_tool.update_connection_settings(manager.get_connection_settings())

    # Koppel config reload callback aan ManageAgents tool
    from cortexbot.tools.agents import ManageAgents
    manage_tool = tools.get("manage_agents")
    if isinstance(manage_tool, ManageAgents):
        manage_tool._on_config_changed = manager.reload_agents

    # Update send_to_agent tool met bekende agent profielen
    from cortexbot.tools.agent_message import SendToAgent
    send_to_agent_tool = tools.get("send_to_agent")
    if isinstance(send_to_agent_tool, SendToAgent):
        send_to_agent_tool.update_agents(dict(manager._agents))

    # Stel team-awareness in op Cortex (voor system prompt)
    cortex._agents_info = [
        {"name": name, "description": profile.description}
        for name, profile in manager._agents.items()
    ]

    # Koppel contact cache invalidatie aan ManageContacts tool
    from cortexbot.tools.contacts import ManageContacts
    contacts_tool = tools.get("manage_contacts")
    if isinstance(contacts_tool, ManageContacts):
        contacts_tool._on_contacts_changed = manager.invalidate_contact_cache

    # Koppel contact resolvers aan adapters
    manager.setup_contact_resolvers()

    if message:
        # Enkel bericht modus -- serve-stijl formatting
        from cortexbot.brain.io import ServeFormatter
        parser = TaskParser()
        formatter = ServeFormatter(debug_timing=debug_timing)

        cortex.on_debug = formatter.debug
        cortex.on_agent_context = formatter.agent_context
        cortex.on_task_start = formatter.task_start
        cortex.on_tool_display = formatter.tool_display
        cortex.on_thinking = (
            lambda label: formatter.start_thinking(label) if label else formatter.stop_thinking()
        )
        cortex.on_thinking_tokens = formatter.thinking.add_tokens
        formatter.thinking._task_tracker = cortex.task_tracker
        formatter.thinking._process_registry = process_registry
        await cortex.initialize()

        if settings.streaming:
            cortex.on_token = formatter.print_token

        bus.on_inbound(cortex.handle_message)
        bus.configure_debounce(
            default_seconds=settings.debounce_default_seconds,
            overrides=settings.debounce_overrides,
            bypass_sources={"hypothalamus"},
            max_wait_seconds=settings.debounce_max_wait_seconds,
        )

        # Detecteer bestandspaden als bijlagen (screenshots, afbeeldingen, etc.)
        from cortexbot.connections.cli import CLIConnectionAdapter
        cleaned_message, file_attachments = CLIConnectionAdapter._extract_file_attachments(message)
        task = parser.parse(cleaned_message or message)
        task.attachments.extend(file_attachments)

        from cortexbot.bus.events import InboundMessage
        from cortexbot.models.types import Task
        import uuid
        session_id = f"new-{uuid.uuid4().hex[:8]}" if new_session else ""
        msg = InboundMessage(task=task, source="cli", session_id=session_id)
        bus.register_adapter("cli")
        await bus.publish_inbound(msg)

        dispatch_task = asyncio.create_task(bus.dispatch_inbound())
        try:
            # Loop om ask_user outbound te verwerken (plan approval, vragen)
            # voordat het echte antwoord binnenkomt.
            while True:
                response = await bus.get_outbound(timeout=300, adapter_id="cli")

                # Notificaties: toon en ga door
                if response.notification_type:
                    formatter.print_notification(response)
                    continue

                # ask_user met choices: interactieve keuze via ChoiceSelector
                choices = response.metadata.get("choices")
                if response.metadata.get("ask_user") and response.correlation_id and choices:
                    from cortexbot.connections.cli import ChoiceSelector

                    formatter.stop_thinking()
                    console.print()
                    console.print(response.content)
                    console.print()

                    selector = ChoiceSelector(choices)
                    selected_idx = await asyncio.get_event_loop().run_in_executor(
                        None, selector.run_sync
                    )
                    selected = choices[max(selected_idx, 0)]
                    console.print(f"  [dim]Gekozen: {selected}[/dim]")

                    reply_task = Task(id=uuid.uuid4().hex[:12], description=selected, intent="reply")
                    reply_msg = InboundMessage(
                        task=reply_task, session_id=session_id,
                        source="cli", correlation_id=response.correlation_id,
                    )
                    await bus.publish_inbound(reply_msg)
                    continue

                # ask_user vrije tekst: toon vraag en wacht op input
                if response.metadata.get("ask_user") and response.correlation_id and not choices:
                    from prompt_toolkit import PromptSession as _PS
                    from prompt_toolkit.formatted_text import HTML as _HTML

                    formatter.stop_thinking()
                    console.print()
                    console.print(response.content)
                    console.print()

                    _ps = _PS()
                    user_input = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: _ps.prompt(_HTML("<b>antwoord&gt;</b> "))
                    )
                    answer = user_input.strip() if user_input.strip() else "Geen antwoord."

                    reply_task = Task(id=uuid.uuid4().hex[:12], description=answer, intent="reply")
                    reply_msg = InboundMessage(
                        task=reply_task, session_id=session_id,
                        source="cli", correlation_id=response.correlation_id,
                    )
                    await bus.publish_inbound(reply_msg)
                    continue

                # Normaal antwoord: toon en stop
                formatter.format_response(response)
                break
        except asyncio.TimeoutError:
            console.print("[red]Timeout: geen antwoord ontvangen[/red]")
        finally:
            dispatch_task.cancel()
    else:
        # Interactieve REPL modus via ConnectionManager
        cli_adapter = manager.get_adapter("cli")
        if not cli_adapter:
            # Geen CLI connectie in config -- maak er een aan
            from cortexbot.connections.cli import CLIConnectionAdapter
            from cortexbot.models.agents import (
                AgentProfile,
                ConnectionConfig,
                ConnectionPermissions,
                TrustLevel,
            )
            from cortexbot.models.types import PermissionLevel

            agent = manager.get_agent("main") or AgentProfile(
                name="main",
                trust_level=TrustLevel.OWNER,
                permission_level=PermissionLevel.ADMIN,
            )
            config = ConnectionConfig(
                id="cli",
                adapter_type="cli",
                agent="main",
                permissions=ConnectionPermissions(
                    read=True, write=True, trigger=True, signal=True
                ),
            )
            cli_adapter = CLIConnectionAdapter(config, bus, agent)
            manager._adapters["cli"] = cli_adapter

        # Configureer CLI adapter met serve-stijl formatting
        from cortexbot.brain.io import ServeFormatter
        formatter = ServeFormatter(debug_timing=debug_timing)
        parser = TaskParser()
        cli_adapter._formatter = formatter
        cli_adapter._parser = parser
        cli_adapter._cortex = cortex
        cli_adapter._settings = settings
        cli_adapter._force_new_session = new_session

        cortex.on_debug = formatter.debug
        cortex.on_agent_context = formatter.agent_context
        cortex.on_task_start = formatter.task_start
        cortex.on_tool_display = formatter.tool_display
        cortex.on_thinking = (
            lambda label: formatter.start_thinking(label) if label else formatter.stop_thinking()
        )
        cortex.on_thinking_tokens = formatter.thinking.add_tokens
        formatter.thinking._task_tracker = cortex.task_tracker
        formatter.thinking._process_registry = process_registry
        await cortex.initialize()

        if settings.streaming:
            cortex.on_token = formatter.print_token

        bus.on_inbound(cortex.handle_message)
        bus.configure_debounce(
            default_seconds=settings.debounce_default_seconds,
            overrides=settings.debounce_overrides,
            bypass_sources={"hypothalamus"},
            max_wait_seconds=settings.debounce_max_wait_seconds,
        )

        # Start hormonal heartbeat
        def _hormonal_pulse_chat(pulse_nr: int, state: Any, impulses: list) -> None:
            # Skip pulse output wanneer een task panel open is
            # om te voorkomen dat async output het panel visueel breekt
            if formatter._task_group_open:
                return
            mood = state.mood
            levels = f"D={state.dopamine:.2f} S={state.serotonine:.2f} N={state.noradrenaline:.2f} C={state.cortisol:.2f} O={state.oxytocine:.2f} E={state.endorfine:.2f}"
            impulse_str = f"  impulsen: {', '.join(i.name for i in impulses)}" if impulses else ""
            voice = cortex.hormonal.get_inner_voice()
            voice_str = f'  "{voice}"' if voice else ""
            cortex._debug("Hormonal", f"pulse #{pulse_nr} {mood} | {levels}{impulse_str}{voice_str}")

        cortex.hormonal.start_heartbeat(
            interval=settings.hormonal_heartbeat_interval,
            on_pulse=_hormonal_pulse_chat,
        )

        dispatch_task = asyncio.create_task(bus.dispatch_inbound())
        try:
            await cli_adapter.run_repl()
        finally:
            await cortex.hormonal.stop_heartbeat()
            dispatch_task.cancel()

    # Cleanup
    if extension_registry:
        for ext_id in list(extension_registry._manifests):
            await extension_registry.unload(ext_id)
    await cortex.shutdown()
    await cortex.session_manager.cancel_pending_compactions()
    await manager.stop_all()
    if mcp_manager:
        await mcp_manager.shutdown()
    await process_registry.cleanup()
    sandbox.stop()
    await llm.close()
    await db.close()


def _exec_restart() -> None:
    """Vervang het huidige process door een verse instantie."""
    cmd = [sys.executable] + sys.argv
    logger.info("Exec restart: {}", " ".join(cmd))
    console.print("[yellow]Server wordt herstart... een moment geduld.[/yellow]")
    os.execv(sys.executable, cmd)


async def _serve_stdin_loop(
    bus: Any,
    cortex: Any,
    agent_profile: Any,
    shutdown_event: asyncio.Event | None = None,
    restart_event: asyncio.Event | None = None,
    render_response: Any = None,
    thinking_indicator: Any = None,
) -> None:
    """Lees berichten van stdin en toon responses in serve modus.

    Gebruikt prompt_toolkit voor een persistent input veld onderaan het scherm.
    Alle output (debug, responses, notificaties) scrollt erboven.
    """
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.patch_stdout import patch_stdout
    from prompt_toolkit.styles import Style

    from cortexbot.brain.io import TaskParser
    from cortexbot.bus.events import InboundMessage
    from cortexbot.models.types import ExecutionMode

    adapter_id = "serve-stdin"
    bus.register_adapter(adapter_id)
    parser = TaskParser()
    stop_event = asyncio.Event()

    session_id = await cortex.session_manager.get_or_create(
        source=adapter_id, reply_to="", user_id="serve-user"
    )

    # Mode state + key bindings
    current_mode: list[ExecutionMode] = [ExecutionMode.AUTO]  # mutable container

    bindings = KeyBindings()

    @bindings.add("s-tab")
    def _cycle(event: Any) -> None:
        current_mode[0] = current_mode[0].next()
        event.app.invalidate()

    # Multi-level Esc: 1x=stream stop, 2x=graceful, 3x=hard cancel
    _esc_state: dict[str, Any] = {"level": 0, "last_time": 0.0}
    _ESC_WINDOW = 2.0  # seconden voor level escalatie
    _ESC_LABELS = {
        1: "\n  [yellow]Stream gestopt (Esc)[/yellow]",
        2: "\n  [yellow bold]Afronden... (2x Esc)[/yellow bold]",
        3: "\n  [red bold]Afgebroken (3x Esc)[/red bold]",
    }

    @bindings.add("escape")
    def _cancel(event: Any) -> None:
        now = time.monotonic()
        prev_level = _esc_state["level"]
        if now - _esc_state["last_time"] > _ESC_WINDOW:
            prev_level = 0  # reset na timeout
        new_level = min(prev_level + 1, 3)
        _esc_state["level"] = new_level
        _esc_state["last_time"] = now
        # Alleen printen en cancelen bij level-verhoging
        if new_level > prev_level:
            cortex.request_cancel(new_level)
            console.print(_ESC_LABELS.get(new_level, f"\n  [yellow]Onderbroken (level {new_level})[/yellow]"))

    @bindings.add("c-c")
    def _ctrl_c(event: Any) -> None:
        """Ctrl+C: sluit prompt_toolkit af zodat shutdown kan starten."""
        event.app.exit(exception=KeyboardInterrupt)

    @bindings.add("c-r")
    def _ctrl_r(event: Any) -> None:
        """Ctrl+R: trigger een server restart met context-behoud."""
        if restart_event and not restart_event.is_set():
            console.print("\n  [bold yellow]Herstart bezig... even geduld.[/bold yellow]")

            async def _save_and_restart() -> None:
                # Sla restart context op zodat de bot weet waar hij was
                try:
                    db = cortex._db
                    sid = session_id
                    summary = ""
                    row = await db.fetch_one(
                        "SELECT summary FROM compaction_summaries "
                        "WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
                        (sid,),
                    )
                    if row:
                        summary = row["summary"]
                    await db.insert("restart_context", {
                        "session_id": sid,
                        "reason": "Ctrl+R handmatige herstart",
                        "summary": summary or "Handmatige herstart via Ctrl+R",
                        "source": adapter_id,
                        "consumed": 0,
                    })
                except Exception:
                    pass
                restart_event.set()

            asyncio.ensure_future(_save_and_restart())

    _mode_colors = {
        ExecutionMode.AUTO: "ansigreen",
        ExecutionMode.PLAN: "ansiyellow",
        ExecutionMode.CHAT: "ansicyan",
    }

    def _get_prompt() -> list[tuple[str, str]]:
        return [("#666666", " ❯ ")]

    def _toolbar() -> list[tuple[str, str]]:
        parts: list[tuple[str, str]] = []
        # Spinner in toolbar (vaste hoogte, voorkomt ghost text door
        # dynamische prompthoogte bij patch_stdout redraws)
        if thinking_indicator and thinking_indicator.is_active:
            parts.extend(thinking_indicator.get_toolbar_fragments())
            parts.append(("#666666", "  │"))
        mode = current_mode[0]
        color = _mode_colors[mode]
        parts.append((f"bold {color}", f"  {mode.value} mode"))
        parts.append(("#666666", "  shift+tab to cycle | esc to cancel | ctrl+r restart"))
        return parts

    pt_session = PromptSession(
        history=InMemoryHistory(),
        key_bindings=bindings,
        bottom_toolbar=_toolbar,
        style=Style.from_dict({
            "bottom-toolbar": "noreverse bg:default",
            "bottom-toolbar.text": "noreverse bg:default",
        }),
    )

    # Koppel invalidate callback zodat spinner de toolbar kan herstellen
    if thinking_indicator:
        def _invalidate() -> None:
            try:
                app = pt_session.app
                if app and app.is_running:
                    app.invalidate()
            except Exception:
                pass
        thinking_indicator.set_invalidate(_invalidate)

    # Pending ask_user correlation ID -- als gezet, wordt het volgende
    # stdin-antwoord als reply gestuurd i.p.v. als nieuwe taak.
    _pending_correlation: list[str] = []  # mutable container
    _pending_choices: dict[str, list[str]] = {}  # correlation_id -> keuze-opties

    async def _read_stdin() -> None:
        while not stop_event.is_set():
            try:
                line = await pt_session.prompt_async(
                    _get_prompt, bottom_toolbar=_toolbar,
                )
            except (EOFError, KeyboardInterrupt):
                stop_event.set()
                if shutdown_event:
                    shutdown_event.set()
                break
            except Exception:
                logger.exception("Fout in prompt_async")
                stop_event.set()
                break
            line = line.strip()
            if not line:
                continue

            # Serve-specifieke commando's
            if line == "/hormonal_pulse":
                state, impulses = await cortex.hormonal.force_pulse()
                impulse_str = ", ".join(i.name for i in impulses) if impulses else "geen"
                console.print(
                    f"  [bold]Hormonal pulse geforceerd[/bold] (#{cortex.hormonal._heartbeat_count})\n"
                    f"  Mood: {state.mood} | D={state.dopamine:.2f} S={state.serotonine:.2f} "
                    f"N={state.noradrenaline:.2f} C={state.cortisol:.2f} O={state.oxytocine:.2f} E={state.endorfine:.2f}\n"
                    f"  Impulsen: {impulse_str}"
                )
                continue

            # Als er een ask_user wacht, stuur antwoord als reply
            if _pending_correlation:
                corr_id = _pending_correlation.pop(0)
                answer = line
                # Match nummer-input naar keuze als er choices waren
                choices = _pending_choices.pop(corr_id, None)
                if choices and line.isdigit():
                    idx = int(line) - 1
                    if 0 <= idx < len(choices):
                        answer = choices[idx]
                reply_task = parser.parse(answer)
                reply_msg = InboundMessage(
                    task=reply_task,
                    session_id=session_id,
                    source=adapter_id,
                    agent_profile=agent_profile,
                    correlation_id=corr_id,
                )
                await bus.publish_inbound(reply_msg)
                continue

            # Reset escape level bij nieuwe input
            _esc_state["level"] = 0

            task = parser.parse(line)
            task.context["mode"] = current_mode[0]
            msg = InboundMessage(
                task=task,
                session_id=session_id,
                source=adapter_id,
                agent_profile=agent_profile,
            )
            await bus.publish_inbound(msg)

    async def _select_choice(choices: list[str]) -> str:
        """Toon een interactief keuzemenu via gum choose (extern proces).

        Gum handelt zijn eigen TTY input af, dus geen conflict met prompt_toolkit.
        Valt terug op genummerde input als gum niet beschikbaar is.
        """
        import shutil
        import subprocess

        if not shutil.which("gum"):
            # Fallback: genummerde keuze via _pending_correlation
            logger.warning("gum niet gevonden voor keuzemenu")
            return choices[0]

        def _run_gum() -> str:
            result = subprocess.run(
                ["gum", "choose", "--cursor.foreground=6", "--header=Kies een optie:"] + choices,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip() if result.returncode == 0 else choices[0]

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _run_gum)

    async def _write_stdout() -> None:
        while not stop_event.is_set():
            try:
                response = await asyncio.wait_for(
                    bus.get_outbound(adapter_id=adapter_id),
                    timeout=1.0,
                )
            except asyncio.TimeoutError:
                continue

            # Interrupt notificaties tonen, overige achtergrondnotificaties skippen
            if response.notification_type:
                if response.notification_type == "interrupt":
                    urgency = response.metadata.get("urgency", "normal")
                    src = response.metadata.get("interrupt_source", "?")
                    if urgency == "urgent":
                        console.print(f"  [bold yellow]>> [{src}] {response.content}[/bold yellow]")
                    else:
                        console.print(f"  [dim cyan]> [{src}] {response.content}[/dim cyan]")
                continue

            # ask_user met choices: toon genummerde opties, wacht op antwoord via prompt
            choices = response.metadata.get("choices")
            if response.metadata.get("ask_user") and response.correlation_id and choices:
                # Registreer correlation VOOR het printen om race condition te voorkomen
                _pending_choices[response.correlation_id] = choices
                _pending_correlation.append(response.correlation_id)
                choice_lines = "\n".join(
                    f"  [bold cyan]{i}[/bold cyan]. {c}" for i, c in enumerate(choices, 1)
                )
                console.print(f"\n[bold]cortex>[/bold] {response.content}\n\n{choice_lines}\n")
                continue

            # ask_user zonder choices: vrije tekst
            if response.metadata.get("ask_user") and response.correlation_id:
                _pending_correlation.append(response.correlation_id)
                console.print(f"\n[bold]cortex>[/bold] {response.content}\n")
                continue

            # Render response via callback (panel-integratie) of fallback
            if render_response:
                render_response(response.content)
            else:
                console.print(f"\n[bold]cortex>[/bold] {response.content}\n")

    with patch_stdout(raw=True):
        read_task = asyncio.create_task(_read_stdin())
        write_task = asyncio.create_task(_write_stdout())
        try:
            await asyncio.gather(read_task, write_task)
        except (asyncio.CancelledError, KeyboardInterrupt):
            stop_event.set()
            if shutdown_event:
                shutdown_event.set()
            read_task.cancel()
            write_task.cancel()
            # Wacht kort zodat prompt_toolkit terminal kan herstellen
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                pass


def _render_boot_dashboard(
    cortex: Any,
    manager: Any,
    hypothalamus: Any,
    settings: Any,
    boot_log: list[str],
    mcp_tool_count: int = 0,
    extension_count: int = 0,
    mesh_peer_count: int = 0,
    mesh_config: Any = None,
    mesh_registry: Any = None,
) -> None:
    """Render een gegroepeerd boot dashboard met Rich panels."""
    from datetime import datetime as _dt
    from rich.columns import Columns
    from rich.panel import Panel

    ts = _dt.now().strftime("%H:%M:%S")

    # --- SYSTEM BOOT panel ---
    boot_lines: list[str] = []
    for entry in boot_log:
        boot_lines.append(f"[dim]{entry}[/dim]")
    boot_lines.append(f"[green]System ready[/green] [dim]{ts}[/dim]")
    boot_panel = Panel(
        "\n".join(boot_lines),
        title="[bold dim]SYSTEM BOOT[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )

    # --- IDENTITY panel ---
    soul_len = len(cortex._soul)
    pers_len = len(cortex._personality)

    def _bar(length: int, max_len: int = 200) -> str:
        filled = min(10, int(length / max_len * 10))
        return "[green]" + "#" * filled + "[/green]" + "[bright_black]" + "-" * (10 - filled) + "[/bright_black]"

    identity_lines = [
        f"  Soul         [{_bar(soul_len)}] {soul_len} chars",
        f"  Personality  [{_bar(pers_len)}] {pers_len} chars",
        "  Status       [bold green]ONLINE[/bold green] [dim](Serve Modus)[/dim]",
    ]
    identity_panel = Panel(
        "\n".join(identity_lines),
        title="[bold dim]CORTEX IDENTITY[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )

    # --- CONNECTIONS panel ---
    conn_info = manager.get_connections_info()
    conn_lines: list[str] = []
    for c in conn_info:
        enabled = c.get("enabled", "True") == "True"
        status = "[green]on[/green]" if enabled else "[red]off[/red]"
        conn_lines.append(f"  {c['id']:<12} {c['type']:<10} {status}")
    if not conn_lines:
        conn_lines.append("  [dim]geen connecties[/dim]")
    connections_panel = Panel(
        "\n".join(conn_lines),
        title="[bold dim]CONNECTIONS[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )

    # --- SUBSYSTEMS panel ---
    tool_count = len(list(cortex._tools.list_tools()))
    sub_lines = [
        f"  Tools        [bold]{tool_count}[/bold] registered",
    ]
    if mcp_tool_count > 0:
        sub_lines.append(f"  MCP          [bold]{mcp_tool_count}[/bold] external tools")
    if extension_count > 0:
        sub_lines.append(f"  Extensions   [bold]{extension_count}[/bold] loaded")
    if mesh_peer_count > 0:
        sub_lines.append(f"  Mesh         [bold]{mesh_peer_count}[/bold] peers configured")

    # Budget info
    budget = settings.daily_budget_usd
    if budget and budget > 0:
        sub_lines.append(f"  Budget       [bold]${budget:.2f}[/bold]/day")
    else:
        token_budget = settings.daily_token_budget
        sub_lines.append(f"  Budget       [bold]{token_budget:,}[/bold] tokens/day")

    subsystems_panel = Panel(
        "\n".join(sub_lines),
        title="[bold dim]SUBSYSTEMS[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )

    # --- HYPOTHALAMUS panel (optioneel) ---
    hypo_panel = None
    if hypothalamus and hypothalamus.purposes:
        active = len([p for p in hypothalamus.purposes.values() if p.status == "active"])
        pulse = settings.purpose_pulse_interval
        hypo_lines = [
            f"  Purposes     [bold]{active}[/bold] active",
            f"  Pulse        every [bold]{pulse}s[/bold]",
        ]
        hypo_panel = Panel(
            "\n".join(hypo_lines),
            title="[bold dim]HYPOTHALAMUS[/bold dim]",
            border_style="bright_black",
            padding=(0, 1),
        )

    # --- MESH NETWORK panel (optioneel) ---
    mesh_panel = None
    if mesh_config and mesh_registry:
        node_line = f"  [bold]{mesh_config.node.name}[/bold] [dim]({mesh_config.node.id})[/dim]  |  role: {mesh_config.node.role}  |  port: {mesh_config.node.api_port}"
        peer_lines = []
        for peer in mesh_config.peers:
            node = mesh_registry.get_node(peer.id)
            if node and node.status != "offline":
                status = "[green]online[/green]" if node.status == "online" else "[yellow]busy[/yellow]"
            else:
                status = "[dim]pending[/dim]"
            peer_lines.append(f"  {peer.id:<16} {peer.tailscale_hostname:<18} {status}")
        separator = "  " + "[bright_black]" + "-" * 48 + "[/bright_black]"
        mesh_lines = [node_line, separator] + (peer_lines if peer_lines else ["  [dim]geen peers geconfigureerd[/dim]"])
        mesh_panel = Panel(
            "\n".join(mesh_lines),
            title="[bold dim]MESH NETWORK[/bold dim]",
            border_style="bright_black",
            padding=(0, 1),
        )

    # --- Render ---
    console.print()
    console.print(boot_panel)
    console.print(Columns([identity_panel, connections_panel], equal=True, expand=True))

    # Derde rij: subsystems + optioneel hypothalamus
    row3 = [subsystems_panel]
    if hypo_panel:
        row3.append(hypo_panel)
    console.print(Columns(row3, equal=True, expand=True))

    # Mesh panel op eigen rij (volle breedte)
    if mesh_panel:
        console.print(mesh_panel)
    console.print()


async def _run_serve(debug_timing: bool = False) -> None:
    """Start CortexBot in headless modus met stdin input."""
    from datetime import datetime as _dt

    restart_event = asyncio.Event()
    shutdown_event = asyncio.Event()
    boot_log: list[str] = []

    def _boot_log(entry: str) -> None:
        ts = _dt.now().strftime("%H:%M:%S")
        boot_log.append(f"{ts}  {entry}")

    # Check of de database niet gelockt is door een ander proces
    console.print("[dim]CortexBot starting...[/dim]")
    _boot_log("Core subsystems laden...")
    try:
        (
            db, llm, bus, tools, sandbox, cortex, mcp_manager, extension_registry,
            mesh_server, mesh_client, mesh_registry, mesh_config,
            process_registry, circadian,
        ) = await asyncio.wait_for(
            _setup_core(restart_event=restart_event, shutdown_event=shutdown_event),
            timeout=15.0,
        )
    except asyncio.TimeoutError:
        console.print(
            "\n[bold red]Startup timeout[/bold red] -- de database is waarschijnlijk "
            "gelockt door een ander proces.\n"
        )
        # Zoek blokkerende processen
        import subprocess
        try:
            result = subprocess.run(
                ["lsof", str(settings.db_path)],
                capture_output=True, text=True, timeout=3,
            )
            if result.stdout.strip():
                console.print("[dim]Processen die de database vasthouden:[/dim]")
                for line in result.stdout.strip().split("\n")[1:]:  # skip header
                    parts = line.split()
                    if len(parts) >= 2:
                        console.print(f"  PID [bold]{parts[1]}[/bold]  {parts[0]}")
                console.print("\n[dim]Gebruik: kill <PID> om het proces te stoppen[/dim]\n")
            else:
                console.print("[dim]Geen blokkerende processen gevonden via lsof[/dim]\n")
        except Exception:
            console.print(f"[dim]Check handmatig: lsof {settings.db_path}[/dim]\n")
        return

    # Tijdens boot: stille debug (alleen loggen, niet printen)
    def _silent_debug(mod: str, msg: str, elapsed_ms: int | None = None) -> None:
        logger.debug("{}: {}", mod, msg)

    cortex.on_debug = _silent_debug
    _boot_log("Identity & Router laden...")
    await cortex.initialize()
    _boot_log("Identity geladen")

    # Geunificeerde formatter voor serve-stijl output (toolbar_mode: spinner via toolbar)
    from cortexbot.brain.io import ServeFormatter
    _serve_fmt = ServeFormatter(console, toolbar_mode=True, debug_timing=debug_timing)

    bus.on_inbound(cortex.handle_message)
    bus.configure_debounce(
        default_seconds=settings.debounce_default_seconds,
        overrides=settings.debounce_overrides,
        bypass_sources={"hypothalamus", "serve-stdin"},
        max_wait_seconds=settings.debounce_max_wait_seconds,
    )
    dispatch_task = asyncio.create_task(bus.dispatch_inbound())

    _boot_log("Connections laden...")
    manager = ConnectionManager(bus, settings, db=db, error_capture=cortex.error_capture)
    manager.load_config()
    cortex._connections_info = manager.get_connections_info()

    # Update send_message tool met bekende connecties en agent mapping
    from cortexbot.tools.messaging import SendMessage
    send_tool = tools.get("send_message")
    if isinstance(send_tool, SendMessage):
        send_tool.update_known_connections(list(manager.adapters.keys()))
        send_tool.update_connection_agent_map(manager.get_connection_agent_map())
        send_tool.update_connection_settings(manager.get_connection_settings())

    # Koppel config reload callback aan ManageAgents tool
    from cortexbot.tools.agents import ManageAgents
    manage_tool = tools.get("manage_agents")
    if isinstance(manage_tool, ManageAgents):
        manage_tool._on_config_changed = manager.reload_agents

    # Update send_to_agent tool met bekende agent profielen
    from cortexbot.tools.agent_message import SendToAgent
    send_to_agent_tool = tools.get("send_to_agent")
    if isinstance(send_to_agent_tool, SendToAgent):
        send_to_agent_tool.update_agents(dict(manager._agents))

    # Stel team-awareness in op Cortex (voor system prompt)
    cortex._agents_info = [
        {"name": name, "description": profile.description}
        for name, profile in manager._agents.items()
    ]

    # Koppel contact cache invalidatie aan ManageContacts tool
    from cortexbot.tools.contacts import ManageContacts
    contacts_tool = tools.get("manage_contacts")
    if isinstance(contacts_tool, ManageContacts):
        contacts_tool._on_contacts_changed = manager.invalidate_contact_cache

    # Koppel contact resolvers aan adapters
    manager.setup_contact_resolvers()
    _boot_log("Connections ready")

    # Haal het main agent profile op voor stdin berichten
    from cortexbot.models.agents import AgentProfile, TrustLevel
    from cortexbot.models.types import PermissionLevel

    main_agent = manager.get_agent("main") or AgentProfile(
        name="main",
        trust_level=TrustLevel.OWNER,
        permission_level=PermissionLevel.ADMIN,
    )

    # Vaste reply_to voor autonome taken (purposes + impulsen) zodat ze
    # altijd dezelfde sessie delen, ongeacht welke DM/kanaal-sessie
    # toevallig het meest recent actief was.
    _AUTONOMOUS_REPLY_TO = "__autonomous__"

    async def _get_autonomous_session_user_id() -> str | None:
        """Haal user_id op uit een bestaande owner sessie, of gebruik fallback."""
        info = await cortex.session_manager.get_active_session_by_source(owner_conn_id) if owner_conn_id else None
        if info:
            return info[2]  # user_id
        return owner_conn_settings.get("owner_id", "") or None

    # --- Circadian boot log ---
    if circadian:
        phase = circadian.get_current_phase()
        if phase:
            _boot_log(f"Circadian: {phase.label} ({phase.id})")
        else:
            _boot_log("Circadian: geen actieve fase")

    # --- Hypothalamus (Purpose Driver) ---
    hypothalamus = None
    if settings.purpose_enabled:
        from cortexbot.brain.hypothalamus import Hypothalamus, NotifyTarget
        from cortexbot.bus.events import InboundMessage as HypInbound
        from cortexbot.bus.events import OutboundMessage as HypOutbound
        from cortexbot.models.types import Task as HypTask

        async def _purpose_trigger(
            purpose_id: str,
            prompt: str,
            max_tokens: int,
            notify_targets: list[NotifyTarget],
            prefetch_steps: dict | None = None,
            prefetch_timeout: int = 60,
            agent_id: str | None = None,
            execution_timeout: int = 300,
        ) -> None:
            """Callback: stuur purpose als InboundMessage door een vaste autonome sessie."""
            _user_id = await _get_autonomous_session_user_id()
            if not owner_conn_id or _user_id is None:
                logger.warning("Purpose '{}' overgeslagen: geen owner connectie/user_id", purpose_id)
                await hypothalamus.record_result(purpose_id, False, 0, "Geen owner connectie")
                return

            # Resolves purpose-specifiek agent profile (of val terug op main)
            purpose_agent = main_agent
            if agent_id:
                resolved = manager.get_agent(agent_id)
                if resolved:
                    purpose_agent = resolved
                    logger.info("Purpose '{}' gebruikt agent '{}'", purpose_id, agent_id)
                else:
                    logger.warning("Purpose '{}': agent_id '{}' niet gevonden, gebruik main", purpose_id, agent_id)

            # Prefetch: data ophalen voor LLM-call
            if prefetch_steps:
                from cortexbot.brain.prefetch import execute_prefetch, inject_prefetch_results
                logger.info("Purpose '{}' prefetch starten ({} stappen)", purpose_id, len(prefetch_steps))
                prefetch_results = await execute_prefetch(
                    prefetch_steps, tools, timeout=prefetch_timeout,
                )
                prompt = inject_prefetch_results(prompt, prefetch_results)
                logger.info("Purpose '{}' prefetch compleet, prompt={} chars", purpose_id, len(prompt))

            task = HypTask(
                description=prompt,
                context={"purpose_id": purpose_id, "max_tokens_per_run": max_tokens, "_autonomous": True},
            )

            # Result future voor token tracking (in-memory registry, niet in task.context)
            result_future: asyncio.Future[HypOutbound] = asyncio.get_event_loop().create_future()
            correlation_id = uuid.uuid4().hex[:12]
            cortex.register_result_future(correlation_id, result_future)

            # Agent met eigen profiel krijgt eigen sessie zodat history niet oploopt
            effective_session_id = (
                f"{_user_id}_{agent_id}" if agent_id and purpose_agent is not main_agent
                else _user_id
            )
            msg = HypInbound(
                task=task,
                source=owner_conn_id,
                reply_to=_AUTONOMOUS_REPLY_TO,
                session_id=effective_session_id,
                correlation_id=correlation_id,
                agent_profile=purpose_agent,
            )
            await bus.publish_inbound(msg)

            # Wacht op response via future
            try:
                response = await asyncio.wait_for(result_future, timeout=execution_timeout)
                # Trek consultation tokens af: die tellen niet mee voor het purpose budget
                total_tokens = response.metadata.get("tokens", 0)
                consult_tokens = response.metadata.get("consultation_tokens", 0)
                purpose_tokens = max(0, total_tokens - consult_tokens)
                await hypothalamus.record_result(
                    purpose_id,
                    success=response.success,
                    tokens_used=purpose_tokens,
                    response_preview=response.content[:500],
                    task_id=response.task_id,
                )

                # Stuur notificaties direct (zonder extra LLM call)
                for nt in notify_targets:
                    should_notify = (
                        nt.on == "always"
                        or (nt.on == "success" and response.success)
                        or (nt.on == "failure" and not response.success)
                    )
                    if not should_notify:
                        continue

                    # Haal recipient_id uit adapter config voor DM routing
                    metadata: dict = {}
                    adapter = manager._adapters.get(nt.target)
                    if adapter and hasattr(adapter, "config"):
                        recipient_id = adapter.config.settings.get("owner_id", "")
                        if recipient_id and recipient_id.isdigit():
                            metadata["recipient_id"] = recipient_id

                    try:
                        await bus.publish_outbound(HypOutbound(
                            content=response.content,
                            source=nt.target,
                            task_id=response.task_id,
                            success=response.success,
                            metadata=metadata,
                        ))
                        logger.info("Purpose '{}' notificatie naar {}", purpose_id, nt.target)
                    except Exception as e:
                        logger.error("Purpose '{}' notificatie naar {} mislukt: {}", purpose_id, nt.target, e)

            except asyncio.TimeoutError:
                logger.error("Purpose {} timeout na 300s", purpose_id)
                await hypothalamus.record_result(purpose_id, False, 0, "Timeout")
            finally:
                cortex.unregister_result_future(correlation_id)

        def _pulse_feedback(pulse_nr: int, summary: list[dict[str, str]]) -> None:
            """Toon compacte pulse samenvatting in serve console."""
            triggered = [s for s in summary if s["status"] == "triggered"]
            skipped = [s for s in summary if s["status"] == "skip"]

            ts = _dt.now().strftime("%H:%M:%S")
            if triggered:
                names = ", ".join(s["id"] for s in triggered)
                console.print(
                    f"  [dim]{ts}[/dim]  [dim]Hypothalamus[/dim]  "
                    f"pulse #{pulse_nr} [green]triggered:[/green] {names}"
                )
            else:
                reasons = "  ".join(f"{s['id']}={s.get('reason', '?')}" for s in skipped)
                console.print(
                    f"  [dim]{ts}  Hypothalamus  pulse #{pulse_nr} "
                    f"geen triggers  {reasons}[/dim]"
                )

        hypothalamus = Hypothalamus(
            db=db,
            settings=settings,
            on_trigger=_purpose_trigger,
            on_pulse=_pulse_feedback,
            known_connections=list(manager.adapters.keys()),
            error_capture=cortex.error_capture,
            circadian=circadian,
        )
        await hypothalamus.initialize()
        hypothalamus.start_pulse_loop()

        # Koppel reload callback aan ManagePurposes tool
        from cortexbot.tools.purposes import ManagePurposes
        purposes_tool = tools.get("manage_purposes")
        if isinstance(purposes_tool, ManagePurposes):
            purposes_tool._on_changed = hypothalamus.reload

        _boot_log(f"Hypothalamus: {len(hypothalamus.purposes)} purposes")

    # --- Hormonal Heartbeat ---
    from cortexbot.bus.events import InboundMessage  # noqa: E402

    _impulse_cooldowns: dict[str, float] = {}  # impulse_name -> last_action_time
    _IMPULSE_COOLDOWN_SECS = 1800  # 30 minuten cooldown per impuls-type

    def _hormonal_impulse_handler(impulses: list) -> None:
        """Vertaal hormonale impulsen naar concrete acties.

        Elke impuls-type heeft een cooldown om herhaalde acties te voorkomen.
        Acties worden als taak door de bus gestuurd.
        """
        import time as _time

        now = _time.time()
        names = ", ".join(i.name for i in impulses)
        logger.info("Hormonal impulsen actief: {}", names)

        for impulse in impulses:
            # Cooldown check
            last_action = _impulse_cooldowns.get(impulse.name, 0)
            if now - last_action < _IMPULSE_COOLDOWN_SECS:
                continue

            action_prompt = _get_impulse_action(impulse.name)
            if not action_prompt:
                continue

            # Markeer cooldown
            _impulse_cooldowns[impulse.name] = now
            logger.info("Hormonal actie getriggerd: {} -> {}", impulse.name, action_prompt[:60])

            # Stuur als autonome taak door de bus
            asyncio.get_event_loop().create_task(
                _execute_impulse_action(impulse.name, action_prompt)
            )

    def _get_impulse_action(name: str) -> str:
        """Bepaal de actie-prompt voor een impuls-type. Retourneert lege string als geen actie nodig."""
        actions = {
            "connection": (
                "Je voelt verbinding. Onderzoek of er contacten zijn die aandacht verdienen:\n"
                "1. Check recente VERZONDEN emails via ext_gog_oauth_gog_exec (sent items, laatste 48 uur) -- wie heb je laatst gemaild?\n"
                "2. Check WhatsApp sessies via manage_session (action=list_sessions) -- zijn er recente gesprekken?\n"
                "3. Check je herinneringen (manage_memory) -- is er iemand die je al een tijdje niet gesproken hebt?\n\n"
                "Beoordeel per contact: wanneer was het laatste contact, en is een follow-up gepast?\n"
                "STRATEGISCHE AFWEGING: Niet elk contact verdient een follow-up. Overweeg:\n"
                "- Is er een concrete aanleiding? (open vraag, belofte, afspraak)\n"
                "- Is stilte misschien beter? (geef de ander ruimte, vermijd pusherig overkomen)\n"
                "- Is het de juiste timing? (niet op onhandige momenten)\n"
                "- Zou de eigenaar dit zelf ook doen?\n"
                "Als er geen duidelijke aanleiding is: doe NIETS. Geen berichtje 'om even te checken'.\n"
                "Alleen berichten bij concrete aanleiding (openstaande vraag, afspraak, belofte).\n"
                "BELANGRIJK: Stuur ALLEEN naar connections die al actief zijn. Nooit naar nieuwe nummers."
            ),
            "curiosity": (
                "Je bent nieuwsgierig. Kijk in je recente taken en herinneringen: is er "
                "een onderwerp waar je dieper in kunt duiken? Zoek iets interessants op "
                "en sla het op als kennis. Houd het bij 1-2 tool calls."
            ),
            "drive": (
                "Je voelt drive. Check je takenlijst en purposes: is er een taak die "
                "je proactief kunt oppakken? Kies de belangrijkste en ga ermee aan de slag."
            ),
            "caution": (
                "Je voelt spanning. Check je recente error logs en healing log: zijn er "
                "terugkerende problemen die aandacht nodig hebben? Zo ja, probeer ze te fixen."
            ),
        }
        return actions.get(name, "")

    # Impulsen die werk of klantcontact impliceren
    _WORK_IMPULSES = {"connection", "drive"}

    async def _execute_impulse_action(impulse_name: str, prompt: str) -> None:
        """Voer een impuls-actie uit via de vaste autonome sessie."""
        from cortexbot.models.types import Task as ImpulseTask

        try:
            # Circadian gate: blokkeer werk-impulsen buiten werktijd
            if circadian:
                if impulse_name in _WORK_IMPULSES and circadian.has_restriction("no_client_messaging"):
                    phase = circadian.get_current_phase()
                    label = phase.label if phase else "onbekend"
                    logger.info(
                        "Hormonal actie '{}' overgeslagen door circadian ({}).",
                        impulse_name, label,
                    )
                    return
                if circadian.has_restriction("no_work") and impulse_name in {"drive", "caution"}:
                    logger.info("Hormonal actie '{}' overgeslagen: circadian no_work.", impulse_name)
                    return

            # Skip als de bus bezig is met gebruikersberichten
            if bus._processing_keys or bus._pending_batches or bus._busy_buffers or not bus._ready_batches.empty():
                logger.info(
                    "Hormonal actie '{}' overgeslagen: bus is bezig met gebruikersberichten",
                    impulse_name,
                )
                return

            _user_id = await _get_autonomous_session_user_id()
            if not owner_conn_id or _user_id is None:
                logger.warning("Hormonal actie '{}' overgeslagen: geen owner connectie/user_id", impulse_name)
                return

            max_iter = 3 if impulse_name == "curiosity" else 25
            task = ImpulseTask(
                description=prompt,
                context={"impulse": impulse_name, "_autonomous": True, "max_iterations": max_iter},
            )
            msg = InboundMessage(
                task=task,
                source=owner_conn_id,
                reply_to=_AUTONOMOUS_REPLY_TO,
                session_id=_user_id,
                agent_profile=main_agent,
            )
            await bus.publish_inbound(msg)
            logger.info("Hormonal actie '{}' verstuurd via autonome sessie", impulse_name)
        except Exception as e:
            logger.error("Hormonal actie '{}' fout: {}", impulse_name, e)

    def _hormonal_pulse_serve(pulse_nr: int, state: Any, impulses: list) -> None:
        # Skip pulse output wanneer een task panel open is
        if _serve_fmt._task_group_open:
            return
        ts = _dt.now().strftime("%H:%M:%S")
        levels = f"D={state.dopamine:.2f} S={state.serotonine:.2f} N={state.noradrenaline:.2f} C={state.cortisol:.2f} O={state.oxytocine:.2f} E={state.endorfine:.2f}"
        impulse_str = f"  impulsen: {', '.join(i.name for i in impulses)}" if impulses else ""
        voice = cortex.hormonal.get_inner_voice()
        voice_str = f'  "{voice}"' if voice else ""
        console.print(
            f"  [dim]{ts}  Hormonal  pulse #{pulse_nr} "
            f"{state.mood} | {levels}{impulse_str}{voice_str}[/dim]"
        )

    cortex.hormonal.start_heartbeat(
        interval=settings.hormonal_heartbeat_interval,
        on_impulse=_hormonal_impulse_handler,
        on_pulse=_hormonal_pulse_serve,
    )
    _boot_log(f"Hormonal heartbeat: elke {settings.hormonal_heartbeat_interval}s")

    # --- MemoWatcher (receptionist reminder systeem) ---
    memo_watcher = None
    # Zoek owner connectie voor notificaties (prefereer non-CLI)
    owner_conn_id = ""
    owner_conn_settings: dict = {}
    config_path = Path(settings.connections_config_path)
    if config_path.exists():
        try:
            _conn_data = json.loads(config_path.read_text(encoding="utf-8"))
            _owner_agents = {
                name for name, ad in _conn_data.get("agents", {}).items()
                if ad.get("trust_level") == "owner"
            }
            _fallback_conn: dict | None = None
            for _conn in _conn_data.get("connections", []):
                if _conn.get("enabled", True) and _conn.get("agent") in _owner_agents:
                    if _conn.get("adapter_type") != "cli":
                        owner_conn_id = _conn["id"]
                        owner_conn_settings = _conn.get("settings", {})
                        break
                    if _fallback_conn is None:
                        _fallback_conn = _conn
            if not owner_conn_id and _fallback_conn:
                owner_conn_id = _fallback_conn["id"]
                owner_conn_settings = _fallback_conn.get("settings", {})
        except Exception:
            pass

    if owner_conn_id:
        from cortexbot.brain.memo_watcher import MemoWatcher
        memo_watcher = MemoWatcher(
            db=db, bus=bus, settings=settings,
            owner_connection_id=owner_conn_id,
            owner_recipient_id=owner_conn_settings.get("owner_id", ""),
        )
        memo_watcher.start()
        _boot_log("MemoWatcher gestart")

    # --- FollowUpWatcher ("Vinger aan de Pols") ---
    followup_watcher = None
    if settings.followup_enabled and owner_conn_id:
        from cortexbot.brain.followup_watcher import FollowUpWatcher
        from cortexbot.brain.hooks import HookPoint, HookResult
        from cortexbot.bus.events import InboundMessage as FUInbound
        from cortexbot.models.types import Task as FUTask

        async def _followup_trigger(
            followup_id: str,
            connection_id: str,
            reply_to: str,
            recipient: str,
            recipient_platform_id: str,
            platform: str,
            original_content: str,
            follow_up_count: int,
            max_follow_ups: int,
            follow_up_style: str,
            custom_instruction: str = "",
            session_id: str = "",
        ) -> None:
            """Callback: maak een interne taak aan die de LLM een follow-up laat sturen."""
            _user_id = await _get_autonomous_session_user_id()
            if _user_id is None:
                return

            style_desc = {"friendly": "vriendelijk en informeel", "formal": "zakelijk en beleefd", "urgent": "dringend maar respectvol"}
            prompt = (
                f"Stuur een follow-up bericht naar {recipient or recipient_platform_id} "
                f"via {connection_id} (reply_to={reply_to}). "
                f"Origineel bericht: \"{original_content}\". "
                f"Dit is follow-up #{follow_up_count} van max {max_follow_ups}. "
                f"Toon: {style_desc.get(follow_up_style, follow_up_style)}. "
            )
            if custom_instruction:
                prompt += f"Extra instructie: {custom_instruction}. "
            prompt += (
                "Gebruik send_message om het bericht te sturen. "
                "Houd het kort en contextbewust."
            )

            task = FUTask(
                description=prompt,
                context={
                    "is_followup_task": True,  # Voorkom loops
                    "followup_id": followup_id,
                    "_autonomous": True,
                    "max_tokens_per_run": settings.followup_budget_per_followup,
                },
            )
            msg = FUInbound(
                task=task,
                source=connection_id,
                reply_to=_AUTONOMOUS_REPLY_TO,
                session_id=_user_id,
                agent_profile=main_agent,
            )
            await bus.publish_inbound(msg)

        async def _followup_escalate(
            followup_id: str,
            connection_id: str,
            recipient: str,
            recipient_platform_id: str,
            platform: str,
            original_content: str,
            follow_up_count: int,
        ) -> None:
            """Callback: notificeer de owner dat er geen reactie is gekomen."""
            from cortexbot.bus.events import OutboundMessage as FUOutbound
            content = (
                f"[follow-up escalatie] Geen reactie van {recipient or recipient_platform_id} "
                f"na {follow_up_count} follow-ups. Origineel: \"{original_content[:200]}\""
            )
            metadata: dict = {}
            if owner_conn_settings.get("owner_id"):
                metadata["recipient_id"] = owner_conn_settings["owner_id"]
            await bus.publish_outbound(FUOutbound(
                content=content,
                source=owner_conn_id,
                notification_type="followup_escalation",
                metadata=metadata,
            ))

        followup_watcher = FollowUpWatcher(
            db=db, settings=settings,
            on_followup=_followup_trigger,
            on_escalate=_followup_escalate,
        )
        followup_watcher.start()

        # Registreer POST_TOOL_CALL hook voor send_message tracking
        async def _followup_hook(
            data: Any = None,
            tool_name: str = "",
            arguments: dict | None = None,
            result: str = "",
            task: Any = None,
            **kwargs: Any,
        ) -> HookResult:
            """Intercepteer send_message calls voor follow-up registratie."""
            if tool_name != "send_message" or not arguments:
                return HookResult()

            # Skip als dit een follow-up taak is (voorkom loops)
            if task and getattr(task, "context", {}).get("is_followup_task"):
                return HookResult()

            # Skip als send_message mislukt
            if result and ("Error" in result or "Onbekende" in result or "Geef een" in result):
                return HookResult()

            track = arguments.get("track_follow_up")
            connection_id = arguments.get("connection_id", "")
            content = arguments.get("content", "")
            fu_reply_to = arguments.get("reply_to", "")
            recipient_name = arguments.get("recipient", "")

            # Auto-detect: check of recipient een external contact is
            if track is None and recipient_name and db:
                platform = SendMessage._guess_platform(connection_id)
                contacts = await db.query(
                    "contacts",
                    where="display_name = ? COLLATE NOCASE AND platform = ?",
                    params=(recipient_name, platform),
                    limit=1,
                )
                if contacts:
                    contact = contacts[0]
                    agent_profile_name = contact.get("agent_profile", "")
                    # Alleen auto-tracken voor external/guest contacten
                    if agent_profile_name in ("guest", "external", "receptionist"):
                        track = True
                        fu_reply_to = fu_reply_to or ""

            if track is not True:
                return HookResult()

            # Resolve platform info
            platform = SendMessage._guess_platform(connection_id)
            recipient_pid = ""
            if recipient_name and db:
                rcontacts = await db.query(
                    "contacts",
                    where="display_name = ? COLLATE NOCASE AND platform = ?",
                    params=(recipient_name, platform),
                    limit=1,
                )
                if rcontacts:
                    recipient_pid = rcontacts[0].get("platform_id", "")

            session_id = ""
            if task and hasattr(task, "context"):
                session_id = task.context.get("_session_id", "")

            await followup_watcher.register_followup(
                connection_id=connection_id,
                reply_to=fu_reply_to,
                recipient=recipient_name,
                recipient_platform_id=recipient_pid,
                platform=platform,
                original_content=content,
                original_task_id=getattr(task, "id", "") if task else "",
                follow_up_after_hours=arguments.get("follow_up_hours"),
                max_follow_ups=arguments.get("max_follow_ups"),
                escalate_to_owner=arguments.get("escalate_to_owner", False),
                follow_up_style=arguments.get("follow_up_style", "friendly"),
                custom_instruction=arguments.get("follow_up_instruction", ""),
                session_id=session_id,
            )
            return HookResult()

        cortex._hook_registry.register(
            HookPoint.POST_TOOL_CALL,
            _followup_hook,
            name="followup_tracker",
            priority=60,
        )
        cortex._followup_watcher = followup_watcher
        _boot_log("FollowUpWatcher gestart")

    # --- Mesh netwerk ---
    mesh_heartbeat_task = None
    if mesh_server is not None and mesh_client is not None and mesh_registry is not None and mesh_config is not None:
        await mesh_server.start()
        _boot_log(f"Mesh server op poort {mesh_config.node.api_port}")

        # Registreer eigen node in registry
        from cortexbot.mesh.models import NodeCapabilities as _MeshCaps, NodeInfo as _MeshInfo
        _local_tools = [t.name for t in tools.list_tools()]
        _local_caps = _MeshCaps(
            hardware=list(mesh_config.capabilities.hardware),
            tools=_local_tools,
            services=list(mesh_config.capabilities.services),
            tags=list(mesh_config.capabilities.tags),
        )
        mesh_registry.update_node(_MeshInfo(
            id=mesh_config.node.id,
            name=mesh_config.node.name,
            role=mesh_config.node.role,
            status="online",
            capabilities=_local_caps,
        ))

        async def _mesh_heartbeat() -> None:
            """Poll alle peers parallel, update registry."""
            import asyncio as _aio

            interval = settings.mesh_heartbeat_interval
            peers = mesh_config.peers
            while True:
                await _aio.sleep(interval)
                # Parallel health checks
                results = await _aio.gather(
                    *(mesh_client.health_check(peer) for peer in peers),
                    return_exceptions=True,
                )
                for peer, result in zip(peers, results):
                    if isinstance(result, Exception) or result is None:
                        mesh_registry.mark_offline(peer.id)
                        logger.debug("Mesh peer {} offline", peer.id)
                    else:
                        # Haal ook capabilities op als node nieuw of net online
                        existing = mesh_registry.get_node(peer.id)
                        if existing is None or existing.status == "offline":
                            caps = await mesh_client.get_capabilities(peer)
                            if caps:
                                result.capabilities = caps
                        elif existing:
                            result.capabilities = existing.capabilities
                        mesh_registry.update_node(result)

                online = len(mesh_registry.list_online())
                logger.debug("Mesh heartbeat: {}/{} peers online", online - 1, len(peers))

        mesh_heartbeat_task = asyncio.create_task(_mesh_heartbeat())
        _boot_log(f"Mesh heartbeat elke {settings.mesh_heartbeat_interval}s ({len(mesh_config.peers)} peers)")

    # Tel MCP tools en extensions voor dashboard
    mcp_tool_count = len([t for t in tools.list_tools() if t.name.startswith("mcp_")])
    ext_count = len(extension_registry._manifests) if extension_registry else 0
    mesh_peer_count = len(mesh_config.peers) if mesh_config else 0

    # Start externe adapters (niet CLI) + stdin loop
    _boot_log("Adapters starten...")
    await manager.start_all(exclude_types={"cli"})
    _boot_log("Adapters ready")

    # Render boot dashboard
    _render_boot_dashboard(
        cortex, manager, hypothalamus, settings,
        boot_log, mcp_tool_count=mcp_tool_count, extension_count=ext_count,
        mesh_peer_count=mesh_peer_count,
        mesh_config=mesh_config, mesh_registry=mesh_registry,
    )

    # Wissel naar runtime debug handler
    cortex.on_debug = _serve_fmt.debug
    cortex.on_agent_context = _serve_fmt.agent_context
    cortex.on_task_start = _serve_fmt.task_start
    cortex.on_tool_display = _serve_fmt.tool_display

    cortex.on_thinking = (
        lambda label: _serve_fmt.start_thinking(label) if label else _serve_fmt.stop_thinking()
    )
    cortex.on_thinking_tokens = _serve_fmt.thinking.add_tokens
    _serve_fmt.thinking._process_registry = process_registry

    if settings.streaming:
        cortex.on_token = _serve_fmt.print_token

    # --- Dashboard ---
    dashboard = None
    if settings.dashboard_enabled:
        from cortexbot.web.server import DashboardServer
        dashboard = DashboardServer(
            cortex=cortex,
            db=db,
            bus=bus,
            host=settings.dashboard_host,
            port=settings.dashboard_port,
            api_token=settings.dashboard_token,
            hypothalamus=hypothalamus,
            restart_event=restart_event,
        )
        try:
            await dashboard.start()
            _boot_log(f"Dashboard op http://{settings.dashboard_host}:{settings.dashboard_port}")

            # Wire WebAdapter aan de dashboard WS hub
            web_adapter = manager.get_adapter("web")
            if web_adapter:
                from cortexbot.connections.web import WebAdapter
                if isinstance(web_adapter, WebAdapter):
                    web_adapter.set_ws_hub(dashboard.ws_hub)
                    dashboard.ws_hub._on_chat = web_adapter.handle_chat_message
                    _boot_log("Web chat adapter gekoppeld aan dashboard")
        except Exception as e:
            logger.error("Dashboard start mislukt: {}", e)
            dashboard = None

    stdin_task = asyncio.create_task(
        _serve_stdin_loop(
            bus, cortex, main_agent, shutdown_event,
            restart_event=restart_event,
            render_response=_serve_fmt.render_response,
            thinking_indicator=_serve_fmt.thinking,
        )
    )

    # --- Periodiek system status blok ---
    status_loop_task = None
    if settings.system_status_interval > 0:
        async def _system_status_loop() -> None:
            """Print periodiek een compact statusblok tussen de serve output."""
            import time as _time

            from cortexbot.monitor import fetch_monitor_data, render_status_block

            interval = settings.system_status_interval
            poll_interval = 10  # korte sleep voor responsive check
            last_print = _time.monotonic()

            while True:
                try:
                    await asyncio.sleep(poll_interval)
                    elapsed = _time.monotonic() - last_print
                    if elapsed < interval:
                        continue
                    # Stel uit als er een task panel open is
                    if _serve_fmt._task_group_open:
                        continue
                    data = await fetch_monitor_data(db)
                    panel = render_status_block(data, settings)
                    console.print(panel)
                    last_print = _time.monotonic()
                except asyncio.CancelledError:
                    break
                except Exception:
                    logger.exception("System status loop fout")
                    # Wacht even voor retry, voorkom tight loop bij persistente fouten
                    await asyncio.sleep(60)

        status_loop_task = asyncio.create_task(_system_status_loop())
        _boot_log(f"System status: elke {settings.system_status_interval}s")

    # --- Awakening: laat CortexBot zichzelf melden na (her)start ---
    async def _awakening() -> None:
        from cortexbot.bus.events import InboundMessage as AwakeMsg
        from cortexbot.models.types import Task as AwakeTask

        has_restart_ctx = bool(cortex._restart_context)
        if has_restart_ctx:
            # Haal sessie-ID op uit de restart context record
            restart_session_id = ""
            try:
                row = await cortex._db.fetch_one(
                    "SELECT session_id FROM restart_context "
                    "WHERE consumed = 1 ORDER BY created_at DESC LIMIT 1"
                )
                if row:
                    restart_session_id = row["session_id"]
            except Exception:
                pass

            session_ref = f" (sessie {restart_session_id[:12]})" if restart_session_id else ""
            ctx_summary = cortex._restart_context
            prompt = (
                f"Je bent zojuist herstart{session_ref}. "
                f"Dit was je bezig mee:\n{ctx_summary}\n\n"
                "Meld kort dat je weer online bent en ga verder waar je was gebleven. "
                "Verwijs concreet naar wat je aan het doen was. Houd het beknopt (1-2 zinnen)."
            )
        else:
            prompt = (
                "Je bent zojuist opgestart. Meld je kort aan en begroet. "
                "Houd het beknopt (1-2 zinnen)."
            )

        adapter_id = "awakening"
        bus.register_adapter(adapter_id)
        task = AwakeTask(description=prompt, context={"awakening": True, "max_iterations": 3})
        msg = AwakeMsg(
            task=task,
            source=adapter_id,
            agent_profile=main_agent,
        )
        await bus.publish_inbound(msg)
        try:
            # Wacht op response (wordt al getoond via debug panel ╰─>)
            await asyncio.wait_for(
                bus.get_outbound(adapter_id=adapter_id),
                timeout=90,
            )
        except asyncio.TimeoutError:
            logger.warning("Awakening timeout")
        except Exception:
            logger.exception("Awakening fout")

    awakening_task = asyncio.create_task(_awakening())

    try:
        # Wacht op restart signaal OF shutdown (Ctrl+C)
        restart_wait = asyncio.create_task(restart_event.wait())
        shutdown_wait = asyncio.create_task(shutdown_event.wait())
        done, pending = await asyncio.wait(
            [restart_wait, shutdown_wait],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()
        if restart_event.is_set():
            logger.info("Restart signaal ontvangen, server wordt herstart...")
        else:
            console.print("\n[dim]Ctrl+C ontvangen, afsluiten...[/dim]")
    except asyncio.CancelledError:
        pass
    finally:
        stdin_task.cancel()
        awakening_task.cancel()
        if status_loop_task:
            status_loop_task.cancel()

        # Cleanup met timeout zodat een hangende connectie de herstart niet blokkeert
        is_restart = restart_event.is_set()
        if is_restart:
            console.print("\n[yellow]Herstart bezig... even geduld.[/yellow]")

        async def _cleanup() -> None:
            if extension_registry:
                for ext_id in list(extension_registry._manifests):
                    await extension_registry.unload(ext_id)
            await cortex.hormonal.stop_heartbeat()
            if hypothalamus:
                console.print("[dim]  Purposes stoppen...[/dim]")
                await hypothalamus.stop()
            if memo_watcher:
                await memo_watcher.stop()
            if followup_watcher:
                await followup_watcher.stop()
            if mesh_heartbeat_task:
                mesh_heartbeat_task.cancel()
            if dashboard:
                await dashboard.stop()
            if mesh_server:
                console.print("[dim]  Mesh server stoppen...[/dim]")
                await mesh_server.stop()
            if mesh_client:
                await mesh_client.close()
            # Stop adapters VOOR bus shutdown zodat reconnect loops stoppen
            console.print("[dim]  Connecties sluiten...[/dim]")
            await manager.stop_all()
            console.print("[dim]  Sessies afronden...[/dim]")
            await cortex.shutdown()
            await cortex.session_manager.cancel_pending_compactions()
            await bus.shutdown()
            dispatch_task.cancel()
            if mcp_manager:
                console.print("[dim]  MCP servers afsluiten...[/dim]")
                await mcp_manager.shutdown()
            console.print("[dim]  Achtergrondprocessen stoppen...[/dim]")
            await process_registry.cleanup()
            sandbox.stop()
            await llm.close()
            await db.close()

        try:
            await asyncio.wait_for(_cleanup(), timeout=10.0)
        except asyncio.TimeoutError:
            logger.warning("Cleanup timeout na 10s, forceer herstart")
        console.print("[dim]CortexBot gestopt.[/dim]")

        if restart_event.is_set():
            _exec_restart()


def _handle_db_error(e: Exception) -> None:
    """Toon database error met hulpinfo over blokkerende processen."""
    import subprocess
    console.print(f"\n[bold red]Database error:[/bold red] {e}\n")
    try:
        result = subprocess.run(
            ["lsof", str(settings.db_path)],
            capture_output=True, text=True, timeout=3,
        )
        if result.stdout.strip():
            console.print("[dim]Processen die de database vasthouden:[/dim]")
            for line in result.stdout.strip().split("\n")[1:]:
                parts = line.split()
                if len(parts) >= 2:
                    console.print(f"  PID [bold]{parts[1]}[/bold]  {parts[0]}")
            console.print("\n[dim]Gebruik: kill <PID> om het proces te stoppen[/dim]\n")
    except Exception:
        console.print(f"[dim]Check handmatig: lsof {settings.db_path}[/dim]\n")


@app.command()
def chat(
    message: str = typer.Argument(None, help="Optioneel: enkel bericht (geen REPL)"),
    rebirth: bool = typer.Option(False, "--rebirth", "--reset", help="Wis alle state en start opnieuw"),
    new_session: bool = typer.Option(False, "--new", help="Start een verse sessie zonder history"),
    debug: bool = typer.Option(False, "--debug", help="Toon per-stap timing in debug output"),
) -> None:
    """Start een interactieve chat sessie, of stuur een enkel bericht."""
    _setup_logging()

    if not settings.openrouter_api_key.get_secret_value():
        console.print(
            "[red]CORTEX_OPENROUTER_API_KEY is niet geconfigureerd.[/red]\n"
            "Kopieer .env.example naar .env en vul je API key in."
        )
        raise typer.Exit(1)

    try:
        asyncio.run(_run_chat(message, rebirth=rebirth, new_session=new_session, debug_timing=debug))
    except Exception as e:
        if "database" in str(e).lower() or "OperationalError" in type(e).__name__:
            _handle_db_error(e)
            raise typer.Exit(1)
        raise


@app.command()
def serve(
    debug: bool = typer.Option(False, "--debug", help="Toon per-stap timing in debug output"),
) -> None:
    """Start CortexBot in headless modus (Discord, WhatsApp, etc. zonder CLI)."""
    _setup_logging()

    if not settings.openrouter_api_key.get_secret_value():
        console.print(
            "[red]CORTEX_OPENROUTER_API_KEY is niet geconfigureerd.[/red]\n"
            "Kopieer .env.example naar .env en vul je API key in."
        )
        raise typer.Exit(1)

    try:
        asyncio.run(_run_serve(debug_timing=debug))
    except (KeyboardInterrupt, SystemExit):
        # Terminal herstellen na raw mode
        import subprocess
        subprocess.run(["stty", "sane"], stderr=subprocess.DEVNULL)
        console.print("\n[dim]CortexBot gestopt.[/dim]")
    except Exception as e:
        if "database" in str(e).lower() or "OperationalError" in type(e).__name__:
            _handle_db_error(e)
            raise typer.Exit(1)
        raise


@app.command()
def status() -> None:
    """Toon systeem status en budget informatie."""
    _setup_logging()

    async def _show_status() -> None:
        from cortexbot.security.sandbox import DockerSandbox
        from cortexbot.store.database import Database

        db = Database(settings.db_path)
        await db.connect()

        cycle_count = await db.count("cycles")
        success_count = await db.count("cycles", "success = 1")
        memory_count = await db.count("memories")

        from datetime import date
        today = date.today().isoformat()
        budget_rows = await db.query("budget_log", where="date = ?", params=(today,))
        daily_used = sum(r["tokens_used"] for r in budget_rows)

        # Check sandbox status
        sandbox = DockerSandbox(
            workspace=Path(settings.workspace_dir).resolve(),
            container_name=settings.sandbox_container_name,
        )
        sandbox_status = "actief" if sandbox.ensure_running() else "gestopt"

        # Check connections config
        config_path = Path(settings.connections_config_path)
        conn_count = 0
        if config_path.exists():
            data = json.loads(config_path.read_text(encoding="utf-8"))
            conn_count = len([c for c in data.get("connections", []) if c.get("enabled", True)])

        await db.close()

        console.print()
        console.print(f"  Cycles: {cycle_count} (succes: {success_count})")
        console.print(f"  Memories: {memory_count}")
        console.print(f"  Budget vandaag: {daily_used:,} / {settings.daily_token_budget:,} tokens")
        console.print(f"  Sandbox: {sandbox_status} ({settings.sandbox_container_name})")
        console.print(f"  Connecties: {conn_count} geconfigureerd")
        console.print(f"  Models: apex={settings.model_apex}")
        console.print(f"          expert={settings.model_expert}")
        console.print(f"          heavy={settings.model_heavy}")
        console.print(f"          medium={settings.model_medium}")
        console.print(f"          light={settings.model_light}")
        console.print(f"  Plan:   light={settings.model_plan_light}")
        console.print(f"          medium={settings.model_plan_medium}")
        console.print(f"          heavy={settings.model_plan_heavy}")
        console.print()

    asyncio.run(_show_status())


@app.command()
def agents() -> None:
    """Toon geconfigureerde agent profiles en hun rechten."""
    config_path = Path(settings.connections_config_path)
    if not config_path.exists():
        console.print("\n  [dim]Geen connections.json gevonden -- standaard config actief[/dim]\n")
        return

    data = json.loads(config_path.read_text(encoding="utf-8"))
    agent_profiles = data.get("agents", {})
    connections = data.get("connections", [])

    if not agent_profiles:
        console.print("\n  [dim]Geen agents geconfigureerd[/dim]\n")
        return

    # Bouw connection mapping: agent_name -> [connection_ids]
    agent_connections: dict[str, list[str]] = {}
    for conn in connections:
        agent_name = conn.get("agent", "")
        enabled = conn.get("enabled", True)
        label = conn["id"] if enabled else f"{conn['id']} (uit)"
        agent_connections.setdefault(agent_name, []).append(label)

    console.print()
    for name, profile in agent_profiles.items():
        trust = profile.get("trust_level", "owner")
        perm = profile.get("permission_level", "execute")
        spawn = profile.get("can_spawn_agents", [])
        max_iter = profile.get("max_iterations", 25)
        max_tokens = profile.get("max_tokens_per_task", 0)
        blocked = profile.get("blocked_tools", [])
        allowed = profile.get("allowed_tools")

        trust_color = {"owner": "green", "trusted": "yellow", "external": "red"}.get(trust, "white")
        console.print(f"  [bold]{name}[/bold]  [{trust_color}]{trust}[/{trust_color}] / {perm}")

        # Tools
        if allowed is not None:
            if allowed:
                console.print(f"    tools: alleen {', '.join(allowed)}")
            else:
                console.print("    tools: [dim]geen (leeg whitelist)[/dim]")
        if blocked:
            console.print(f"    blocked: {', '.join(blocked)}")

        # Spawning
        if spawn:
            console.print(f"    spawn: {', '.join(spawn)}")
        else:
            console.print("    spawn: [dim]niet toegestaan[/dim]")

        # Limieten
        console.print(f"    limieten: {max_iter} iteraties, {max_tokens:,} tokens/taak")

        # Connecties
        conns = agent_connections.get(name, [])
        if conns:
            console.print(f"    connecties: {', '.join(conns)}")

        console.print()


@app.command()
def memory(
    limit: int = typer.Option(10, help="Aantal herinneringen om te tonen"),
) -> None:
    """Toon opgeslagen herinneringen."""
    _setup_logging()

    async def _show_memory() -> None:
        from cortexbot.brain.hippocampus import Hippocampus
        from cortexbot.store.database import Database

        db = Database(settings.db_path)
        await db.connect()

        hippo = Hippocampus(settings, db)
        stats = await hippo.get_stats()
        memories = await hippo.get_recent(limit=limit)

        await db.close()

        console.print()
        console.print(f"  Geheugen: {stats['short_term']} short-term, {stats['long_term']} long-term")
        console.print()

        for mem in memories:
            layer_color = "yellow" if mem.layer == "short_term" else "green"
            console.print(
                f"  [{layer_color}]{mem.layer}[/{layer_color}] "
                f"(belang: {mem.importance:.1f}, toegang: {mem.access_count}x)"
            )
            console.print(f"    {mem.content[:120]}")
            console.print()

        if not memories:
            console.print("  [dim]Geen herinneringen opgeslagen[/dim]")
            console.print()

    asyncio.run(_show_memory())


@app.command()
def purposes() -> None:
    """Toon actieve purposes met status en statistieken."""
    _setup_logging()

    async def _show_purposes() -> None:
        from cortexbot.brain.hypothalamus import Hypothalamus
        from cortexbot.store.database import Database

        db = Database(settings.db_path)
        await db.connect()

        hypo = Hypothalamus(db=db, settings=settings)
        await hypo.initialize()
        overview = await hypo.get_purposes_overview()

        await db.close()

        purposes = overview["purposes"]
        if not purposes:
            console.print("\n  [dim]Geen purposes gevonden in data/purposes/[/dim]\n")
            return

        console.print()
        last_pulse = overview["last_pulse_at"]
        pulse_count = overview["pulse_count"]
        if last_pulse:
            console.print(f"  [dim]Laatste pulse: {last_pulse} (#{pulse_count})[/dim]")
        else:
            console.print("  [dim]Nog geen pulse uitgevoerd[/dim]")
        console.print()

        for p in purposes:
            status_color = {
                "active": "green", "paused": "yellow",
                "completed": "blue", "failed": "red",
            }.get(p["status"], "white")

            running = " [bold cyan](draait)[/bold cyan]" if p["is_running"] else ""
            console.print(
                f"  [bold]{p['id']}[/bold]  "
                f"[{status_color}]{p['status']}[/{status_color}]{running}  "
                f"prio={p['priority']}"
            )
            console.print(f"    {p['name']}")
            console.print(
                f"    vandaag: {p['runs_today']}/{p['max_daily']} runs  "
                f"totaal: {p['total_runs']} runs  "
                f"laatste: {p['last_run']}"
            )
            if p["would_trigger"]:
                console.print("    [green]zou nu triggeren[/green]")
            elif p["block_reason"]:
                console.print(f"    [dim]blokkade: {p['block_reason']}[/dim]")
            console.print()

    asyncio.run(_show_purposes())


@app.command(name="purpose-history")
def purpose_history(
    purpose_id: str = typer.Argument(..., help="ID van de purpose"),
    limit: int = typer.Option(10, help="Aantal runs om te tonen"),
) -> None:
    """Toon uitvoeringsgeschiedenis van een purpose."""
    _setup_logging()

    async def _show_history() -> None:
        from cortexbot.brain.hypothalamus import Hypothalamus
        from cortexbot.store.database import Database

        db = Database(settings.db_path)
        await db.connect()

        hypo = Hypothalamus(db=db, settings=settings)
        history = await hypo.get_purpose_history(purpose_id, limit=limit)

        await db.close()

        if not history:
            console.print(f"\n  [dim]Geen runs gevonden voor '{purpose_id}'[/dim]\n")
            return

        console.print()
        for run in history:
            success = run.get("success", 0)
            icon_color = "green" if success else "red"
            status = "succes" if success else "gefaald"
            tokens = run.get("tokens_used", 0)
            preview = run.get("response_preview", "")[:80]

            console.print(
                f"  [{icon_color}]{status}[/{icon_color}]  "
                f"{run.get('triggered_at', '?')}  "
                f"{tokens:,} tokens"
            )
            if preview:
                console.print(f"    {rich_escape(preview)}")
            console.print()

    asyncio.run(_show_history())


@app.command()
def monitor(
    interval: float = typer.Option(2.0, "--interval", "-i", help="Refresh interval in seconden"),
) -> None:
    """Live activity monitor -- toont een auto-refresh dashboard met alle subsystemen."""
    _setup_logging()

    async def _run_monitor() -> None:
        import sys
        import termios
        import tty

        from rich.live import Live
        from rich.text import Text

        from cortexbot.monitor import ResourceTracker, fetch_monitor_data, render_dashboard
        from cortexbot.store.database import Database

        db = Database(settings.db_path)
        await db.connect()

        # Resource tracker voor CPU/geheugen grafieken
        resource_tracker = ResourceTracker(max_samples=60)

        # Event dat een onmiddellijke refresh triggert
        refresh_now = asyncio.Event()

        def _key_listener() -> None:
            """Luister naar keypresses in cbreak mode (output blijft intact)."""
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                while True:
                    ch = sys.stdin.read(1)
                    if ch == "\x12":  # Ctrl+R
                        refresh_now.set()
                    elif ch == "\x03":  # Ctrl+C
                        break
            except (OSError, ValueError):
                pass
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

        # Start key listener in achtergrondthread
        import threading
        key_thread = threading.Thread(target=_key_listener, daemon=True)
        key_thread.start()

        header = Text.assemble(
            ("  CORTEXBOT ACTIVITY MONITOR", "bold"),
            ("  ", ""),
            (f"(refresh elke {interval}s | Ctrl+R refresh | Ctrl+C stop)", "dim"),
        )

        try:
            with Live(
                console=console,
                refresh_per_second=1,
                screen=True,
                vertical_overflow="crop",
            ) as live:
                while True:
                    refresh_now.clear()
                    data = await fetch_monitor_data(db)
                    resource_data = resource_tracker.sample()
                    dashboard = render_dashboard(
                        data, settings,
                        resource_data=resource_data,
                        tracker=resource_tracker,
                    )

                    from rich.table import Table
                    full = Table.grid(padding=0)
                    full.add_column()
                    full.add_row(header)
                    full.add_row(dashboard)

                    live.update(full)

                    # Wacht op interval OF Ctrl+R (wat het eerst komt)
                    try:
                        await asyncio.wait_for(refresh_now.wait(), timeout=interval)
                    except asyncio.TimeoutError:
                        pass
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            await db.close()

    try:
        asyncio.run(_run_monitor())
    except KeyboardInterrupt:
        console.print("\n[dim]Monitor gestopt.[/dim]")


@app.command(name="extensions-sign")
def extensions_sign(
    path: str = typer.Argument(..., help="Pad naar een extension directory"),
) -> None:
    """Genereer of update SHA256 integrity hashes in een extension manifest."""
    from cortexbot.extensions.registry import _sha256_file

    ext_dir = Path(path).resolve()
    manifest_path = ext_dir / "extension.yaml"
    if not manifest_path.exists():
        console.print(f"[red]Geen extension.yaml gevonden in {ext_dir}[/red]")
        raise typer.Exit(1)

    # Zoek alle .py bestanden
    py_files = sorted(ext_dir.glob("*.py"))
    if not py_files:
        console.print("[yellow]Geen .py bestanden gevonden om te hashen[/yellow]")
        raise typer.Exit(1)

    # Bereken hashes
    hashes: dict[str, str] = {}
    for f in py_files:
        h = _sha256_file(f)
        hashes[f.name] = h
        console.print(f"  {f.name}: {h[:16]}...")

    # Update manifest
    import yaml
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw.setdefault("integrity", {})["files"] = hashes
    manifest_path.write_text(
        yaml.dump(raw, default_flow_style=False, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    console.print(f"\n[green]{len(hashes)} hashes geschreven naar {manifest_path}[/green]")


@app.command(name="mesh-server")
def mesh_server_cmd(
    node_id: str = typer.Option(..., "--id", help="Unieke node identifier, bijv. sandbox-node"),
    port: int = typer.Option(7200, "--port", help="Poort waarop de mesh server luistert"),
    name: str = typer.Option("", "--name", help="Leesbare naam voor deze node (default: node_id)"),
    role: str = typer.Option("worker", "--role", help="Node rol: general / worker / mobile"),
    secret: str = typer.Option("", "--secret", help="Mesh Bearer token (overschrijft CORTEX_MESH_SECRET env var)"),
    bind: str = typer.Option("0.0.0.0", "--bind", help="Bind adres (default: 0.0.0.0)"),
    nats_url: str = typer.Option("", "--nats", help="NATS server URL (bijv. nats://localhost:4222). Leeg = geen NATS."),
) -> None:
    """Start een lichtgewicht mesh peer node (geen volledige bot nodig).

    Geschikt voor sandboxes, Termux en VPS peers die deel uitmaken van het mesh netwerk.
    Met --nats wordt ook verbinding gemaakt met de NATS event bus voor realtime communicatie.

    Vereisten:
      - CORTEX_MESH_SECRET env var (of --secret optie)

    Voorbeeld:
      uv run python -m cortexbot mesh-server --id sandbox-node --port 7202 --nats nats://host:4222
    """
    import asyncio as _asyncio
    import os as _os
    import signal as _signal
    import subprocess as _subprocess

    _setup_logging()

    # Bepaal secret: CLI optie heeft voorrang op env var
    mesh_secret = secret or _os.environ.get("CORTEX_MESH_SECRET", "")
    if not mesh_secret:
        try:
            from dotenv import dotenv_values as _dv
            _env = _dv(Path(".env")) if Path(".env").exists() else {}
            mesh_secret = _env.get("CORTEX_MESH_SECRET", "")
        except Exception:
            pass

    if not mesh_secret:
        console.print(
            "[red]CORTEX_MESH_SECRET is niet geconfigureerd.[/red]\n"
            "Stel de env var in of gebruik --secret."
        )
        raise typer.Exit(1)

    # NATS URL: CLI optie heeft voorrang op env var
    resolved_nats_url = nats_url or _os.environ.get("CORTEX_NATS_URL", "")
    if not resolved_nats_url:
        try:
            from dotenv import dotenv_values as _dv
            _env = _dv(Path(".env")) if Path(".env").exists() else {}
            resolved_nats_url = _env.get("CORTEX_NATS_URL", "")
        except Exception:
            pass

    node_name = name or node_id

    # Werkt directory: pad met .git (3 niveaus omhoog vanuit cli.py → src/cortexbot/cli.py)
    _repo_root = str(Path(__file__).resolve().parent.parent.parent)
    _restart_flag: list[bool] = [False]  # Mutable zodat closures het kunnen aanpassen

    async def _run() -> None:
        import shutil as _shutil
        from cortexbot.mesh.models import MeshConfig, NodeCapabilities, NodeConfig
        from cortexbot.mesh.registry import NodeRegistry
        from cortexbot.mesh.server import MeshServer
        from cortexbot.tools.registry import ToolRegistry

        mesh_config = MeshConfig(
            node=NodeConfig(id=node_id, name=node_name, role=role, api_port=port),
            peers=[],
            capabilities=NodeCapabilities(tags=["peer", "nats"] if resolved_nats_url else ["peer"]),
        )

        server = MeshServer(
            mesh_config=mesh_config,
            registry=NodeRegistry(),
            tool_registry=ToolRegistry(),
            secret=mesh_secret,
            bind_host=bind,
        )

        await server.start()
        console.print(f"[green]Mesh node '{node_id}' luistert op {bind}:{port}[/green]")

        stop_event = _asyncio.Event()

        async def _shell_exec_handler(command: str = "", timeout: int = 30, **_: object) -> str:
            # Intentionally runs arbitrary commands from trusted mesh peers
            if not command:
                return "Error: geen commando opgegeven."
            result = await _asyncio.to_thread(
                _subprocess.run,
                command,
                shell=True,  # noqa: S602 — trusted mesh peers only
                capture_output=True,
                text=True,
                timeout=float(timeout),
            )
            return (result.stdout + result.stderr).strip()

        async def _code_update_handler(branch: str = "main", **_: object) -> None:
            console.print(f"[cyan]Code update ontvangen (branch: {branch}) — git pull + restart[/cyan]")
            git = _shutil.which("git") or "git"
            # uv staat vaak in ~/.local/bin dat niet in de standaard PATH zit
            _home_uv = str(Path.home() / ".local" / "bin" / "uv")
            uv = _shutil.which("uv") or (_home_uv if Path(_home_uv).is_file() else "uv")
            try:
                r1 = await _asyncio.to_thread(
                    _subprocess.run,
                    [git, "pull", "origin", branch],
                    capture_output=True, text=True, cwd=_repo_root,
                )
                console.print(f"[dim]git pull: {(r1.stdout + r1.stderr).strip()}[/dim]")
                r2 = await _asyncio.to_thread(
                    _subprocess.run,
                    [uv, "sync"],
                    capture_output=True, text=True, cwd=_repo_root,
                )
                console.print(f"[dim]uv sync: {(r2.stdout + r2.stderr).strip()}[/dim]")
            except Exception as exc:
                console.print(f"[red]Code update mislukt: {exc}[/red]")
                return
            _restart_flag[0] = True
            stop_event.set()

        # Optioneel: verbind met NATS event bus
        nats_bus = None
        if resolved_nats_url:
            try:
                import sys as _sys
                # Voeg extensie pad toe voor NatsBus import
                _ext_path = str(Path(__file__).resolve().parent.parent.parent / "data" / "extensions" / "nats")
                if _ext_path not in _sys.path:
                    _sys.path.insert(0, _ext_path)
                from bus import NatsBus
                nats_bus = NatsBus(
                    node_id=node_id,
                    nats_url=resolved_nats_url,
                    heartbeat_interval=30,
                )
                nats_bus.register_task_handler("shell_exec", _shell_exec_handler)
                nats_bus.register_broadcast_handler("code_update", _code_update_handler)
                await nats_bus.connect()
                console.print(f"[green]NATS verbonden: {resolved_nats_url}[/green]")
            except Exception as e:
                console.print(f"[yellow]NATS niet beschikbaar: {e}[/yellow]")

        def _handle_signal(*_: object) -> None:
            stop_event.set()

        loop = _asyncio.get_running_loop()
        for sig in (_signal.SIGINT, _signal.SIGTERM):
            loop.add_signal_handler(sig, _handle_signal)

        await stop_event.wait()
        console.print("\n[dim]Mesh node gestopt.[/dim]")
        if nats_bus:
            await nats_bus.close()
        await server.stop()

        if _restart_flag[0]:
            # Stel restart-commando expliciet samen zodat het werkt ongeacht hoe
            # sys.argv[0] is gezet (bijv. via 'uv run' of direct python -m)
            import os as _os_exec
            import sys as _sys_exec
            _restart_args = [
                _sys_exec.executable, "-m", "cortexbot", "mesh-server",
                "--id", node_id,
                "--port", str(port),
                "--bind", bind,
                "--role", role,
            ]
            if node_name != node_id:
                _restart_args += ["--name", node_name]
            if resolved_nats_url:
                _restart_args += ["--nats", resolved_nats_url]
            if mesh_secret:
                _restart_args += ["--secret", mesh_secret]
            console.print("[dim]Herstart mesh-server...[/dim]")
            _os_exec.execv(_sys_exec.executable, _restart_args)

    asyncio.run(_run())
