"""Typer CLI applicatie voor CortexBot."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import typer
from loguru import logger
from rich.console import Console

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

    def __init__(self, bus: Any, settings: Any, db: Any = None) -> None:
        from cortexbot.bus.queue import MessageBus
        self._bus: MessageBus = bus
        self._settings = settings
        self._db = db
        self._adapters: dict[str, Any] = {}
        self._agents: dict[str, Any] = {}
        self._tasks: list[asyncio.Task] = []
        self._contact_cache: dict[tuple[str, str], dict[str, Any] | None] = {}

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
                trust_level=TrustLevel(agent_data.get("trust_level", "owner")),
                permission_level=PermissionLevel(agent_data.get("permission_level", "execute")),
                allowed_tools=agent_data.get("allowed_tools"),
                blocked_tools=agent_data.get("blocked_tools", []),
                can_spawn_agents=agent_data.get("can_spawn_agents", []),
                can_contact=agent_data.get("can_contact"),
                max_iterations=agent_data.get("max_iterations", 25),
                max_tokens_per_task=agent_data.get("max_tokens_per_task", 100_000),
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
            return DiscordAdapter(config, self._bus, agent_profile)
        elif config.adapter_type == "whatsapp":
            from cortexbot.connections.whatsapp import WhatsAppAdapter
            return WhatsAppAdapter(config, self._bus, agent_profile)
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
                trust_level=TrustLevel(agent_data.get("trust_level", "owner")),
                permission_level=PermissionLevel(agent_data.get("permission_level", "execute")),
                allowed_tools=agent_data.get("allowed_tools"),
                blocked_tools=agent_data.get("blocked_tools", []),
                can_spawn_agents=agent_data.get("can_spawn_agents", []),
                can_contact=agent_data.get("can_contact"),
                max_iterations=agent_data.get("max_iterations", 25),
                max_tokens_per_task=agent_data.get("max_tokens_per_task", 100_000),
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
        import json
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
            conn = sqlite3.connect(str(self._db.db_path))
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

    def setup_contact_resolvers(self) -> None:
        """Koppel contact resolver en agent resolver aan alle adapters."""
        for adapter in self._adapters.values():
            adapter.contact_resolver = self.resolve_contact
            # Koppel agent resolver als de adapter het ondersteunt
            if hasattr(adapter, "agent_resolver"):
                adapter.agent_resolver = self.get_agent


# --- Core setup helper ---


async def _setup_core(
    restart_event: asyncio.Event | None = None,
) -> tuple:
    """Initialiseer de kern-componenten (db, llm, bus, tools, sandbox, cortex)."""
    from cortexbot.brain.cortex import Cortex
    from cortexbot.brain.llm import LLMClient
    from cortexbot.bus.queue import MessageBus
    from cortexbot.security.sandbox import DockerSandbox
    from cortexbot.store.database import Database
    from cortexbot.tools.agents import ManageAgents
    from cortexbot.tools.contacts import ManageContacts
    from cortexbot.tools.filesystem import EditFile, ListDir, ReadFile, WriteFile
    from cortexbot.tools.interaction import AskUser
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
    )

    tools = ToolRegistry()
    tools.register(ReadFile(workspace))
    tools.register(WriteFile(workspace, protected_patterns=settings.protected_patterns))
    tools.register(EditFile(workspace, protected_patterns=settings.protected_patterns))
    tools.register(ListDir(workspace))
    tools.register(ShellExec(sandbox))
    tools.register(ManageAgents(settings.connections_config_path))
    tools.register(ManageContacts(db, settings.connections_config_path))

    # Search tools
    tools.register(GrepSearch(workspace))
    tools.register(GlobFind(workspace))

    # Web tools
    tools.register(WebSearch(settings.search_api_url, settings.search_api_key))
    tools.register(WebFetch(max_size_kb=settings.web_fetch_max_size_kb))

    # AskUser tool
    ask_user = AskUser(bus)
    tools.register(ask_user)

    if restart_event is not None:
        from cortexbot.tools.server import RestartServer
        tools.register(RestartServer(restart_event, db=db))

    # Cross-connection messaging
    from cortexbot.tools.messaging import SendMessage
    send_msg = SendMessage(bus, db=db)
    tools.register(send_msg)

    projects_dir = workspace / settings.projects_dir
    projects_dir.mkdir(parents=True, exist_ok=True)

    cortex = Cortex(settings, db, llm, bus, tools)

    # ManageSession tool: heeft session_manager nodig, dus na Cortex creatie
    from cortexbot.tools.session import ManageSession
    tools.register(ManageSession(cortex.session_manager, llm))

    # ManagePurposes tool (callback wordt later gezet na Hypothalamus init)
    from cortexbot.tools.purposes import ManagePurposes
    tools.register(ManagePurposes(settings.purposes_dir))

    # ManageSkills tool + SkillRegistry
    from cortexbot.brain.skills import SkillRegistry
    from cortexbot.tools.skills import ManageSkills
    skill_registry = SkillRegistry(settings.skills_dir)
    skill_registry.load()
    cortex._skill_registry = skill_registry
    tools.register(ManageSkills(settings.skills_dir, on_changed=skill_registry.load))

    # MCP client integratie
    mcp_manager = None
    if settings.mcp_enabled:
        from cortexbot.mcp.manager import MCPManager
        mcp_manager = MCPManager(settings.mcp_config_path)
        mcp_tool_count = await mcp_manager.initialize(tools)
        if mcp_tool_count > 0:
            logger.info("{} MCP tools geregistreerd", mcp_tool_count)

    # Hook registry (altijd aanwezig, ook zonder extensions)
    from cortexbot.brain.hooks import HookRegistry
    hook_registry = HookRegistry()
    cortex._hook_registry = hook_registry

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
        )
        ext_count = await extension_registry.load_all()
        if ext_count > 0:
            logger.info("{} extensions geladen", ext_count)

    return db, llm, bus, tools, sandbox, cortex, mcp_manager, extension_registry


async def _run_chat(message: str | None = None, rebirth: bool = False) -> None:
    """Start het chat systeem."""
    from cortexbot.brain.io import OutputFormatter, TaskParser

    db, llm, bus, tools, sandbox, cortex, mcp_manager, extension_registry = await _setup_core()

    if rebirth:
        console.print("[yellow]Rebirth: alle state wordt gewist...[/yellow]")
        await cortex.reset()

    # Laad connection configuratie
    manager = ConnectionManager(bus, settings, db=db)
    manager.load_config()
    cortex._connections_info = manager.get_connections_info()

    # Update send_message tool met bekende connecties en agent mapping
    from cortexbot.tools.messaging import SendMessage
    send_tool = tools.get("send_message")
    if isinstance(send_tool, SendMessage):
        send_tool.update_known_connections(list(manager.adapters.keys()))
        send_tool.update_connection_agent_map(manager.get_connection_agent_map())

    # Koppel config reload callback aan ManageAgents tool
    from cortexbot.tools.agents import ManageAgents
    manage_tool = tools.get("manage_agents")
    if isinstance(manage_tool, ManageAgents):
        manage_tool._on_config_changed = manager.reload_agents

    # Koppel contact cache invalidatie aan ManageContacts tool
    from cortexbot.tools.contacts import ManageContacts
    contacts_tool = tools.get("manage_contacts")
    if isinstance(contacts_tool, ManageContacts):
        contacts_tool._on_contacts_changed = manager.invalidate_contact_cache

    # Koppel contact resolvers aan adapters
    manager.setup_contact_resolvers()

    if message:
        # Enkel bericht modus
        parser = TaskParser()
        formatter = OutputFormatter()

        cortex.on_debug = formatter.print_debug
        cortex.on_thinking = (
            lambda label: formatter.start_thinking(label) if label else formatter.stop_thinking()
        )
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

        task = parser.parse(message)
        from cortexbot.bus.events import InboundMessage
        msg = InboundMessage(task=task, source="cli")
        bus.register_adapter("cli")
        await bus.publish_inbound(msg)

        dispatch_task = asyncio.create_task(bus.dispatch_inbound())
        try:
            response = await bus.get_outbound(timeout=300, adapter_id="cli")
            formatter.format_response(response)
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

        # Configureer CLI adapter
        formatter = OutputFormatter()
        parser = TaskParser()
        cli_adapter._formatter = formatter
        cli_adapter._parser = parser
        cli_adapter._cortex = cortex
        cli_adapter._settings = settings

        cortex.on_debug = formatter.print_debug
        cortex.on_thinking = (
            lambda label: formatter.start_thinking(label) if label else formatter.stop_thinking()
        )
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

        dispatch_task = asyncio.create_task(bus.dispatch_inbound())
        try:
            await cli_adapter.run_repl()
        finally:
            dispatch_task.cancel()

    # Cleanup
    if extension_registry:
        for ext_id in list(extension_registry._manifests):
            await extension_registry.unload(ext_id)
    await cortex.session_manager.cancel_pending_compactions()
    await manager.stop_all()
    if mcp_manager:
        await mcp_manager.shutdown()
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
) -> None:
    """Lees berichten van stdin en toon responses in serve modus."""
    from cortexbot.brain.io import TaskParser
    from cortexbot.bus.events import InboundMessage

    adapter_id = "serve-stdin"
    bus.register_adapter(adapter_id)
    parser = TaskParser()

    session_id = await cortex.session_manager.get_or_create(
        source=adapter_id, reply_to="", user_id="serve-user"
    )

    async def _read_stdin() -> None:
        loop = asyncio.get_event_loop()
        while True:
            try:
                line = await loop.run_in_executor(None, sys.stdin.readline)
            except (ValueError, OSError):
                # stdin is gesloten (shutdown)
                break
            if not line:  # EOF
                break
            line = line.strip()
            if not line:
                continue

            task = parser.parse(line)
            msg = InboundMessage(
                task=task,
                session_id=session_id,
                source=adapter_id,
                agent_profile=agent_profile,
            )
            await bus.publish_inbound(msg)

    async def _write_stdout() -> None:
        while True:
            response = await bus.get_outbound(adapter_id=adapter_id)
            console.print(f"\n[bold]cortex>[/bold] {response.content}\n")

    read_task = asyncio.create_task(_read_stdin())
    write_task = asyncio.create_task(_write_stdout())
    try:
        await asyncio.gather(read_task, write_task)
    except asyncio.CancelledError:
        read_task.cancel()
        write_task.cancel()


async def _run_serve() -> None:
    """Start CortexBot in headless modus met stdin input."""
    restart_event = asyncio.Event()

    db, llm, bus, tools, sandbox, cortex, mcp_manager, extension_registry = await _setup_core(
        restart_event=restart_event,
    )

    # Serve mode: toon relevante activiteit op de console
    def _serve_debug(mod: str, msg: str) -> None:
        logger.debug("{}: {}", mod, msg)
        # Toon alleen interessante modules op de console
        if mod in ("Cortex", "Amygdala", "Tools", "Cerebellum"):
            console.print(f"  [dim]{mod:>12}[/dim] {msg}")

    cortex.on_debug = _serve_debug
    await cortex.initialize()

    bus.on_inbound(cortex.handle_message)
    bus.configure_debounce(
        default_seconds=settings.debounce_default_seconds,
        overrides=settings.debounce_overrides,
        bypass_sources={"hypothalamus"},
        max_wait_seconds=settings.debounce_max_wait_seconds,
    )
    dispatch_task = asyncio.create_task(bus.dispatch_inbound())

    manager = ConnectionManager(bus, settings, db=db)
    manager.load_config()
    cortex._connections_info = manager.get_connections_info()

    # Update send_message tool met bekende connecties en agent mapping
    from cortexbot.tools.messaging import SendMessage
    send_tool = tools.get("send_message")
    if isinstance(send_tool, SendMessage):
        send_tool.update_known_connections(list(manager.adapters.keys()))
        send_tool.update_connection_agent_map(manager.get_connection_agent_map())

    # Koppel config reload callback aan ManageAgents tool
    from cortexbot.tools.agents import ManageAgents
    manage_tool = tools.get("manage_agents")
    if isinstance(manage_tool, ManageAgents):
        manage_tool._on_config_changed = manager.reload_agents

    # Koppel contact cache invalidatie aan ManageContacts tool
    from cortexbot.tools.contacts import ManageContacts
    contacts_tool = tools.get("manage_contacts")
    if isinstance(contacts_tool, ManageContacts):
        contacts_tool._on_contacts_changed = manager.invalidate_contact_cache

    # Koppel contact resolvers aan adapters
    manager.setup_contact_resolvers()

    # Haal het main agent profile op voor stdin berichten
    from cortexbot.models.agents import AgentProfile, TrustLevel
    from cortexbot.models.types import PermissionLevel

    main_agent = manager.get_agent("main") or AgentProfile(
        name="main",
        trust_level=TrustLevel.OWNER,
        permission_level=PermissionLevel.ADMIN,
    )

    # --- Hypothalamus (Purpose Driver) ---
    hypothalamus = None
    if settings.purpose_enabled:
        from cortexbot.brain.hypothalamus import Hypothalamus, NotifyTarget
        from cortexbot.bus.events import InboundMessage as HypInbound
        from cortexbot.models.types import Task as HypTask

        async def _purpose_trigger(
            purpose_id: str,
            prompt: str,
            max_tokens: int,
            notify_targets: list[NotifyTarget],
        ) -> None:
            """Callback: stuur purpose als InboundMessage door de Cortex pipeline."""
            task = HypTask(
                description=prompt,
                context={"purpose_id": purpose_id, "max_tokens_per_run": max_tokens},
            )
            bus.register_adapter("hypothalamus")
            msg = HypInbound(
                task=task,
                source="hypothalamus",
                agent_profile=main_agent,
            )
            await bus.publish_inbound(msg)

            # Wacht op response
            try:
                response = await asyncio.wait_for(
                    bus.get_outbound(adapter_id="hypothalamus"),
                    timeout=300,
                )
                await hypothalamus.record_result(
                    purpose_id,
                    success=response.success,
                    tokens_used=response.metadata.get("tokens", 0),
                    response_preview=response.content[:500],
                    task_id=response.task_id,
                )

                # Stuur notificaties door de brain
                for nt in notify_targets:
                    should_notify = (
                        nt.on == "always"
                        or (nt.on == "success" and response.success)
                        or (nt.on == "failure" and not response.success)
                    )
                    if not should_notify:
                        continue
                    notify_prompt = (
                        f"Stuur een korte samenvatting van dit purpose-resultaat "
                        f"naar {nt.target} via send_message. "
                        f"Purpose: {purpose_id}. Resultaat:\n{response.content[:1000]}"
                    )
                    notify_task = HypTask(
                        description=notify_prompt,
                        context={"purpose_id": purpose_id, "notify": True},
                    )
                    notify_msg = HypInbound(
                        task=notify_task,
                        source="hypothalamus",
                        agent_profile=main_agent,
                    )
                    await bus.publish_inbound(notify_msg)
                    try:
                        await asyncio.wait_for(
                            bus.get_outbound(adapter_id="hypothalamus"),
                            timeout=60,
                        )
                    except asyncio.TimeoutError:
                        logger.warning("Notify timeout voor {} -> {}", purpose_id, nt.target)

            except asyncio.TimeoutError:
                logger.error("Purpose {} timeout na 300s", purpose_id)
                await hypothalamus.record_result(purpose_id, False, 0, "Timeout")

        hypothalamus = Hypothalamus(
            db=db,
            settings=settings,
            on_trigger=_purpose_trigger,
            known_connections=list(manager.adapters.keys()),
            error_capture=cortex.error_capture,
        )
        await hypothalamus.initialize()
        hypothalamus.start_pulse_loop()

        # Koppel reload callback aan ManagePurposes tool
        from cortexbot.tools.purposes import ManagePurposes
        purposes_tool = tools.get("manage_purposes")
        if isinstance(purposes_tool, ManagePurposes):
            purposes_tool._on_changed = hypothalamus.reload

        console.print(
            f"  [dim]Hypothalamus[/dim] {len(hypothalamus.purposes)} purposes geladen "
            f"(pulse elke {settings.purpose_pulse_interval}s)"
        )

    # Start externe adapters (niet CLI) + stdin loop
    await manager.start_all(exclude_types={"cli"})
    stdin_task = asyncio.create_task(_serve_stdin_loop(bus, cortex, main_agent))

    console.print("[bold green]CortexBot serve modus gestart[/bold green]")
    console.print("[dim]Typ een bericht of druk Ctrl+C om te stoppen[/dim]")

    try:
        # Wacht op restart signaal OF cancellation
        await restart_event.wait()
        logger.info("Restart signaal ontvangen, server wordt herstart...")
    except asyncio.CancelledError:
        pass
    finally:
        stdin_task.cancel()

        # Cleanup met timeout zodat een hangende connectie de herstart niet blokkeert
        is_restart = restart_event.is_set()
        if is_restart:
            console.print("\n[yellow]Herstart bezig... even geduld.[/yellow]")

        async def _cleanup() -> None:
            if extension_registry:
                for ext_id in list(extension_registry._manifests):
                    await extension_registry.unload(ext_id)
            if hypothalamus:
                console.print("[dim]  Purposes stoppen...[/dim]")
                await hypothalamus.stop()
            console.print("[dim]  Sessies afronden...[/dim]")
            await cortex.session_manager.cancel_pending_compactions()
            await bus.shutdown()
            dispatch_task.cancel()
            console.print("[dim]  Connecties sluiten...[/dim]")
            await manager.stop_all()
            if mcp_manager:
                console.print("[dim]  MCP servers afsluiten...[/dim]")
                await mcp_manager.shutdown()
            sandbox.stop()
            await llm.close()
            await db.close()

        try:
            await asyncio.wait_for(_cleanup(), timeout=10.0)
        except asyncio.TimeoutError:
            logger.warning("Cleanup timeout na 10s, forceer herstart")
        console.print("[dim]CortexBot gestopt.[/dim]")

        # Bij restart: execv vervangt het hele proces, stdin cleanup niet nodig.
        # Dit MOET voor stdin.close() omdat close() blokkeert op macOS
        # zolang de readline-thread in _serve_stdin_loop wacht op input.
        if restart_event.is_set():
            _exec_restart()

        # Sluit stdin zodat de blokkerende readline-thread in
        # _serve_stdin_loop stopt (retourneert EOF).
        try:
            sys.stdin.close()
        except OSError:
            pass


@app.command()
def chat(
    message: str = typer.Argument(None, help="Optioneel: enkel bericht (geen REPL)"),
    rebirth: bool = typer.Option(False, "--rebirth", "--reset", help="Wis alle state en start opnieuw"),
) -> None:
    """Start een interactieve chat sessie, of stuur een enkel bericht."""
    _setup_logging()

    if not settings.openrouter_api_key.get_secret_value():
        console.print(
            "[red]CORTEX_OPENROUTER_API_KEY is niet geconfigureerd.[/red]\n"
            "Kopieer .env.example naar .env en vul je API key in."
        )
        raise typer.Exit(1)

    asyncio.run(_run_chat(message, rebirth=rebirth))


@app.command()
def serve() -> None:
    """Start CortexBot in headless modus (Discord, WhatsApp, etc. zonder CLI)."""
    _setup_logging()

    if not settings.openrouter_api_key.get_secret_value():
        console.print(
            "[red]CORTEX_OPENROUTER_API_KEY is niet geconfigureerd.[/red]\n"
            "Kopieer .env.example naar .env en vul je API key in."
        )
        raise typer.Exit(1)

    try:
        asyncio.run(_run_serve())
    except KeyboardInterrupt:
        pass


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
        console.print(f"  Models: heavy={settings.model_heavy}")
        console.print(f"          medium={settings.model_medium}")
        console.print(f"          light={settings.model_light}")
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
        max_tokens = profile.get("max_tokens_per_task", 100_000)
        blocked = profile.get("blocked_tools", [])
        allowed = profile.get("allowed_tools")

        trust_color = {"owner": "green", "trusted": "yellow", "external": "red"}.get(trust, "white")
        console.print(f"  [bold]{name}[/bold]  [{trust_color}]{trust}[/{trust_color}] / {perm}")

        # Tools
        if allowed is not None:
            if allowed:
                console.print(f"    tools: alleen {', '.join(allowed)}")
            else:
                console.print(f"    tools: [dim]geen (leeg whitelist)[/dim]")
        if blocked:
            console.print(f"    blocked: {', '.join(blocked)}")

        # Spawning
        if spawn:
            console.print(f"    spawn: {', '.join(spawn)}")
        else:
            console.print(f"    spawn: [dim]niet toegestaan[/dim]")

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

        if not overview:
            console.print("\n  [dim]Geen purposes gevonden in data/purposes/[/dim]\n")
            return

        console.print()
        for p in overview:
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
                console.print(f"    {preview}")
            console.print()

    asyncio.run(_show_history())
