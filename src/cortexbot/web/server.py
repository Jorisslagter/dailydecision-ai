"""Dashboard server -- aiohttp app met REST API, WebSocket en static file serving."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import web
from loguru import logger

from cortexbot.web.api import setup_routes
from cortexbot.web.ws import WebSocketHub

if TYPE_CHECKING:
    from cortexbot.brain.cortex import Cortex
    from cortexbot.brain.hypothalamus import Hypothalamus
    from cortexbot.bus.queue import MessageBus
    from cortexbot.store.database import Database


class DashboardServer:
    """Web dashboard voor real-time debugging en monitoring.

    Start een aiohttp server die:
    - REST endpoints serveert voor data queries
    - WebSocket hub draait voor real-time event streaming
    - Static files serveert voor de React frontend (als web/dist/ bestaat)
    - Cortex callbacks wrapt voor live broadcast
    """

    def __init__(
        self,
        cortex: Cortex,
        db: Database,
        bus: MessageBus,
        host: str = "127.0.0.1",
        port: int = 8420,
        api_token: str = "",
        hypothalamus: Hypothalamus | None = None,
        restart_event: asyncio.Event | None = None,
    ) -> None:
        self._cortex = cortex
        self._db = db
        self._bus = bus
        self._host = host
        self._port = port
        self._api_token = api_token
        self._hypothalamus = hypothalamus
        self._restart_event = restart_event

        self._ws_hub = WebSocketHub()
        self._app = web.Application(middlewares=[self._error_middleware])
        self._runner: web.AppRunner | None = None
        self._status_task: asyncio.Task | None = None

        # Bewaar originele callbacks voor cleanup
        self._original_callbacks: dict[str, Any] = {}

    @property
    def ws_hub(self) -> WebSocketHub:
        """Publieke toegang tot de WebSocket hub."""
        return self._ws_hub

    @web.middleware
    async def _error_middleware(
        self,
        request: web.Request,
        handler: Any,
    ) -> web.Response:
        """Globale error handler + optionele token auth."""
        # Token auth (als geconfigureerd)
        if self._api_token and not request.path.startswith("/ws"):
            token = request.headers.get("Authorization", "").removeprefix("Bearer ")
            if not token:
                token = request.query.get("token", "")
            if token != self._api_token:
                return web.json_response({"error": "Unauthorized"}, status=401)

        try:
            return await handler(request)
        except web.HTTPException:
            raise
        except Exception as e:
            logger.error("Dashboard API error: {} {}: {}", request.method, request.path, e)
            return web.json_response({"error": str(e)}, status=500)

    async def start(self) -> None:
        """Start de dashboard server."""
        # Inject dependencies in app
        self._app["db"] = self._db
        self._app["cortex"] = self._cortex
        self._app["bus"] = self._bus
        self._app["ws_hub"] = self._ws_hub
        self._app["hypothalamus"] = self._hypothalamus
        self._app["restart_event"] = self._restart_event

        # API routes
        setup_routes(self._app)

        # WebSocket
        self._app.router.add_get("/ws", self._ws_hub.handle)

        # Static files (gebouwde frontend)
        static_dir = Path(__file__).parent.parent.parent.parent / "web" / "dist"
        if static_dir.is_dir():
            # SPA: API routes krijgen voorrang, rest valt terug naar index.html
            self._app.router.add_get("/{path:.*}", self._serve_static)
            self._app["static_dir"] = static_dir
            logger.info("Dashboard static files: {}", static_dir)
        else:
            logger.info(
                "Dashboard static files niet gevonden ({}). "
                "Start de Vite dev server voor frontend development.",
                static_dir,
            )

        # Hook callbacks
        self._hook_callbacks()

        # Start server
        self._runner = web.AppRunner(self._app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self._host, self._port)
        await site.start()

        # Periodieke status broadcast
        self._status_task = asyncio.create_task(self._status_loop())

        logger.info("Dashboard gestart op http://{}:{}", self._host, self._port)

    async def stop(self) -> None:
        """Stop de dashboard server."""
        if self._status_task:
            self._status_task.cancel()
            try:
                await self._status_task
            except asyncio.CancelledError:
                pass

        # Restore originele callbacks
        self._unhook_callbacks()

        await self._ws_hub.close_all()

        if self._runner:
            await self._runner.cleanup()

        logger.info("Dashboard gestopt")

    # --- Callback hooking ---

    def _hook_callbacks(self) -> None:
        """Wrap Cortex callbacks: originele blijft werken + WS broadcast."""
        cortex = self._cortex
        hub = self._ws_hub

        # on_debug
        orig_debug = cortex.on_debug
        self._original_callbacks["on_debug"] = orig_debug

        def debug_wrapper(module: str, msg: str, elapsed_ms: int | None = None) -> None:
            if orig_debug:
                orig_debug(module, msg, elapsed_ms)
            hub.broadcast(
                "debug",
                {
                    "module": module,
                    "message": msg,
                    "elapsed_ms": elapsed_ms,
                },
            )

        cortex.on_debug = debug_wrapper

        # on_token
        orig_token = cortex.on_token
        self._original_callbacks["on_token"] = orig_token

        def token_wrapper(token: str) -> None:
            if orig_token:
                orig_token(token)
            hub.broadcast("tokens", {"token": token})

        cortex.on_token = token_wrapper

        # on_thinking
        orig_thinking = cortex.on_thinking
        self._original_callbacks["on_thinking"] = orig_thinking

        def thinking_wrapper(label: str | None) -> None:
            if orig_thinking:
                orig_thinking(label)
            hub.broadcast("thinking", {"label": label})

        cortex.on_thinking = thinking_wrapper

        # on_task_start
        orig_task = cortex.on_task_start
        self._original_callbacks["on_task_start"] = orig_task

        def task_wrapper(source: str, description: str, context: dict) -> None:
            if orig_task:
                orig_task(source, description, context)
            hub.broadcast(
                "task",
                {
                    "source": source,
                    "description": description,
                },
            )

        cortex.on_task_start = task_wrapper

        # on_tool_display
        orig_tool = cortex.on_tool_display
        self._original_callbacks["on_tool_display"] = orig_tool

        def tool_wrapper(tool_name: str, arguments: dict, result: str) -> None:
            if orig_tool:
                orig_tool(tool_name, arguments, result)
            # Truncate result voor WS (kan groot zijn)
            hub.broadcast(
                "tool",
                {
                    "name": tool_name,
                    "arguments": arguments,
                    "result": result[:500] if result else "",
                },
            )

        cortex.on_tool_display = tool_wrapper

        # on_agent_context
        orig_agent = cortex.on_agent_context
        self._original_callbacks["on_agent_context"] = orig_agent

        def agent_wrapper(
            agent: str,
            trust: str,
            mode: str,
            session_id: str | None,
        ) -> None:
            if orig_agent:
                orig_agent(agent, trust, mode, session_id)
            hub.broadcast(
                "agent",
                {
                    "agent": agent,
                    "trust": trust,
                    "mode": mode,
                    "session_id": session_id,
                },
            )

        cortex.on_agent_context = agent_wrapper

    def _unhook_callbacks(self) -> None:
        """Restore originele callbacks."""
        cortex = self._cortex
        for name, orig in self._original_callbacks.items():
            setattr(cortex, name, orig)
        self._original_callbacks.clear()

    # --- Periodieke status ---

    async def _status_loop(self) -> None:
        """Broadcast status elke 5 seconden."""
        while True:
            await asyncio.sleep(5)
            if self._ws_hub.client_count == 0:
                continue
            try:
                from cortexbot.monitor import fetch_monitor_data

                data = await fetch_monitor_data(self._db)
                # Voeg hormonal live toe
                try:
                    state = self._cortex.hormonal.get_state()
                    data["hormonal_live"] = {
                        "mood": state.mood,
                        "dopamine": state.dopamine,
                        "serotonine": state.serotonine,
                        "noradrenaline": state.noradrenaline,
                        "cortisol": state.cortisol,
                        "oxytocine": state.oxytocine,
                        "endorfine": state.endorfine,
                    }
                except Exception:
                    pass
                self._ws_hub.broadcast("status", data)
            except Exception as e:
                logger.debug("Dashboard status broadcast fout: {}", e)

    # --- Static file serving ---

    async def _serve_static(self, request: web.Request) -> web.Response:
        """Serve static files met SPA fallback naar index.html."""
        static_dir: Path = request.app["static_dir"]
        path = request.match_info.get("path", "")

        # Probeer exact bestand
        file_path = static_dir / path
        if file_path.is_file() and static_dir in file_path.resolve().parents:
            return web.FileResponse(file_path)

        # SPA fallback
        index = static_dir / "index.html"
        if index.is_file():
            return web.FileResponse(index)

        return web.Response(text="Not Found", status=404)
