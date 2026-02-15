"""aiohttp HTTP server voor mesh communicatie."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from aiohttp import web
from loguru import logger

from cortexbot.mesh.models import NodeCapabilities, NodeInfo

if TYPE_CHECKING:
    from cortexbot.mesh.models import MeshConfig
    from cortexbot.mesh.registry import NodeRegistry
    from cortexbot.tools.registry import ToolRegistry


class MeshServer:
    """HTTP API server die mesh endpoints exposed voor peer communicatie."""

    def __init__(
        self,
        mesh_config: MeshConfig,
        registry: NodeRegistry,
        tool_registry: ToolRegistry,
        secret: str,
        version: str = "",
    ) -> None:
        self._config = mesh_config
        self._registry = registry
        self._tool_registry = tool_registry
        self._secret = secret
        self._version = version
        self._start_time = time.monotonic()
        self._active_tasks = 0
        self._app: web.Application | None = None
        self._runner: web.AppRunner | None = None

    def _check_auth(self, request: web.Request) -> bool:
        """Valideer Bearer token."""
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        return auth[7:] == self._secret

    @web.middleware
    async def _auth_middleware(
        self, request: web.Request, handler: Any
    ) -> web.StreamResponse:
        if not self._check_auth(request):
            raise web.HTTPUnauthorized(text="Invalid or missing Bearer token")
        return await handler(request)

    def _get_local_info(self) -> NodeInfo:
        """Bouw NodeInfo voor deze node."""
        node = self._config.node
        uptime = int(time.monotonic() - self._start_time)

        # Dynamische capabilities: combineer config + actuele tools
        tool_names = [t.name for t in self._tool_registry.list_tools()]
        caps = NodeCapabilities(
            hardware=list(self._config.capabilities.hardware),
            tools=tool_names,
            services=list(self._config.capabilities.services),
            tags=list(self._config.capabilities.tags),
        )

        return NodeInfo(
            id=node.id,
            name=node.name,
            role=node.role,
            status="busy" if self._active_tasks > 0 else "online",
            version=self._version,
            uptime_seconds=uptime,
            active_tasks=self._active_tasks,
            capabilities=caps,
        )

    async def handle_health(self, request: web.Request) -> web.Response:
        """GET /mesh/health -- basis node info voor heartbeats."""
        info = self._get_local_info()
        # Health retourneert geen capabilities (lightweight)
        return web.json_response({
            "id": info.id,
            "name": info.name,
            "role": info.role,
            "status": info.status,
            "version": info.version,
            "uptime_seconds": info.uptime_seconds,
            "active_tasks": info.active_tasks,
        })

    async def handle_capabilities(self, request: web.Request) -> web.Response:
        """GET /mesh/capabilities -- volledige capabilities."""
        info = self._get_local_info()
        return web.json_response(info.capabilities.to_dict())

    async def start(self) -> None:
        """Start de HTTP server als achtergrondtask."""
        self._app = web.Application(middlewares=[self._auth_middleware])
        self._app.router.add_get("/mesh/health", self.handle_health)
        self._app.router.add_get("/mesh/capabilities", self.handle_capabilities)

        self._runner = web.AppRunner(self._app)
        await self._runner.setup()

        port = self._config.node.api_port
        site = web.TCPSite(self._runner, "0.0.0.0", port)
        await site.start()
        logger.info("Mesh server gestart op poort {}", port)

    async def stop(self) -> None:
        """Graceful shutdown."""
        if self._runner:
            await self._runner.cleanup()
            self._runner = None
            self._app = None
            logger.info("Mesh server gestopt")
