"""aiohttp HTTP server voor mesh communicatie."""

from __future__ import annotations

import ssl
import time
from collections import defaultdict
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
        bind_host: str = "127.0.0.1",
        rate_limit_per_min: int = 60,
        tls_cert_path: str = "",
        tls_key_path: str = "",
        tls_ca_path: str = "",
    ) -> None:
        self._config = mesh_config
        self._registry = registry
        self._tool_registry = tool_registry
        self._secret = secret
        self._version = version
        self._bind_host = bind_host
        self._rate_limit_per_min = rate_limit_per_min
        self._tls_cert_path = tls_cert_path
        self._tls_key_path = tls_key_path
        self._tls_ca_path = tls_ca_path
        self._start_time = time.monotonic()
        self._active_tasks = 0
        self._app: web.Application | None = None
        self._runner: web.AppRunner | None = None

        # Rate limiting state: IP -> list of request timestamps
        self._request_log: dict[str, list[float]] = defaultdict(list)

    def _check_auth(self, request: web.Request) -> bool:
        """Valideer Bearer token."""
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        return auth[7:] == self._secret

    def _check_rate_limit(self, request: web.Request) -> bool:
        """Check rate limit per IP. Retourneert True als request is toegestaan."""
        if self._rate_limit_per_min <= 0:
            return True

        # Gebruik X-Forwarded-For als beschikbaar (achter reverse proxy)
        ip = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if not ip:
            peername = request.transport.get_extra_info("peername") if request.transport else None
            ip = peername[0] if peername else "unknown"

        now = time.monotonic()
        window = 60.0  # 1 minuut

        # Verwijder oude entries
        timestamps = self._request_log[ip]
        self._request_log[ip] = [t for t in timestamps if now - t < window]

        if len(self._request_log[ip]) >= self._rate_limit_per_min:
            logger.warning("Rate limit bereikt voor IP {}: {}/min", ip, self._rate_limit_per_min)
            return False

        self._request_log[ip].append(now)
        return True

    @web.middleware
    async def _auth_middleware(
        self, request: web.Request, handler: Any
    ) -> web.StreamResponse:
        # Rate limit check VOOR auth (voorkomt brute force)
        if not self._check_rate_limit(request):
            raise web.HTTPTooManyRequests(text="Rate limit exceeded")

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
        """GET /mesh/capabilities -- gefilterde capabilities (geen tool-namen)."""
        info = self._get_local_info()
        caps = info.capabilities.to_dict()
        # Filter tool-namen uit: lekt interne architectuur
        caps["tools"] = [f"tool_{i}" for i in range(len(caps.get("tools", [])))]
        caps["tool_count"] = len(info.capabilities.tools)
        return web.json_response(caps)

    def _build_ssl_context(self) -> ssl.SSLContext | None:
        """Bouw SSLContext als TLS geconfigureerd is. Ondersteunt mTLS via CA cert."""
        if not self._tls_cert_path or not self._tls_key_path or self._tls_cert_path == "." or self._tls_key_path == ".":
            return None
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(self._tls_cert_path, self._tls_key_path)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2

            # mTLS: vereis client certificate als CA pad geconfigureerd is
            if self._tls_ca_path:
                ctx.load_verify_locations(self._tls_ca_path)
                ctx.verify_mode = ssl.CERT_REQUIRED
                logger.info("mTLS geconfigureerd: client certificates vereist")
            else:
                logger.info("TLS geconfigureerd voor mesh server (zonder mTLS)")

            return ctx
        except (ssl.SSLError, OSError) as e:
            logger.error("TLS configuratie mislukt: {}", e)
            return None

    async def start(self) -> None:
        """Start de HTTP server als achtergrondtask."""
        self._app = web.Application(middlewares=[self._auth_middleware])
        self._app.router.add_get("/mesh/health", self.handle_health)
        self._app.router.add_get("/mesh/capabilities", self.handle_capabilities)

        self._runner = web.AppRunner(self._app)
        await self._runner.setup()

        port = self._config.node.api_port
        ssl_context = self._build_ssl_context()

        # Warn als niet-localhost bind zonder TLS
        if self._bind_host != "127.0.0.1" and not ssl_context:
            logger.warning(
                "Mesh server bindt op {} ZONDER TLS -- gebruik een reverse proxy of configureer TLS",
                self._bind_host,
            )

        site = web.TCPSite(self._runner, self._bind_host, port, ssl_context=ssl_context)
        await site.start()
        proto = "https" if ssl_context else "http"
        logger.info("Mesh server gestart op {}://{}:{}", proto, self._bind_host, port)

    async def stop(self) -> None:
        """Graceful shutdown."""
        if self._runner:
            await self._runner.cleanup()
            self._runner = None
            self._app = None
            logger.info("Mesh server gestopt")
