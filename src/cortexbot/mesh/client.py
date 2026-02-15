"""HTTP client voor communicatie met mesh peers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
from loguru import logger

from cortexbot.mesh.models import NodeCapabilities, NodeInfo

if TYPE_CHECKING:
    from cortexbot.mesh.models import PeerConfig


class MeshClient:
    """Async HTTP client voor mesh peer communicatie.

    Bouwt URLs strikt op uit PeerConfig (hostname + port) om SSRF te voorkomen.
    """

    def __init__(self, secret: str, timeout: float = 5.0) -> None:
        self._secret = secret
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                headers={"Authorization": f"Bearer {self._secret}"},
            )
        return self._client

    def _base_url(self, peer: PeerConfig) -> str:
        """Bouw base URL uit peer config (geen willekeurige URLs)."""
        return f"http://{peer.tailscale_hostname}:{peer.api_port}"

    async def health_check(self, peer: PeerConfig) -> NodeInfo | None:
        """GET /mesh/health -- retourneert NodeInfo of None bij fout."""
        client = await self._ensure_client()
        url = f"{self._base_url(peer)}/mesh/health"
        try:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
            return NodeInfo(
                id=data["id"],
                name=data.get("name", data["id"]),
                role=data.get("role", "general"),
                status=data.get("status", "online"),
                version=data.get("version", ""),
                uptime_seconds=data.get("uptime_seconds", 0),
                active_tasks=data.get("active_tasks", 0),
            )
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            logger.debug("Health check mislukt voor {}: {}", peer.id, exc)
            return None

    async def get_capabilities(self, peer: PeerConfig) -> NodeCapabilities | None:
        """GET /mesh/capabilities -- retourneert NodeCapabilities of None bij fout."""
        client = await self._ensure_client()
        url = f"{self._base_url(peer)}/mesh/capabilities"
        try:
            resp = await client.get(url)
            resp.raise_for_status()
            return NodeCapabilities.from_dict(resp.json())
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            logger.debug("Capabilities ophalen mislukt voor {}: {}", peer.id, exc)
            return None

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
