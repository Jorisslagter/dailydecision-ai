"""MCPClient -- verbinding met een enkele MCP server."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

from loguru import logger

from cortexbot.mcp.transport import MCPTransport

SCREENSHOT_DIR = Path(".playwright/screenshots")
MAX_SCREENSHOTS = 50
MAX_RESULT_CHARS = 50_000  # Beperk tool resultaten om LLM context niet te overspoelen


class MCPClient:
    """Client voor communicatie met een MCP server."""

    def __init__(self, server_id: str, transport: MCPTransport) -> None:
        self._server_id = server_id
        self._transport = transport
        self._tools: list[dict[str, Any]] = []
        self._initialized = False

    @property
    def server_id(self) -> str:
        return self._server_id

    @property
    def tools(self) -> list[dict[str, Any]]:
        return self._tools

    @property
    def is_connected(self) -> bool:
        return self._transport.is_connected and self._initialized

    async def connect(self) -> None:
        """Start transport en initialiseer de MCP verbinding."""
        await self._transport.start()

        # MCP initialize
        response = await self._transport.send({
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "CortexBot",
                    "version": "1.0.0",
                },
            },
        })

        if "error" in response:
            raise ConnectionError(f"MCP initialize mislukt: {response['error']}")

        # Stuur initialized notificatie
        await self._transport.send({
            "method": "notifications/initialized",
            "params": {},
        })

        # Haal beschikbare tools op
        tools_response = await self._transport.send({
            "method": "tools/list",
            "params": {},
        })

        if "result" in tools_response:
            self._tools = tools_response["result"].get("tools", [])

        self._initialized = True
        logger.info(
            "MCP server '{}' verbonden: {} tools beschikbaar",
            self._server_id,
            len(self._tools),
        )

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Roep een tool aan op de MCP server."""
        if not self.is_connected:
            return f"Error: MCP server '{self._server_id}' is niet verbonden"

        response = await self._transport.send({
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments or {},
            },
        })

        if "error" in response:
            error = response["error"]
            return f"MCP error: {error.get('message', str(error))}"

        result = response.get("result", {})
        content_parts = result.get("content", [])

        # Combineer alle content parts tot een string
        parts = []
        for part in content_parts:
            if part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif part.get("type") == "image":
                path = self._save_screenshot(part)
                if path:
                    parts.append(f"[screenshot opgeslagen: {path}]")
                else:
                    parts.append("[afbeelding kon niet worden opgeslagen]")
            else:
                parts.append(str(part))

        result_text = "\n".join(parts) if parts else "(geen output)"
        if len(result_text) > MAX_RESULT_CHARS:
            result_text = result_text[:MAX_RESULT_CHARS] + "\n... (afgekapt na 50K tekens)"
        return result_text

    def _save_screenshot(self, image_part: dict[str, Any]) -> str | None:
        """Sla base64 image data op als bestand. Retourneert pad of None bij fout."""
        try:
            data = image_part.get("data", "")
            if not data:
                return None

            SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
            self._cleanup_screenshots()

            mime = image_part.get("mimeType", "image/png")
            ext = "png" if "png" in mime else "jpg"
            filename = f"screenshot_{int(time.time())}_{self._server_id}.{ext}"
            filepath = SCREENSHOT_DIR / filename

            filepath.write_bytes(base64.b64decode(data))
            logger.debug("Screenshot opgeslagen: {}", filepath)
            return str(filepath)
        except Exception as e:
            logger.error("Fout bij opslaan screenshot: {}", e)
            return None

    @staticmethod
    def _cleanup_screenshots() -> None:
        """Verwijder oudste screenshots als limiet bereikt is."""
        if not SCREENSHOT_DIR.exists():
            return
        files = sorted(SCREENSHOT_DIR.glob("screenshot_*"), key=lambda f: f.stat().st_mtime)
        while len(files) > MAX_SCREENSHOTS:
            files.pop(0).unlink(missing_ok=True)

    async def close(self) -> None:
        """Sluit de verbinding met de MCP server."""
        self._initialized = False
        self._tools.clear()
        await self._transport.close()
        logger.debug("MCP client '{}' gesloten", self._server_id)
