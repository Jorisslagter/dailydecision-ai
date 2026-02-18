"""MCP transport lagen -- communicatie met MCP servers."""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from typing import Any

import httpx
from loguru import logger


class MCPTransport(ABC):
    """Abstract transport voor communicatie met een MCP server."""

    @abstractmethod
    async def start(self) -> None:
        """Start de transport verbinding."""

    @abstractmethod
    async def send(self, message: dict[str, Any]) -> dict[str, Any]:
        """Stuur een JSON-RPC bericht en wacht op response."""

    @abstractmethod
    async def close(self) -> None:
        """Sluit de transport verbinding."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Check of de transport verbinding actief is."""


class StdioTransport(MCPTransport):
    """Communicatie met een MCP server via stdin/stdout (JSON-RPC)."""

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._command = command
        self._args = args or []
        self._env = env
        self._timeout = timeout
        self._process: asyncio.subprocess.Process | None = None
        self._request_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None

    # Veilige env vars die naar MCP subprocessen mogen.
    # Voorkomt dat API keys, tokens etc. uitlekken.
    _ENV_WHITELIST = frozenset({
        "PATH", "HOME", "USER", "TMPDIR", "NODE_ENV",
        "LANG", "LC_ALL", "LC_CTYPE", "TERM",
    })

    async def start(self) -> None:
        """Start het subprocess en begin met lezen van stdout."""
        import os
        # Gefilterde environment: alleen whitelisted vars
        proc_env = {k: v for k, v in os.environ.items() if k in self._ENV_WHITELIST}
        # Server-specifieke env vars mogen wel (expliciet geconfigureerd in mcp.json)
        if self._env:
            proc_env.update(self._env)

        self._process = await asyncio.create_subprocess_exec(
            self._command,
            *self._args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=proc_env,
            limit=10 * 1024 * 1024,  # 10MB buffer voor grote MCP responses (bv. Playwright snapshots)
        )
        self._reader_task = asyncio.create_task(self._read_loop())
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        logger.debug("MCP stdio transport gestart: {} {}", self._command, " ".join(self._args))

    async def _read_loop(self) -> None:
        """Lees continu JSON-RPC responses van stdout."""
        if not self._process or not self._process.stdout:
            return

        while True:
            try:
                line = await self._process.stdout.readline()
                if not line:
                    break  # Process beindigd
                line = line.strip()
                if not line:
                    continue

                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Ongeldig JSON van MCP server: {}", line[:200])
                    continue

                # Match response op request ID
                msg_id = message.get("id")
                if msg_id is not None and msg_id in self._pending:
                    future = self._pending.pop(msg_id)
                    if not future.done():
                        future.set_result(message)
                else:
                    # Notificatie of onverwacht bericht
                    logger.debug("MCP notificatie: {}", message.get("method", "onbekend"))

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Fout in MCP read loop: {}", e)
                break

    async def _drain_stderr(self) -> None:
        """Lees stderr continu om pipe-deadlocks te voorkomen."""
        if not self._process or not self._process.stderr:
            return
        while True:
            try:
                line = await self._process.stderr.readline()
                if not line:
                    break
                logger.debug("MCP stderr [{}]: {}", self._command, line.decode(errors="replace").strip())
            except asyncio.CancelledError:
                break
            except Exception:
                break

    async def send(self, message: dict[str, Any]) -> dict[str, Any]:
        """Stuur een JSON-RPC bericht en wacht op response."""
        if not self._process or not self._process.stdin:
            raise ConnectionError("MCP transport niet verbonden")

        self._request_id += 1
        message["jsonrpc"] = "2.0"
        message["id"] = self._request_id

        future: asyncio.Future[dict[str, Any]] = asyncio.get_event_loop().create_future()
        self._pending[self._request_id] = future

        payload = json.dumps(message) + "\n"
        self._process.stdin.write(payload.encode())
        await self._process.stdin.drain()

        try:
            return await asyncio.wait_for(future, timeout=self._timeout)
        except asyncio.TimeoutError:
            self._pending.pop(self._request_id, None)
            logger.warning("MCP timeout na {}s voor request {}", self._timeout, message.get("method", "?"))
            raise TimeoutError(f"MCP server response timeout ({self._timeout}s)")

    async def close(self) -> None:
        """Sluit het subprocess netjes af."""
        for task_attr in ("_reader_task", "_stderr_task"):
            task = getattr(self, task_attr, None)
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                setattr(self, task_attr, None)

        if self._process:
            try:
                self._process.terminate()
                try:
                    await asyncio.wait_for(self._process.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    self._process.kill()
                    await self._process.wait()
            except ProcessLookupError:
                pass  # Process al gestopt
            self._process = None

        # Annuleer openstaande futures
        for future in self._pending.values():
            if not future.done():
                future.cancel()
        self._pending.clear()

        logger.debug("MCP stdio transport gesloten")

    @property
    def is_connected(self) -> bool:
        return self._process is not None and self._process.returncode is None


class HttpTransport(MCPTransport):
    """Communicatie met een MCP server via HTTP (Streamable HTTP transport)."""

    def __init__(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._url = url
        self._headers = headers or {}
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._request_id = 0
        self._connected = False
        self._session_id: str | None = None

    async def start(self) -> None:
        """Start de HTTP client."""
        self._client = httpx.AsyncClient(
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                **self._headers,
            },
            timeout=httpx.Timeout(self._timeout),
        )
        self._connected = True
        logger.debug("MCP HTTP transport gestart: {}", self._url)

    async def send(self, message: dict[str, Any]) -> dict[str, Any]:
        """Stuur een JSON-RPC bericht via HTTP POST."""
        if not self._client:
            raise ConnectionError("MCP HTTP transport niet verbonden")

        self._request_id += 1
        message["jsonrpc"] = "2.0"
        message["id"] = self._request_id

        # Notificaties (geen id verwacht) sturen we ook via POST
        is_notification = "notifications/" in message.get("method", "")

        try:
            headers: dict[str, str] = {}
            if self._session_id:
                headers["Mcp-Session-Id"] = self._session_id

            response = await self._client.post(
                self._url,
                json=message,
                headers=headers,
            )

            # Bewaar session ID als de server die meestuurt
            if "mcp-session-id" in response.headers:
                self._session_id = response.headers["mcp-session-id"]

            if is_notification:
                return {}

            content_type = response.headers.get("content-type", "")

            if "text/event-stream" in content_type:
                return self._parse_sse(response.text)

            return response.json()

        except httpx.TimeoutException:
            logger.warning("MCP HTTP timeout na {}s voor {}", self._timeout, message.get("method", "?"))
            raise TimeoutError(f"MCP HTTP response timeout ({self._timeout}s)")
        except Exception as e:
            logger.error("MCP HTTP fout: {}", e)
            return {"error": {"message": str(e)}}

    @staticmethod
    def _parse_sse(text: str) -> dict[str, Any]:
        """Parse SSE response en retourneer het laatste JSON-RPC bericht."""
        last_data: dict[str, Any] = {}
        for line in text.splitlines():
            if line.startswith("data: "):
                try:
                    last_data = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
        return last_data or {"error": {"message": "Geen geldig SSE antwoord ontvangen"}}

    async def close(self) -> None:
        """Sluit de HTTP client."""
        self._connected = False
        if self._client:
            await self._client.aclose()
            self._client = None
        self._session_id = None
        logger.debug("MCP HTTP transport gesloten")

    @property
    def is_connected(self) -> bool:
        return self._connected and self._client is not None
