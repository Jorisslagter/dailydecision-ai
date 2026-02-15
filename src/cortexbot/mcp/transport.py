"""MCP transport lagen -- communicatie met MCP servers."""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from typing import Any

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
        )
        self._reader_task = asyncio.create_task(self._read_loop())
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
        if self._reader_task:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
            self._reader_task = None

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
