"""ManageSandbox tool - on-demand Docker sandboxes."""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

# Shared state module (gezet door SandboxExtension.setup())
_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

import _state as sandbox_state

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,29}$")


def _container_name(name: str) -> str:
    """Volledige container naam met prefix."""
    assert sandbox_state.config is not None
    return f"{sandbox_state.config['container_prefix']}{name}"


def _validate_name(name: str | None) -> str | None:
    """Valideer sandbox naam, return foutmelding of None als OK."""
    if not name:
        return "Naam is verplicht."
    if not _NAME_RE.match(name):
        return (
            f"Ongeldige naam '{name}'. "
            "Gebruik alleen lowercase letters, cijfers, '-' en '_'. "
            "Start met letter/cijfer, max 30 tekens."
        )
    return None


async def _run(args: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    """Run subprocess via asyncio.to_thread met list-format (geen shell injection)."""
    logger.debug("Docker command: {}", " ".join(args))
    result = await asyncio.to_thread(
        subprocess.run,  # noqa: S603 - list-format, geen shell=True
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        logger.warning("Docker command failed ({}): {}", result.returncode, result.stderr.strip())
    return result


class ManageSandbox(Tool):
    name = "manage_sandbox"
    description = (
        "Beheer Docker sandboxes: maak, lijst, voer commando's uit, stop of verwijder containers. "
        "Sandboxes hebben root toegang, netwerk en een persistente /workspace directory."
    )
    required_permission = PermissionLevel.ADMIN

    async def execute(self, **kwargs: Any) -> str:
        if not sandbox_state.config or not sandbox_state.data_dir:
            return "Error: Sandbox extensie niet geinitialiseerd."

        action = kwargs.get("action", "").strip()
        if not action:
            return "Error: 'action' is verplicht. Kies uit: create, list, exec, stop, remove, logs."

        handler = {
            "create": self._create,
            "list": self._list,
            "exec": self._exec,
            "stop": self._stop,
            "remove": self._remove,
            "logs": self._logs,
        }.get(action)

        if not handler:
            return f"Error: Onbekende actie '{action}'. Kies uit: create, list, exec, stop, remove, logs."

        try:
            return await handler(**kwargs)
        except subprocess.TimeoutExpired:
            return f"Error: Timeout bij Docker operatie (actie: {action})."
        except Exception as e:
            logger.exception("Sandbox tool fout bij actie '{}'", action)
            return f"Error: {e}"

    async def _create(self, **kwargs: Any) -> str:
        cfg = sandbox_state.config
        name = kwargs.get("name")
        err = _validate_name(name)
        if err:
            return f"Error: {err}"

        image = kwargs.get("image", cfg["default_image"])
        memory = kwargs.get("memory", cfg["default_memory"])
        cpus = kwargs.get("cpus", cfg["default_cpus"])
        ports = kwargs.get("ports", [])

        container = _container_name(name)

        # Check of container al bestaat
        check = await _run(["docker", "inspect", container], timeout=10)
        if check.returncode == 0:
            return f"Sandbox '{name}' bestaat al. Gebruik 'exec' om commando's uit te voeren."

        # Workspace directory aanmaken
        workspace = sandbox_state.data_dir / name
        workspace.mkdir(parents=True, exist_ok=True)

        cmd = [
            "docker", "run", "-d",
            "--name", container,
            "--network", "bridge",
            "--memory", memory,
            "--cpus", cpus,
            "-v", f"{workspace.resolve()}:/workspace",
            "-w", "/workspace",
        ]

        for port in ports:
            port_str = str(port)
            if re.match(r"^\d+:\d+$", port_str):
                cmd.extend(["-p", port_str])
            else:
                logger.warning("Ongeldige port mapping genegeerd: {}", port_str)

        cmd.append(image)
        cmd.extend(["tail", "-f", "/dev/null"])  # Keep container running

        result = await _run(cmd, timeout=cfg["create_timeout"])
        if result.returncode != 0:
            return f"Error bij aanmaken sandbox: {result.stderr.strip()}"

        short_id = result.stdout.strip()[:12]
        logger.info("Sandbox '{}' aangemaakt ({})", name, short_id)
        return (
            f"Sandbox '{name}' aangemaakt.\n"
            f"Image: {image}, Memory: {memory}, CPUs: {cpus}\n"
            f"Workspace: /workspace (persistent)\n"
            f"Gebruik action 'exec' met name '{name}' om commando's uit te voeren."
        )

    async def _list(self, **kwargs: Any) -> str:
        prefix = sandbox_state.config["container_prefix"]
        result = await _run(
            [
                "docker", "ps", "-a",
                "--filter", f"name={prefix}",
                "--format", "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}",
            ],
            timeout=10,
        )
        if result.returncode != 0:
            return f"Error bij ophalen lijst: {result.stderr.strip()}"

        output = result.stdout.strip()
        if not output or output.count("\n") == 0:
            return "Geen sandboxes gevonden."

        # Strip prefix uit namen voor leesbaarheid
        cleaned = output.replace(prefix, "")
        return f"Actieve sandboxes:\n{cleaned}"

    async def _exec(self, **kwargs: Any) -> str:
        name = kwargs.get("name")
        err = _validate_name(name)
        if err:
            return f"Error: {err}"

        command = kwargs.get("command", "").strip()
        if not command:
            return "Error: 'command' is verplicht voor exec."

        container = _container_name(name)

        # Command gaat als enkel argument naar sh -c, geen host-level shell interpolatie
        result = await _run(
            ["docker", "exec", container, "sh", "-c", command],
            timeout=sandbox_state.config["exec_timeout"],
        )

        output = result.stdout.strip()
        errors = result.stderr.strip()

        parts = []
        if output:
            parts.append(output)
        if errors:
            parts.append(f"[stderr] {errors}")
        if not parts:
            parts.append("(geen output)")

        response = "\n".join(parts)

        # Truncate bij zeer lange output
        if len(response) > 8000:
            response = response[:8000] + "\n... (output afgekapt, gebruik specifiekere commando's)"

        return response

    async def _stop(self, **kwargs: Any) -> str:
        name = kwargs.get("name")
        err = _validate_name(name)
        if err:
            return f"Error: {err}"

        container = _container_name(name)
        result = await _run(["docker", "stop", container], timeout=30)
        if result.returncode != 0:
            return f"Error bij stoppen: {result.stderr.strip()}"

        logger.info("Sandbox '{}' gestopt", name)
        return f"Sandbox '{name}' gestopt."

    async def _remove(self, **kwargs: Any) -> str:
        name = kwargs.get("name")
        err = _validate_name(name)
        if err:
            return f"Error: {err}"

        container = _container_name(name)

        # Stop eerst als de container draait
        await _run(["docker", "stop", container], timeout=30)

        result = await _run(["docker", "rm", container], timeout=30)
        if result.returncode != 0:
            return f"Error bij verwijderen: {result.stderr.strip()}"

        logger.info("Sandbox '{}' verwijderd", name)
        return (
            f"Sandbox '{name}' verwijderd. "
            f"Workspace data in data/extensions/sandbox/data/{name}/ is behouden."
        )

    async def _logs(self, **kwargs: Any) -> str:
        name = kwargs.get("name")
        err = _validate_name(name)
        if err:
            return f"Error: {err}"

        tail = kwargs.get("tail", 50)
        try:
            tail = int(tail)
            tail = max(1, min(tail, 500))
        except (ValueError, TypeError):
            tail = 50

        container = _container_name(name)
        result = await _run(
            ["docker", "logs", "--tail", str(tail), container],
            timeout=15,
        )

        output = result.stdout.strip()
        errors = result.stderr.strip()

        if result.returncode != 0:
            return f"Error bij ophalen logs: {errors}"

        parts = []
        if output:
            parts.append(output)
        if errors:
            parts.append(f"[stderr] {errors}")

        return "\n".join(parts) if parts else "(geen logs)"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create", "list", "exec", "stop", "remove", "logs"],
                    "description": "De actie om uit te voeren.",
                },
                "name": {
                    "type": "string",
                    "description": (
                        "Sandbox naam (lowercase, cijfers, '-', '_', max 30 tekens). "
                        "Verplicht voor alle acties behalve 'list'."
                    ),
                },
                "command": {
                    "type": "string",
                    "description": "Het commando om uit te voeren in de sandbox (alleen voor 'exec').",
                },
                "image": {
                    "type": "string",
                    "description": "Docker image (alleen voor 'create', default: ubuntu:24.04).",
                },
                "memory": {
                    "type": "string",
                    "description": "Memory limiet (alleen voor 'create', default: 4g).",
                },
                "cpus": {
                    "type": "string",
                    "description": "CPU limiet (alleen voor 'create', default: 2).",
                },
                "ports": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Port mappings als 'host:container' (alleen voor 'create').",
                },
                "tail": {
                    "type": "integer",
                    "description": "Aantal log regels (alleen voor 'logs', default: 50, max: 500).",
                },
            },
            "required": ["action"],
        }
