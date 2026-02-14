"""Shell exec tool met sandbox integratie."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cortexbot.models.types import PermissionLevel
from cortexbot.security.sandbox import execute_sandboxed
from cortexbot.tools.base import Tool


class ShellExec(Tool):
    name = "shell_exec"
    description = "Voer een shell commando uit (whitelist-beperkt, binnen workspace)"
    required_permission = PermissionLevel.EXECUTE

    def __init__(self, workspace: Path, timeout: int = 30) -> None:
        self.workspace = workspace
        self.timeout = timeout

    async def execute(self, command: str = "", **kwargs: Any) -> str:
        if not command:
            return "Error: commando is vereist"

        result = execute_sandboxed(
            command=command,
            workspace=self.workspace,
            timeout=self.timeout,
        )

        output_parts: list[str] = []
        if result.stdout:
            output_parts.append(result.stdout)
        if result.stderr:
            output_parts.append(f"STDERR: {result.stderr}")
        if result.timed_out:
            output_parts.append(f"(timeout na {self.timeout}s)")

        output = "\n".join(output_parts) if output_parts else "(geen output)"
        return f"Exit code: {result.returncode}\n{output}"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Het uit te voeren shell commando",
                }
            },
            "required": ["command"],
        }
