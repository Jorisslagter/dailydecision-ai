"""Shell exec tool met Docker sandbox en host executor integratie."""

from __future__ import annotations

from typing import Any

from loguru import logger

from cortexbot.models.agents import AgentProfile, TrustLevel
from cortexbot.models.types import PermissionLevel
from cortexbot.security.sandbox import DockerSandbox, Executor, HostExecutor
from cortexbot.tools.base import Tool


class ShellExec(Tool):
    name = "shell_exec"
    description = (
        "Voer een shell commando uit. Afhankelijk van je trust level draait dit "
        "in een geisoleerde Docker container of direct op de host. "
        "Het project is gemount op /workspace. Je hebt volledige rechten: "
        "packages installeren, scripts draaien, services opstarten, etc."
    )
    required_permission = PermissionLevel.EXECUTE

    # Wordt dynamisch gezet door cortex.py voor elke taak
    active_agent_profile: AgentProfile | None = None

    def __init__(
        self,
        sandbox: DockerSandbox,
        host_executor: HostExecutor | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.host_executor = host_executor

    def _select_executor(self) -> Executor:
        """Kies executor op basis van trust level. Veilig-by-default: Docker sandbox."""
        profile = self.active_agent_profile
        if (
            profile is not None
            and profile.trust_level == TrustLevel.OWNER
            and self.host_executor is not None
        ):
            logger.debug("Host executor geselecteerd voor OWNER agent '{}'", profile.name)
            return self.host_executor

        logger.debug(
            "Docker sandbox geselecteerd (trust={})",
            profile.trust_level.value if profile else "geen profiel",
        )
        return self.sandbox

    async def execute(self, command: str = "", **kwargs: Any) -> str:
        if not command:
            return "Error: commando is vereist"

        executor = self._select_executor()
        result = executor.execute(command)

        output_parts: list[str] = []
        if result.stdout:
            output_parts.append(result.stdout)
        if result.stderr:
            output_parts.append(f"STDERR: {result.stderr}")
        if result.timed_out:
            timeout_val = getattr(executor, "timeout", "?")
            output_parts.append(f"(timeout na {timeout_val}s)")

        output = "\n".join(output_parts) if output_parts else "(geen output)"
        return f"Exit code: {result.returncode}\n{output}"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": (
                        "Het uit te voeren shell commando. "
                        "Draait in een Docker container of op de host, "
                        "afhankelijk van je trust level."
                    ),
                }
            },
            "required": ["command"],
        }
