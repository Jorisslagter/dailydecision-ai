"""Shell exec tool met Docker sandbox en host executor integratie."""

from __future__ import annotations

import re
from typing import Any

from loguru import logger

from cortexbot.models.agents import AgentProfile, TrustLevel
from cortexbot.models.types import PermissionLevel
from cortexbot.security.sandbox import DockerSandbox, Executor, HostExecutor
from cortexbot.tools.base import Tool

# Patronen die toegang tot .env / secrets proberen te krijgen.
# Defense-in-depth: injection detectie (validation.py) blokkeert deze ook
# in tool argumenten, maar een LLM kan zelf besluiten .env te lezen.
# Patroon dat directe gog CLI aanroepen detecteert -- moet via gog_exec tool
_GOG_DIRECT_PATTERN = re.compile(r"^\s*gog\s+", re.IGNORECASE)

_ENV_ACCESS_PATTERNS = [
    re.compile(r"\bcat\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\bless\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\bmore\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\bhead\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\btail\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\bgrep\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\bsed\b.*\.env\b", re.IGNORECASE),
    re.compile(r"\bawk\b.*\.env\b", re.IGNORECASE),
    re.compile(r"\bvi[m]?\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\bnano\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\bcp\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\bsource\s+.*\.env\b", re.IGNORECASE),
    re.compile(r"\b(?:printenv|env)\s*[|>]", re.IGNORECASE),
    re.compile(r"\bexport\s+-p\b", re.IGNORECASE),
    re.compile(r"\bset\s*[|>]", re.IGNORECASE),
]


def _is_env_access(command: str) -> bool:
    """Check of het commando probeert .env of environment secrets te lezen."""
    return any(p.search(command) for p in _ENV_ACCESS_PATTERNS)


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
        process_registry: Any = None,  # ProcessRegistry | None
    ) -> None:
        self.sandbox = sandbox
        self.host_executor = host_executor
        self.process_registry: Any = process_registry  # Wordt later geïnjecteerd

    def _select_executor(self) -> Executor:
        """Kies executor op basis van trust level. Veilig-by-default: Docker sandbox."""
        profile = self.active_agent_profile

        # OWNER agent met host executor → draai op host
        if (
            profile is not None
            and profile.trust_level == TrustLevel.OWNER
            and self.host_executor is not None
        ):
            logger.debug("Host executor geselecteerd voor OWNER agent '{}'", profile.name)
            return self.host_executor

        # CLI modus: geen profiel = OWNER (directe terminal toegang)
        if profile is None and self.host_executor is not None:
            logger.debug("Host executor geselecteerd voor CLI modus (geen profiel = OWNER)")
            return self.host_executor

        logger.debug(
            "Docker sandbox geselecteerd (trust={})",
            profile.trust_level.value if profile else "geen profiel",
        )
        return self.sandbox

    async def execute(self, command: str = "", background: bool = False, **kwargs: Any) -> str:
        if not command:
            return "Error: commando is vereist"

        # Defense-in-depth: blokkeer .env / secrets access
        if _is_env_access(command):
            logger.warning("Shell .env access geblokkeerd: {}", command[:120])
            return "GEBLOKKEERD: Toegang tot .env bestanden en environment secrets is niet toegestaan."

        # Redirect gog CLI naar gog_exec tool (voor aliassen, auth checks, security)
        if _GOG_DIRECT_PATTERN.search(command):
            logger.info("Shell gog commando omgeleid naar gog_exec: {}", command[:80])
            return (
                "GEBLOKKEERD: Gebruik de gog_exec tool in plaats van shell_exec voor gog commando's. "
                "Voorbeeld: gog_exec(service=cal, command=\"events list --account x\"). "
                "LET OP: calendar heet 'cal', niet 'calendar'."
            )

        executor = self._select_executor()

        # Background mode: start proces via ProcessRegistry
        if background:
            if self.process_registry is None:
                return "Error: achtergrondprocessen zijn niet beschikbaar (geen ProcessRegistry)"

            try:
                proc = await self.process_registry.start(
                    command=command,
                    executor_cwd=executor.workspace,
                    env=getattr(executor, "_env", None),
                )
                return (
                    f"Proces gestart: {proc.id} (pid={proc.pid}) -- "
                    f"gebruik manage_processes om output te bekijken of te stoppen."
                )
            except ValueError as e:
                return f"Error: {e}"
            except RuntimeError as e:
                return f"Error: {e}"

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
                },
                "background": {
                    "type": "boolean",
                    "description": (
                        "Draai het commando op de achtergrond. "
                        "Handig voor langlopende taken (builds, servers, etc.). "
                        "Gebruik manage_processes om output te bekijken of te stoppen."
                    ),
                    "default": False,
                },
            },
            "required": ["command"],
        }
