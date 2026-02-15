"""ManageProcesses tool -- laat de LLM achtergrondprocessen monitoren en beheren."""

from __future__ import annotations

import time
from typing import Any

from cortexbot.brain.process_registry import ProcessRegistry, ProcessStatus
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool


class ManageProcesses(Tool):
    """Beheer achtergrondprocessen: bekijk output, stop processen, etc."""

    name = "manage_processes"
    description = (
        "Beheer achtergrondprocessen die via shell_exec met background=True gestart zijn. "
        "Acties: list (toon alle processen), output (bekijk output), kill (stop proces), "
        "wait (wacht tot proces klaar is)."
    )
    required_permission = PermissionLevel.EXECUTE

    def __init__(self, registry: ProcessRegistry) -> None:
        self._registry = registry

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "list": self._list,
            "output": self._output,
            "kill": self._kill,
            "wait": self._wait,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"

        handler = actions[action]
        # kill en wait zijn async
        if action in ("kill", "wait"):
            return await handler(**kwargs)
        return handler(**kwargs)

    def _list(self, **_: Any) -> str:
        processes = self._registry.list_all()
        if not processes:
            return "Geen achtergrondprocessen."

        lines: list[str] = []
        for proc in processes:
            elapsed = time.monotonic() - proc.started_at
            cmd_short = proc.command[:50] + "..." if len(proc.command) > 50 else proc.command
            status = proc.status.value
            if proc.exit_code is not None and proc.status != ProcessStatus.RUNNING:
                status += f" (exit={proc.exit_code})"
            lines.append(f"  {proc.id}  {status:20s}  {elapsed:.0f}s  {cmd_short}")

        return "Achtergrondprocessen:\n" + "\n".join(lines)

    def _output(self, process_id: str = "", tail: int = 50, **_: Any) -> str:
        if not process_id:
            return "Parameter 'process_id' is vereist."

        output = self._registry.get_output(process_id, tail=tail)
        if output is None:
            return f"Proces '{process_id}' niet gevonden."

        proc = self._registry.get(process_id)
        header = f"Output van {process_id} (status: {proc.status.value}):" if proc else ""
        return f"{header}\n{output}"

    async def _kill(self, process_id: str = "", **_: Any) -> str:
        if not process_id:
            return "Parameter 'process_id' is vereist."

        success = await self._registry.kill(process_id)
        if not success:
            return f"Proces '{process_id}' niet gevonden."

        return f"Proces '{process_id}' gestopt."

    async def _wait(self, process_id: str = "", timeout: int = 30, **_: Any) -> str:
        if not process_id:
            return "Parameter 'process_id' is vereist."

        proc = await self._registry.wait(process_id, timeout=timeout)
        if proc is None:
            return f"Proces '{process_id}' niet gevonden."

        if proc.status == ProcessStatus.RUNNING:
            return f"Proces '{process_id}' is nog bezig (timeout na {timeout}s wachten)."

        output = self._registry.get_output(process_id, tail=20)
        return (
            f"Proces '{process_id}' klaar: {proc.status.value} (exit={proc.exit_code})\n"
            f"Laatste output:\n{output}"
        )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "output", "kill", "wait"],
                    "description": "De actie om uit te voeren.",
                },
                "process_id": {
                    "type": "string",
                    "description": "ID van het proces (bijv. 'proc-1'). Vereist voor output, kill en wait.",
                },
                "tail": {
                    "type": "integer",
                    "description": "Aantal laatste regels output om te tonen (default 50).",
                    "default": 50,
                },
                "timeout": {
                    "type": "integer",
                    "description": "Maximale wachttijd in seconden (voor wait actie, default 30).",
                    "default": 30,
                },
            },
            "required": ["action"],
        }
