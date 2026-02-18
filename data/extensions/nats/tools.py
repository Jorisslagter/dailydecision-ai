"""NatsMeshTool -- LLM tool voor NATS event bus communicatie."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

import _nats_state as nats_state

_ACTIONS = ["publish", "broadcast", "delegate", "nodes"]


class NatsMeshTool(Tool):
    name = "nats_mesh"
    description = (
        "Communiceer via het NATS event bus netwerk met andere nodes. "
        "Acties: publish (event sturen), broadcast (naar alle nodes), "
        "delegate (taak uitvoeren op andere node), nodes (bekende nodes tonen)."
    )
    required_permission = PermissionLevel.EXECUTE

    async def execute(self, **kwargs: Any) -> str:
        if not nats_state.bus:
            return "NATS extensie is niet verbonden. Controleer of de NATS server draait."

        action = kwargs.get("action", "").strip()
        if not action:
            return f"Error: 'action' is verplicht. Kies uit: {', '.join(_ACTIONS)}."

        handler = {
            "publish": self._publish,
            "broadcast": self._broadcast,
            "delegate": self._delegate,
            "nodes": self._nodes,
        }.get(action)

        if not handler:
            return f"Error: Onbekende actie '{action}'. Kies uit: {', '.join(_ACTIONS)}."

        try:
            return await handler(**kwargs)
        except Exception as e:
            return f"NATS fout: {e}"

    async def _publish(self, **kwargs: Any) -> str:
        subject = kwargs.get("subject", "").strip()
        message = kwargs.get("message", "")
        if not subject:
            return "Error: 'subject' is verplicht voor publish."
        # Begrens subject tot cortex.* namespace om willekeurige pub te voorkomen
        if not subject.startswith("cortex."):
            subject = f"cortex.event.{nats_state.node_id}.{subject}"
        await nats_state.bus.publish(subject, {"message": message})
        return f"Event gepubliceerd op '{subject}'."

    async def _broadcast(self, **kwargs: Any) -> str:
        message = kwargs.get("message", "")
        if not message:
            return "Error: 'message' is verplicht voor broadcast."
        await nats_state.bus.broadcast({"message": message, "type": "broadcast"})
        return f"Broadcast verstuurd naar alle nodes: {message[:100]}"

    async def _delegate(self, **kwargs: Any) -> str:
        target = kwargs.get("target_node", "").strip()
        tool = kwargs.get("tool", "").strip()
        args = kwargs.get("args", {})
        timeout = float(kwargs.get("timeout", nats_state.task_timeout))

        if not target:
            return "Error: 'target_node' is verplicht voor delegate."
        if not tool:
            return "Error: 'tool' is verplicht voor delegate."

        result = await nats_state.bus.request(
            target,
            {"tool": tool, "args": args},
            timeout=timeout,
        )

        if result.get("success"):
            return f"Taak '{tool}' op '{target}' geslaagd:\n{result.get('result', '')}"
        else:
            return f"Taak '{tool}' op '{target}' mislukt: {result.get('error', 'onbekend')}"

    async def _nodes(self, **kwargs: Any) -> str:
        nodes = nats_state.known_nodes
        if not nodes:
            return (
                "Geen nodes gezien via NATS.\n"
                "Nodes adverteren zichzelf via heartbeats elke 30s — "
                "wacht even of controleer of andere nodes verbonden zijn."
            )

        now = time.time()
        lines = [f"Bekende NATS nodes ({len(nodes)}):"]
        for node_id, data in sorted(nodes.items()):
            last_seen = data.get("_last_seen", 0)
            age = int(now - last_seen)
            status = data.get("status", "?")
            mood = data.get("mood", "")
            stale = " [verouderd]" if age > 120 else ""
            lines.append(f"  {node_id}: {status} (gezien {age}s geleden{stale})")
            if mood:
                lines.append(f"    Stemming: {mood}")
        return "\n".join(lines)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": _ACTIONS,
                    "description": "De actie om uit te voeren.",
                },
                "subject": {
                    "type": "string",
                    "description": "NATS subject voor publish. Automatisch prefix 'cortex.event.{node_id}.' als geen cortex.* prefix.",
                },
                "message": {
                    "type": "string",
                    "description": "Bericht inhoud voor publish of broadcast.",
                },
                "target_node": {
                    "type": "string",
                    "description": "Node ID om een taak op te delegeren (voor delegate).",
                },
                "tool": {
                    "type": "string",
                    "description": "Tool naam om uit te voeren op de remote node (voor delegate).",
                },
                "args": {
                    "type": "object",
                    "description": "Argumenten voor de tool (voor delegate).",
                },
                "timeout": {
                    "type": "number",
                    "description": f"Timeout in seconden voor delegate (default: {nats_state.task_timeout}).",
                },
            },
            "required": ["action"],
        }
