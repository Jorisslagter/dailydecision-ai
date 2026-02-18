"""ManageFlows tool -- beheer CBS flows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

if TYPE_CHECKING:
    from cortexbot.brain.cbs.engine import FlowEngine
    from cortexbot.brain.cbs.registry import FlowRegistry


class ManageFlows(Tool):
    name = "manage_flows"
    description = (
        "Beheer CBS flows (stateful multi-turn behavioral flows). "
        "Acties: list (toon alle flow-definities), "
        "active (toon actieve flows voor huidige sessie), "
        "reload (herlaad flow-definities uit YAML), "
        "cancel (annuleer een actieve flow instance), "
        "dryrun (start een flow in simulatie-modus: side-effect tools worden niet uitgevoerd)."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(
        self,
        registry: FlowRegistry,
        engine: FlowEngine,
        on_reload: Any = None,
    ) -> None:
        self._registry = registry
        self._engine = engine
        self._on_reload = on_reload

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "list": self._list,
            "active": self._active,
            "reload": self._reload,
            "cancel": self._cancel,
            "dryrun": self._dryrun,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return await actions[action](**kwargs)

    async def _list(self, **_: Any) -> str:
        flows = self._registry.list_flows()
        if not flows:
            return "Geen CBS flows gevonden in data/cbs/."
        lines = []
        for f in flows:
            triggers = ", ".join(c.type for c in f.trigger.conditions)
            steps = " -> ".join(s.id for s in f.steps)
            lines.append(f"- {f.id}: {f.name}\n  triggers: [{triggers}] | stappen: {steps}")
        return "\n".join(lines)

    async def _active(self, session_id: str = "", **_: Any) -> str:
        if not session_id:
            return "Parameter 'session_id' is vereist."
        active = self._engine.get_active_flows(session_id)
        if not active:
            return "Geen actieve flows voor deze sessie."
        lines = []
        for a in active:
            lines.append(
                f"- {a['flow_name']} (stap: {a['current_step']}, "
                f"beurten: {a['total_turns']})"
            )
        return "\n".join(lines)

    async def _reload(self, **_: Any) -> str:
        count = self._registry.load()
        return f"{count} CBS flow(s) herladen."

    async def _cancel(self, instance_id: str = "", session_id: str = "", **_: Any) -> str:
        if not session_id:
            return "Parameter 'session_id' is vereist."
        cancelled = await self._engine.cancel_session_flows(session_id)
        return f"{cancelled} actieve flow(s) geannuleerd."

    async def _dryrun(self, flow_id: str = "", session_id: str = "", **_: Any) -> str:
        if not flow_id:
            return "Parameter 'flow_id' is vereist. Gebruik action=list om beschikbare flows te zien."
        if not session_id:
            return "Parameter 'session_id' is vereist."
        return await self._engine.start_dry_run(flow_id, session_id)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "active", "reload", "cancel", "dryrun"],
                    "description": "De actie om uit te voeren.",
                },
                "flow_id": {
                    "type": "string",
                    "description": "Flow ID (vereist voor dryrun).",
                },
                "session_id": {
                    "type": "string",
                    "description": "Sessie ID (vereist voor active/cancel/dryrun).",
                },
                "instance_id": {
                    "type": "string",
                    "description": "Instance ID van een specifieke flow (optioneel voor cancel).",
                },
            },
            "required": ["action"],
        }
