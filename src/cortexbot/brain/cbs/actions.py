"""ActionExecutor -- voer CBS flow acties uit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.brain.cbs.models import FlowAction
from cortexbot.brain.cbs.state import FlowInstance

if TYPE_CHECKING:
    from cortexbot.brain.hormonal import HormonalSystem
    from cortexbot.store.database import Database


class ActionExecutor:
    """Voert programmatische acties uit voor CBS flows."""

    def __init__(
        self,
        db: Database | None = None,
        hormonal: HormonalSystem | None = None,
    ) -> None:
        self._db = db
        self._hormonal = hormonal
        # Callback voor flow chaining (wordt gezet door FlowEngine)
        self.on_trigger_flow: Any = None
        self.on_cancel_flow: Any = None

    async def execute(
        self,
        action: FlowAction,
        instance: FlowInstance,
    ) -> None:
        """Voer een enkele actie uit."""
        atype = action.type

        if atype == "emit_event":
            self._emit_event(action)
        elif atype == "set_variable":
            self._set_variable(action, instance)
        elif atype == "trigger_flow":
            await self._trigger_flow(action, instance)
        elif atype == "cancel_flow":
            await self._cancel_flow(action, instance)
        elif atype == "store_memory":
            await self._store_memory(action, instance)
        else:
            logger.debug("Onbekend action type: {}", atype)

    def _emit_event(self, action: FlowAction) -> None:
        if self._hormonal and action.event:
            self._hormonal.emit(action.event)

    def _set_variable(self, action: FlowAction, instance: FlowInstance) -> None:
        if action.variable:
            instance.variables[action.variable] = action.value

    async def _trigger_flow(self, action: FlowAction, instance: FlowInstance) -> None:
        if self.on_trigger_flow and action.flow_id:
            await self.on_trigger_flow(action.flow_id, instance.session_id)

    async def _cancel_flow(self, action: FlowAction, instance: FlowInstance) -> None:
        if self.on_cancel_flow and action.flow_id:
            await self.on_cancel_flow(action.flow_id, instance.session_id)

    async def _store_memory(self, action: FlowAction, instance: FlowInstance) -> None:
        if not self._db or not action.content:
            return
        # Substitueer variabelen in content
        content = action.content
        for name, value in instance.variables.items():
            content = content.replace(f"{{{name}}}", str(value))
        try:
            import uuid
            await self._db.insert("memories", {
                "id": str(uuid.uuid4()),
                "content": content,
                "layer": action.layer,
                "importance": action.importance,
                "metadata": "{}",
            })
        except Exception as e:
            logger.warning("CBS store_memory mislukt: {}", e)
