"""ManageTasks tool -- laat de LLM een visuele takenlijst bijhouden tijdens uitvoering."""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

from cortexbot.brain.task_tracker import TaskStatus, TaskTracker
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool


class ManageTasks(Tool):
    """Beheer een visuele takenlijst voor de gebruiker tijdens complexe taken."""

    name = "manage_tasks"
    description = (
        "Beheer een visuele takenlijst. "
        "Acties: create (maak taak aan), update (wijzig status), list (toon taken)."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, tracker: TaskTracker) -> None:
        self._tracker = tracker

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "create": self._create,
            "update": self._update,
            "list": self._list,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return actions[action](**kwargs)

    def _create(self, subject: str = "", **_: Any) -> str:
        if not subject:
            return "Parameter 'subject' is vereist."

        try:
            task = self._tracker.create(subject)
        except ValueError as e:
            return f"Fout: {e}"

        logger.info("Task aangemaakt via tool: {} -- {}", task.id, task.subject)
        return f"Taak aangemaakt: {task.id} -- {task.subject}"

    def _update(self, task_id: str = "", status: str = "", **_: Any) -> str:
        if not task_id:
            return "Parameter 'task_id' is vereist."
        if not status:
            return "Parameter 'status' is vereist."

        try:
            task_status = TaskStatus(status)
        except ValueError:
            valid = ", ".join(s.value for s in TaskStatus)
            return f"Ongeldige status '{status}'. Kies uit: {valid}"

        task = self._tracker.update_status(task_id, task_status)
        if task is None:
            return f"Taak '{task_id}' niet gevonden."

        return f"Taak '{task_id}' bijgewerkt naar {task_status.value}."

    def _list(self, **_: Any) -> str:
        tasks = self._tracker.tasks
        if not tasks:
            return "Geen taken."

        items = []
        for t in tasks:
            items.append({"id": t.id, "subject": t.subject, "status": t.status.value})
        return json.dumps(items, indent=2, ensure_ascii=False)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create", "update", "list"],
                    "description": "De actie om uit te voeren.",
                },
                "subject": {
                    "type": "string",
                    "description": "Korte beschrijving van de taak (max 100 tekens, voor create actie).",
                },
                "task_id": {
                    "type": "string",
                    "description": "ID van de taak (voor update actie).",
                },
                "status": {
                    "type": "string",
                    "enum": ["pending", "in_progress", "completed"],
                    "description": "Nieuwe status (voor update actie).",
                },
            },
            "required": ["action"],
        }
