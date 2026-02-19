"""TaskTracker -- in-memory takenlijst voor visuele voortgangsweergave tijdens process_task."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from loguru import logger

_MAX_TASKS = 50
_MAX_SUBJECT_LENGTH = 100
_MAX_DISPLAY = 5

# Strip ANSI escape sequences en non-printable characters
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\].*?\x07")
_NON_PRINTABLE_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


@dataclass
class TrackedTask:
    id: str
    subject: str
    status: TaskStatus = TaskStatus.PENDING


class TaskTracker:
    """In-memory state voor taken binnen een enkele process_task uitvoering."""

    def __init__(self) -> None:
        self._tasks: list[TrackedTask] = []
        self._counter: int = 0
        self.on_status_change: Callable[[str, str], None] | None = None

    @staticmethod
    def _sanitize_subject(subject: str) -> str:
        """Strip ANSI sequences en non-printable characters uit subject."""
        cleaned = _ANSI_RE.sub("", subject)
        cleaned = _NON_PRINTABLE_RE.sub("", cleaned)
        return cleaned.strip()[:_MAX_SUBJECT_LENGTH]

    def create(self, subject: str) -> TrackedTask:
        """Maak een nieuwe taak aan. Geeft de aangemaakte taak terug."""
        if len(self._tasks) >= _MAX_TASKS:
            logger.warning("TaskTracker limiet bereikt ({}), taak geweigerd", _MAX_TASKS)
            raise ValueError(f"Maximaal {_MAX_TASKS} taken toegestaan.")

        subject = self._sanitize_subject(subject)
        if not subject:
            raise ValueError("Subject mag niet leeg zijn.")

        self._counter += 1
        task = TrackedTask(id=f"task-{self._counter}", subject=subject)
        self._tasks.append(task)
        logger.debug("TaskTracker: aangemaakt {} -- {}", task.id, subject)
        return task

    def update_status(self, task_id: str, status: TaskStatus) -> TrackedTask | None:
        """Wijzig de status van een taak. Geeft None als de taak niet bestaat."""
        task_id = task_id.strip()
        for task in self._tasks:
            if task.id == task_id:
                task.status = status
                logger.debug("TaskTracker: {} -> {}", task_id, status.value)
                if self.on_status_change:
                    self.on_status_change(task.subject, status.value)
                return task
        logger.warning("TaskTracker: taak '{}' niet gevonden", task_id)
        return None

    def reset(self) -> None:
        """Wis alle taken en reset de counter."""
        self._tasks.clear()
        self._counter = 0

    @property
    def tasks(self) -> list[TrackedTask]:
        return list(self._tasks)

    def get_display_lines(self) -> list[str]:
        """Geef ANSI-geformateerde regels terug voor weergave in de terminal.

        Sortering: in_progress eerst, dan pending, dan completed.
        Max _MAX_DISPLAY items zichtbaar, daarna "+N pending".
        """
        if not self._tasks:
            return []

        # Sorteer: in_progress > pending > completed
        order = {TaskStatus.IN_PROGRESS: 0, TaskStatus.PENDING: 1, TaskStatus.COMPLETED: 2}
        sorted_tasks = sorted(self._tasks, key=lambda t: order[t.status])

        visible = sorted_tasks[:_MAX_DISPLAY]
        remaining = len(sorted_tasks) - _MAX_DISPLAY

        lines: list[str] = []
        total = len(visible) + (1 if remaining > 0 else 0)

        for i, task in enumerate(visible):
            is_last = (i == total - 1)
            connector = "\u2514" if is_last else "\u251c"  # └ or ├
            formatted = self._format_task(task)
            lines.append(f"  {connector} {formatted}")

        if remaining > 0:
            pending_count = sum(1 for t in sorted_tasks[_MAX_DISPLAY:] if t.status == TaskStatus.PENDING)
            completed_count = remaining - pending_count
            parts = []
            if pending_count > 0:
                parts.append(f"{pending_count} pending")
            if completed_count > 0:
                parts.append(f"{completed_count} completed")
            suffix = ", ".join(parts)
            lines.append(f"  \u2514 \033[2m... +{remaining} ({suffix})\033[0m")

        return lines

    @staticmethod
    def _format_task(task: TrackedTask) -> str:
        """Formatteer een taak met ANSI codes."""
        if task.status == TaskStatus.COMPLETED:
            # Groen + doorgestreept
            return f"\033[32m\u2713 \033[9m{task.subject}\033[0m"
        elif task.status == TaskStatus.IN_PROGRESS:
            # Geel + bold
            return f"\033[1;33m\u25a0 {task.subject}\033[0m"
        else:
            # Dim
            return f"\033[2m\u25a1 {task.subject}\033[0m"
