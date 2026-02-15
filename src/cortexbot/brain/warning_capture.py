"""WarningCapture -- vangt WARNING+ loguru berichten op tijdens een cycle.

Gebruikt een contextvariabele om warnings per task te isoleren,
zodat parallelle taken elkaars warnings niet vervuilen.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass

from loguru import logger

# Contextvariabele: bevat de actieve task_id (of None als er geen capture loopt)
_active_task_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_active_task_id", default=None
)


@dataclass
class WarningEvent:
    subsystem: str
    message: str
    timestamp: float
    level: str  # "WARNING" of "ERROR"


class WarningCapture:
    """Tijdelijke loguru sink die WARNING+ berichten opvangt per task.

    Gebruik als context manager rond een process_task cycle:

        capture = WarningCapture(task_id)
        capture.start()
        # ... agent loop ...
        warnings = capture.stop()
    """

    def __init__(self, task_id: str) -> None:
        self._task_id = task_id
        self._events: list[WarningEvent] = []
        self._sink_id: int | None = None
        self._token: contextvars.Token | None = None

    def _sink(self, message) -> None:
        """Loguru sink die alleen berichten voor deze task opvangt."""
        record = message.record

        # Filter op task_id: alleen berichten die bij onze task horen
        bound_task_id = record["extra"].get("task_id")
        active = _active_task_id.get()

        # Accepteer berichten die expliciet aan onze task gebonden zijn,
        # of berichten zonder task_id binding als wij de actieve task zijn
        if bound_task_id is not None and bound_task_id != self._task_id:
            return
        if bound_task_id is None and active != self._task_id:
            return

        self._events.append(WarningEvent(
            subsystem=record["name"],
            message=str(record["message"]),
            timestamp=record["time"].timestamp(),
            level=record["level"].name,
        ))

    def start(self) -> None:
        """Voeg sink toe aan loguru en zet contextvariabele."""
        self._token = _active_task_id.set(self._task_id)
        self._sink_id = logger.add(
            self._sink,
            level="WARNING",
            filter=lambda record: record["level"].no >= 30,  # WARNING+
        )

    def stop(self) -> list[WarningEvent]:
        """Verwijder sink en reset context. Retourneert gevangen warnings."""
        if self._sink_id is not None:
            logger.remove(self._sink_id)
            self._sink_id = None
        if self._token is not None:
            _active_task_id.reset(self._token)
            self._token = None
        events = self._events.copy()
        self._events.clear()
        return events
