"""FlowInstance -- runtime state per actieve CBS flow."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from cortexbot.brain.cbs.models import Flow


@dataclass
class FlowInstance:
    """Runtime state van een actieve flow-instance."""

    instance_id: str
    flow_id: str
    session_id: str
    current_step_id: str
    variables: dict[str, Any] = field(default_factory=dict)
    step_turns: int = 0
    total_turns: int = 0
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_active: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "active"  # active, completed, cancelled, expired
    step_history: list[str] = field(default_factory=list)
    fallback_counts: dict[str, int] = field(default_factory=dict)
    dry_run: bool = False

    @classmethod
    def create(cls, flow: Flow, session_id: str) -> FlowInstance:
        """Maak een nieuwe instance aan vanuit een flow-definitie."""
        first_step = flow.steps[0].id if flow.steps else ""
        variables = {
            name: var.default for name, var in flow.variables.items()
        }
        return cls(
            instance_id=str(uuid.uuid4()),
            flow_id=flow.id,
            session_id=session_id,
            current_step_id=first_step,
            variables=variables,
            step_history=[first_step] if first_step else [],
        )

    def to_db_row(self) -> dict[str, Any]:
        """Serialiseer naar database rij."""
        return {
            "instance_id": self.instance_id,
            "flow_id": self.flow_id,
            "session_id": self.session_id,
            "current_step_id": self.current_step_id,
            "variables": json.dumps(self.variables),
            "step_turns": self.step_turns,
            "total_turns": self.total_turns,
            "started_at": self.started_at.isoformat(),
            "last_active": self.last_active.isoformat(),
            "status": self.status,
            "step_history": json.dumps(self.step_history),
            "fallback_counts": json.dumps(self.fallback_counts),
        }

    @classmethod
    def from_db_row(cls, row: dict[str, Any]) -> FlowInstance:
        """Deserialiseer vanuit database rij."""
        return cls(
            instance_id=row["instance_id"],
            flow_id=row["flow_id"],
            session_id=row["session_id"],
            current_step_id=row["current_step_id"],
            variables=json.loads(row.get("variables", "{}")),
            step_turns=row.get("step_turns", 0),
            total_turns=row.get("total_turns", 0),
            started_at=datetime.fromisoformat(row["started_at"]),
            last_active=datetime.fromisoformat(row["last_active"]),
            status=row.get("status", "active"),
            step_history=json.loads(row.get("step_history", "[]")),
            fallback_counts=json.loads(row.get("fallback_counts", "{}")),
        )

    def advance_to(self, step_id: str) -> None:
        """Ga naar een nieuwe stap."""
        self.current_step_id = step_id
        self.step_turns = 0
        self.step_history.append(step_id)
        self.last_active = datetime.now(timezone.utc)

    def record_turn(self) -> None:
        """Tel een beurt bij voor de huidige stap."""
        self.step_turns += 1
        self.total_turns += 1
        self.last_active = datetime.now(timezone.utc)
