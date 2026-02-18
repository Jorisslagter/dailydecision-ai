"""ExecutionContext -- per-request context dat via contextvars door de pipeline stroomt."""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cortexbot.models.types import Attachment

if TYPE_CHECKING:
    from cortexbot.models.agents import AgentProfile


@dataclass
class ExecutionContext:
    """Immutable per-request context voor de hele pipeline.

    Wordt aangemaakt in handle_message() en is beschikbaar via
    de _current_context ContextVar in elke async task.
    """

    session_id: str
    source: str
    reply_to: str
    agent_profile: AgentProfile | None = None
    contact: dict[str, Any] | None = None
    unknown_user: dict[str, Any] | None = None
    attachments: list[Attachment] = field(default_factory=list)


# Module-level ContextVar -- async-safe per-task state
_current_context: contextvars.ContextVar[ExecutionContext | None] = contextvars.ContextVar(
    "exec_ctx", default=None
)


def get_current_context() -> ExecutionContext | None:
    """Haal de huidige ExecutionContext op (of None buiten een request)."""
    return _current_context.get()


def set_current_context(ctx: ExecutionContext) -> contextvars.Token[ExecutionContext | None]:
    """Zet de ExecutionContext voor de huidige async task. Retourneert een reset token."""
    return _current_context.set(ctx)
