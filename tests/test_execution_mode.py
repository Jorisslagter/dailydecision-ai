"""Tests voor ExecutionMode enum en CLI mode cycling logica."""

from __future__ import annotations

from cortexbot.models.types import ExecutionMode


class TestExecutionMode:
    """Test de ExecutionMode enum en cycling."""

    def test_default_is_auto(self) -> None:
        mode = ExecutionMode.AUTO
        assert mode.value == "auto"

    def test_cycle_auto_to_plan(self) -> None:
        assert ExecutionMode.AUTO.next() == ExecutionMode.PLAN

    def test_cycle_plan_to_chat(self) -> None:
        assert ExecutionMode.PLAN.next() == ExecutionMode.CHAT

    def test_cycle_chat_wraps_to_auto(self) -> None:
        assert ExecutionMode.CHAT.next() == ExecutionMode.AUTO

    def test_full_cycle(self) -> None:
        """Drie keer cyclen komt terug bij auto."""
        mode = ExecutionMode.AUTO
        mode = mode.next()  # plan
        mode = mode.next()  # chat
        mode = mode.next()  # auto
        assert mode == ExecutionMode.AUTO

    def test_valid_values(self) -> None:
        """Alleen auto, plan en chat zijn geldige modes."""
        assert set(m.value for m in ExecutionMode) == {"auto", "plan", "chat"}

    def test_mode_in_task_context(self) -> None:
        """Mode kan in task context gezet worden en is vergelijkbaar."""
        from cortexbot.models.types import Task

        task = Task(description="test", context={"mode": ExecutionMode.PLAN})
        assert task.context["mode"] == ExecutionMode.PLAN
        assert task.context["mode"] != ExecutionMode.AUTO
