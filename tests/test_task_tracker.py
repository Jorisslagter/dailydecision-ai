"""Tests voor brain/task_tracker.py en tools/tasks.py."""

import pytest

from cortexbot.brain.task_tracker import TaskStatus, TaskTracker
from cortexbot.tools.tasks import ManageTasks


# --- TaskTracker unit tests ---


def test_create_task():
    """ID toekenning en initiële status PENDING."""
    tracker = TaskTracker()
    task = tracker.create("Fix bug in auth module")
    assert task.id == "task-1"
    assert task.subject == "Fix bug in auth module"
    assert task.status == TaskStatus.PENDING

    task2 = tracker.create("Add unit tests")
    assert task2.id == "task-2"


def test_update_status():
    """Status wijziging werkt, None bij onbekend ID."""
    tracker = TaskTracker()
    task = tracker.create("Some task")

    updated = tracker.update_status(task.id, TaskStatus.IN_PROGRESS)
    assert updated is not None
    assert updated.status == TaskStatus.IN_PROGRESS

    updated2 = tracker.update_status(task.id, TaskStatus.COMPLETED)
    assert updated2 is not None
    assert updated2.status == TaskStatus.COMPLETED

    assert tracker.update_status("nonexistent", TaskStatus.PENDING) is None


def test_reset():
    """Wist alles en reset ID counter."""
    tracker = TaskTracker()
    tracker.create("Task 1")
    tracker.create("Task 2")
    assert len(tracker.tasks) == 2

    tracker.reset()
    assert len(tracker.tasks) == 0

    # Counter is gereset
    task = tracker.create("Task 3")
    assert task.id == "task-1"


def test_display_lines_sorting():
    """IN_PROGRESS bovenaan, overflow met +N pending."""
    tracker = TaskTracker()
    t1 = tracker.create("Task A")
    t2 = tracker.create("Task B")
    t3 = tracker.create("Task C")

    tracker.update_status(t2.id, TaskStatus.IN_PROGRESS)
    tracker.update_status(t1.id, TaskStatus.COMPLETED)

    lines = tracker.get_display_lines()
    assert len(lines) == 3

    # Eerste regel moet IN_PROGRESS zijn (Task B)
    assert "Task B" in lines[0]
    # Bevat het IN_PROGRESS symbool
    assert "\u25a0" in lines[0]  # ■


def test_display_lines_overflow():
    """Bij meer dan MAX_DISPLAY taken, toon overflow indicator."""
    tracker = TaskTracker()
    for i in range(8):
        tracker.create(f"Task {i + 1}")

    lines = tracker.get_display_lines()
    # 5 zichtbaar + 1 overflow regel
    assert len(lines) == 6
    assert "+3" in lines[-1]


def test_display_lines_empty():
    """Geen taken geeft lege lijst."""
    tracker = TaskTracker()
    assert tracker.get_display_lines() == []


def test_display_lines_ansi():
    """Correcte ANSI codes per status."""
    tracker = TaskTracker()
    t1 = tracker.create("Completed task")
    t2 = tracker.create("Active task")
    t3 = tracker.create("Pending task")

    tracker.update_status(t1.id, TaskStatus.COMPLETED)
    tracker.update_status(t2.id, TaskStatus.IN_PROGRESS)

    lines = tracker.get_display_lines()

    # IN_PROGRESS eerst (geel bold)
    assert "\033[1;33m" in lines[0]
    # PENDING (dim)
    assert "\033[2m" in lines[1]
    # COMPLETED (groen + doorgestreept)
    assert "\033[32m" in lines[2]
    assert "\033[9m" in lines[2]


def test_sanitize_subject_strips_ansi():
    """ANSI escape sequences worden gestript uit subject."""
    tracker = TaskTracker()
    task = tracker.create("\033[31mRed text\033[0m and normal")
    assert "\033[" not in task.subject
    assert "Red text and normal" in task.subject


def test_sanitize_subject_truncates():
    """Subject wordt afgekapt op max lengte."""
    tracker = TaskTracker()
    long_subject = "x" * 200
    task = tracker.create(long_subject)
    assert len(task.subject) == 100


def test_create_empty_subject_raises():
    """Leeg subject geeft ValueError."""
    tracker = TaskTracker()
    with pytest.raises(ValueError, match="leeg"):
        tracker.create("")

    with pytest.raises(ValueError, match="leeg"):
        tracker.create("   ")


def test_max_tasks_limit():
    """Meer dan MAX_TASKS taken geeft ValueError."""
    tracker = TaskTracker()
    for i in range(50):
        tracker.create(f"Task {i}")

    with pytest.raises(ValueError, match="50"):
        tracker.create("One too many")


# --- ManageTasks tool tests ---


async def test_manage_tasks_create():
    """create actie maakt taak aan."""
    tracker = TaskTracker()
    tool = ManageTasks(tracker)

    result = await tool.execute(action="create", subject="Build feature X")
    assert "task-1" in result
    assert "Build feature X" in result
    assert len(tracker.tasks) == 1


async def test_manage_tasks_update():
    """update actie wijzigt status."""
    tracker = TaskTracker()
    tool = ManageTasks(tracker)

    await tool.execute(action="create", subject="Task 1")
    result = await tool.execute(action="update", task_id="task-1", status="in_progress")
    assert "in_progress" in result

    assert tracker.tasks[0].status == TaskStatus.IN_PROGRESS


async def test_manage_tasks_list():
    """list actie toont taken als JSON."""
    tracker = TaskTracker()
    tool = ManageTasks(tracker)

    await tool.execute(action="create", subject="Task A")
    await tool.execute(action="create", subject="Task B")

    result = await tool.execute(action="list")
    assert "Task A" in result
    assert "Task B" in result
    assert "task-1" in result


async def test_manage_tasks_invalid_action():
    """Ongeldige actie geeft foutmelding."""
    tracker = TaskTracker()
    tool = ManageTasks(tracker)

    result = await tool.execute(action="delete")
    assert "Ongeldige actie" in result


async def test_manage_tasks_invalid_status():
    """Ongeldige status geeft foutmelding."""
    tracker = TaskTracker()
    tool = ManageTasks(tracker)

    await tool.execute(action="create", subject="Task 1")
    result = await tool.execute(action="update", task_id="task-1", status="invalid")
    assert "Ongeldige status" in result


async def test_manage_tasks_update_nonexistent():
    """Update van niet-bestaande taak geeft foutmelding."""
    tracker = TaskTracker()
    tool = ManageTasks(tracker)

    result = await tool.execute(action="update", task_id="task-99", status="completed")
    assert "niet gevonden" in result


async def test_manage_tasks_missing_params():
    """Ontbrekende parameters geven foutmelding."""
    tracker = TaskTracker()
    tool = ManageTasks(tracker)

    result = await tool.execute(action="create")
    assert "vereist" in result

    result = await tool.execute(action="update")
    assert "vereist" in result

    result = await tool.execute(action="update", task_id="task-1")
    assert "vereist" in result
