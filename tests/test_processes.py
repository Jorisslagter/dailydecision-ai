"""Tests voor ProcessRegistry en ManageProcesses tool."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cortexbot.brain.process_registry import ProcessRegistry, ProcessStatus
from cortexbot.tools.processes import ManageProcesses


@pytest.fixture
def registry() -> ProcessRegistry:
    return ProcessRegistry()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


async def test_start_and_get(registry: ProcessRegistry, workspace: Path):
    """Start een proces en haal het op."""
    proc = await registry.start("echo hello", executor_cwd=workspace)
    assert proc.id == "proc-1"
    assert proc.status == ProcessStatus.RUNNING
    assert proc.command == "echo hello"

    fetched = registry.get("proc-1")
    assert fetched is not None
    assert fetched.id == proc.id

    # Wacht tot klaar
    result = await registry.wait("proc-1", timeout=5)
    assert result is not None
    assert result.status == ProcessStatus.COMPLETED
    assert result.exit_code == 0


async def test_get_output(registry: ProcessRegistry, workspace: Path):
    """Lees output van een voltooid proces."""
    proc = await registry.start("echo hello && echo world", executor_cwd=workspace)
    await registry.wait(proc.id, timeout=5)

    output = registry.get_output(proc.id)
    assert output is not None
    assert "hello" in output
    assert "world" in output


async def test_kill_process(registry: ProcessRegistry, workspace: Path):
    """Stop een lopend proces."""
    proc = await registry.start("sleep 60", executor_cwd=workspace)

    # Even wachten zodat het proces goed gestart is
    await asyncio.sleep(0.1)

    success = await registry.kill(proc.id)
    assert success

    fetched = registry.get(proc.id)
    assert fetched is not None
    assert fetched.status == ProcessStatus.KILLED


async def test_max_processes(registry: ProcessRegistry, workspace: Path):
    """Max process limiet wordt afgedwongen."""
    # Start MAX_PROCESSES processen
    for i in range(ProcessRegistry._MAX_PROCESSES):
        await registry.start(f"sleep 60", executor_cwd=workspace)

    # Volgende start faalt
    with pytest.raises(ValueError, match="Maximum"):
        await registry.start("echo too-many", executor_cwd=workspace)

    # Cleanup
    await registry.cleanup()


async def test_drain_completed(registry: ProcessRegistry, workspace: Path):
    """drain_completed geeft voltooide processen terug."""
    proc = await registry.start("echo done", executor_cwd=workspace)
    await registry.wait(proc.id, timeout=5)

    completed = registry.drain_completed()
    assert len(completed) > 0
    assert completed[0][0] == proc.id
    assert completed[0][1] == 0  # exit code

    # Tweede keer leeg
    assert registry.drain_completed() == []


async def test_list_all(registry: ProcessRegistry, workspace: Path):
    """list_all toont alle processen."""
    await registry.start("echo a", executor_cwd=workspace)
    await registry.start("echo b", executor_cwd=workspace)

    all_procs = registry.list_all()
    assert len(all_procs) == 2

    await registry.cleanup()


async def test_get_nonexistent(registry: ProcessRegistry):
    """get op niet-bestaand ID geeft None."""
    assert registry.get("proc-999") is None
    assert registry.get_output("proc-999") is None


async def test_cleanup(registry: ProcessRegistry, workspace: Path):
    """cleanup stopt alle lopende processen."""
    await registry.start("sleep 60", executor_cwd=workspace)
    await registry.start("sleep 60", executor_cwd=workspace)

    await registry.cleanup()

    for proc in registry.list_all():
        assert proc.status != ProcessStatus.RUNNING


async def test_display_lines(registry: ProcessRegistry, workspace: Path):
    """get_display_lines toont lopende processen."""
    await registry.start("sleep 60", executor_cwd=workspace)

    lines = registry.get_display_lines()
    assert len(lines) == 1
    assert "proc-1" in lines[0]
    assert "sleep 60" in lines[0]

    await registry.cleanup()


# --- ManageProcesses tool tests ---


async def test_manage_processes_list(registry: ProcessRegistry, workspace: Path):
    """ManageProcesses list actie."""
    tool = ManageProcesses(registry)

    # Leeg
    result = await tool.execute(action="list")
    assert "Geen" in result

    # Na start
    await registry.start("echo test", executor_cwd=workspace)
    result = await tool.execute(action="list")
    assert "proc-1" in result

    await registry.cleanup()


async def test_manage_processes_output(registry: ProcessRegistry, workspace: Path):
    """ManageProcesses output actie."""
    tool = ManageProcesses(registry)

    proc = await registry.start("echo hello-from-bg", executor_cwd=workspace)
    await registry.wait(proc.id, timeout=5)

    result = await tool.execute(action="output", process_id=proc.id)
    assert "hello-from-bg" in result


async def test_manage_processes_kill(registry: ProcessRegistry, workspace: Path):
    """ManageProcesses kill actie."""
    tool = ManageProcesses(registry)

    proc = await registry.start("sleep 60", executor_cwd=workspace)
    await asyncio.sleep(0.1)

    result = await tool.execute(action="kill", process_id=proc.id)
    assert "gestopt" in result


async def test_manage_processes_wait(registry: ProcessRegistry, workspace: Path):
    """ManageProcesses wait actie."""
    tool = ManageProcesses(registry)

    proc = await registry.start("echo quick", executor_cwd=workspace)
    result = await tool.execute(action="wait", process_id=proc.id, timeout=5)
    assert "klaar" in result


async def test_manage_processes_invalid_action(registry: ProcessRegistry):
    """ManageProcesses met ongeldige actie."""
    tool = ManageProcesses(registry)
    result = await tool.execute(action="invalid")
    assert "Ongeldige actie" in result


async def test_manage_processes_missing_process_id(registry: ProcessRegistry):
    """ManageProcesses zonder process_id."""
    tool = ManageProcesses(registry)
    result = await tool.execute(action="output")
    assert "vereist" in result
