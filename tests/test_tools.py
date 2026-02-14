"""Tests voor tools (filesystem, shell, registry)."""

from pathlib import Path

from cortexbot.tools.filesystem import ListDir, ReadFile, WriteFile
from cortexbot.tools.registry import ToolRegistry
from cortexbot.tools.shell import ShellExec


async def test_read_file(workspace: Path):
    (workspace / "test.txt").write_text("inhoud van test")
    tool = ReadFile(workspace)
    result = await tool.execute(path=str(workspace / "test.txt"))
    assert result == "inhoud van test"


async def test_read_file_outside_workspace(workspace: Path):
    tool = ReadFile(workspace)
    result = await tool.execute(path="/etc/passwd")
    assert "buiten de workspace" in result


async def test_write_file(workspace: Path):
    tool = WriteFile(workspace)
    path = str(workspace / "output.txt")
    result = await tool.execute(path=path, content="geschreven")
    assert "geschreven" in result.lower() or "Bestand" in result
    assert (workspace / "output.txt").read_text() == "geschreven"


async def test_list_dir(workspace: Path):
    (workspace / "a.txt").write_text("a")
    (workspace / "b.txt").write_text("b")
    (workspace / "subdir").mkdir()

    tool = ListDir(workspace)
    result = await tool.execute(path=str(workspace))
    assert "a.txt" in result
    assert "b.txt" in result
    assert "subdir" in result


async def test_shell_exec_allowed(workspace: Path):
    tool = ShellExec(workspace, timeout=5)
    result = await tool.execute(command="echo hello")
    assert "hello" in result
    assert "Exit code: 0" in result


async def test_shell_exec_blocked(workspace: Path):
    tool = ShellExec(workspace, timeout=5)
    result = await tool.execute(command="dangerous_cmd test")
    assert "whitelist" in result.lower() or "niet op de whitelist" in result.lower()


async def test_tool_schema():
    tool = ReadFile(Path("."))
    schema = tool.to_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "read_file"
    assert "parameters" in schema["function"]


async def test_registry():
    registry = ToolRegistry()
    tool = ReadFile(Path("."))
    registry.register(tool)

    assert "read_file" in registry
    assert registry.get("read_file") is tool
    assert len(registry) == 1
    assert len(registry.get_schemas()) == 1
