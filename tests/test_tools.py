"""Tests voor tools (filesystem, shell, registry)."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

from cortexbot.models.types import PermissionLevel
from cortexbot.security.sandbox import DockerSandbox, SandboxResult
from cortexbot.tools.filesystem import ListDir, ReadFile, WriteFile, _extract_code_from_json
from cortexbot.tools.registry import ToolRegistry
from cortexbot.tools.server import RestartServer
from cortexbot.tools.shell import ShellExec


async def test_read_file(workspace: Path):
    (workspace / "test.txt").write_text("inhoud van test")
    tool = ReadFile(workspace)
    result = await tool.execute(path=str(workspace / "test.txt"))
    assert "[bestand: 1 regels totaal]" in result
    assert "inhoud van test" in result


async def test_read_file_relative(workspace: Path):
    (workspace / "test.txt").write_text("relatief pad")
    tool = ReadFile(workspace)
    result = await tool.execute(path="test.txt")
    assert "[bestand: 1 regels totaal]" in result
    assert "relatief pad" in result


async def test_read_file_outside_workspace(workspace: Path):
    tool = ReadFile(workspace)
    result = await tool.execute(path="/etc/passwd")
    assert "buiten de workspace" in result


async def test_read_file_env_protected(workspace: Path):
    (workspace / ".env").write_text("SECRET=x")
    tool = ReadFile(workspace, protected_patterns=[".env"])
    result = await tool.execute(path=str(workspace / ".env"))
    assert "beschermd" in result.lower()


async def test_write_file(workspace: Path):
    tool = WriteFile(workspace)
    path = str(workspace / "output.txt")
    result = await tool.execute(path=path, content="geschreven")
    assert "Bestand" in result
    assert (workspace / "output.txt").read_text() == "geschreven"


async def test_write_file_protected(workspace: Path):
    tool = WriteFile(workspace, protected_patterns=[".env", "data/cortexbot.db"])
    result = await tool.execute(path=".env", content="HACK=true")
    assert "beschermd" in result.lower()


async def test_write_file_source_code(workspace: Path):
    """Agent moet zijn eigen broncode KUNNEN schrijven."""
    tool = WriteFile(workspace, protected_patterns=[".env"])
    (workspace / "src").mkdir(exist_ok=True)
    result = await tool.execute(path="src/test.py", content="print('improved')")
    assert "Bestand geschreven" in result


async def test_list_dir(workspace: Path):
    (workspace / "a.txt").write_text("a")
    (workspace / "b.txt").write_text("b")
    (workspace / "subdir").mkdir()

    tool = ListDir(workspace)
    result = await tool.execute(path=str(workspace))
    assert "a.txt" in result
    assert "b.txt" in result
    assert "subdir" in result


async def test_shell_exec_via_sandbox(workspace: Path):
    """Test shell met een gemockte DockerSandbox."""
    sandbox = MagicMock(spec=DockerSandbox)
    sandbox.execute.return_value = SandboxResult("hello world\n", "", 0)
    sandbox.timeout = 30

    tool = ShellExec(sandbox)
    result = await tool.execute(command="echo hello world")
    assert "hello world" in result
    assert "Exit code: 0" in result
    sandbox.execute.assert_called_once_with("echo hello world")


async def test_shell_exec_error(workspace: Path):
    sandbox = MagicMock(spec=DockerSandbox)
    sandbox.execute.return_value = SandboxResult("", "command not found", 127)
    sandbox.timeout = 30

    tool = ShellExec(sandbox)
    result = await tool.execute(command="nonexistent")
    assert "127" in result
    assert "command not found" in result


async def test_shell_exec_timeout(workspace: Path):
    sandbox = MagicMock(spec=DockerSandbox)
    sandbox.execute.return_value = SandboxResult("", "Timeout na 30 seconden", 1, timed_out=True)
    sandbox.timeout = 30

    tool = ShellExec(sandbox)
    result = await tool.execute(command="sleep 999")
    assert "timeout" in result.lower()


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


# --- RestartServer tool ---


# --- _extract_code_from_json tests ---


def test_extract_json_list_of_strings():
    """List of strings wordt geconverteerd naar platte tekst."""
    content = '["import os", "import sys", "", "def main():", "    pass"]'
    result = _extract_code_from_json(content)
    assert result == "import os\nimport sys\n\ndef main():\n    pass"


def test_extract_json_dict_with_code_key():
    """Dict met 'code' key wordt geconverteerd."""
    content = '{"code": "import os\\ndef foo():\\n    return 42"}'
    result = _extract_code_from_json(content)
    assert result == "import os\ndef foo():\n    return 42"


def test_extract_json_dict_with_content_key():
    """Dict met 'content' key wordt geconverteerd."""
    content = '{"file": "main.py", "content": "print(1)"}'
    result = _extract_code_from_json(content)
    assert result == "print(1)"


def test_extract_json_list_of_dicts_with_content():
    """List of dicts met content veld wordt geconverteerd."""
    content = '[{"line": 1, "content": "import os"}, {"line": 2, "content": "print(1)"}]'
    result = _extract_code_from_json(content)
    assert result == "import os\nprint(1)"


def test_extract_plain_code_passthrough():
    """Gewone code (geen JSON) komt ongewijzigd door."""
    code = "import os\n\ndef main():\n    items = [1, 2, 3]\n    return items"
    result = _extract_code_from_json(code)
    assert result == code


def test_extract_json_list_of_dicts_keyvalue_fallback():
    """List of dicts met code als key-value pairs wordt geconverteerd (fallback)."""
    content = '[{"result.strip()": "return True"}, {"print(x)": "pass"}]'
    result = _extract_code_from_json(content)
    assert result is not None
    assert "return True" in result
    assert "pass" in result


def test_extract_json_single_value_dict_fallback():
    """Dict met enkele string-waarde wordt geconverteerd."""
    content = '{"output": "print(42)\\nprint(43)"}'
    result = _extract_code_from_json(content)
    assert result == "print(42)\nprint(43)"


def test_extract_json_nested_dicts_with_mixed_types():
    """Nested dicts met booleans en strings worden recursief geextraheerd."""
    # Patroon uit echte tool_calls.jsonl: LLM stuurt code als nested key-value structuur
    content = '[{"initialisatie": {"e}": "return False"}, {"success": true, "data": "result"}]'
    result = _extract_code_from_json(content)
    assert result is not None
    assert "return False" in result
    assert "result" in result


def test_extract_unrecognized_json_returns_none():
    """JSON zonder string-waarden geeft None terug."""
    # Geneste array van integers -- geen strings om te extraheren
    content = '[[1, 2], [3, 4]]'
    result = _extract_code_from_json(content)
    assert result is None


def test_extract_json_too_large_returns_none():
    """Content groter dan limiet wordt niet geparsed."""
    content = '["a"]' + " " * 1_100_000
    result = _extract_code_from_json(content)
    assert result is None


async def test_write_file_json_list_converted(workspace: Path):
    """write_file converteert JSON list-of-strings naar platte tekst."""
    tool = WriteFile(workspace)
    content = '["x = 1", "print(x)"]'
    result = await tool.execute(path="test.py", content=content)
    assert "Bestand geschreven" in result
    written = (workspace / "test.py").read_text()
    assert written == "x = 1\nprint(x)"


async def test_write_file_json_dict_code_converted(workspace: Path):
    """write_file converteert JSON dict met code key naar platte tekst."""
    tool = WriteFile(workspace)
    content = '{"code": "def hello():\\n    pass"}'
    result = await tool.execute(path="test.py", content=content)
    assert "Bestand geschreven" in result
    written = (workspace / "test.py").read_text()
    assert written == "def hello():\n    pass"


async def test_write_file_unrecognized_json_blocked(workspace: Path):
    """write_file blokkeert onherkenbare JSON-structuren."""
    tool = WriteFile(workspace)
    content = '{"x": [1, 2, 3]}'
    result = await tool.execute(path="test.py", content=content)
    assert "Error" in result
    assert "niet herkend" in result


async def test_write_file_real_code_with_bracket(workspace: Path):
    """Echte Python code die met [ begint mag gewoon geschreven worden."""
    tool = WriteFile(workspace)
    # Dit is een Python list comprehension, geen JSON
    content = "[x for x in range(10)]\nprint('done')"
    result = await tool.execute(path="test.py", content=content)
    assert "Bestand geschreven" in result
    written = (workspace / "test.py").read_text()
    assert written == content


# --- RestartServer tool ---


async def test_restart_server_sets_event():
    """RestartServer.execute() moet het restart event zetten."""
    event = asyncio.Event()
    tool = RestartServer(event)
    result = await tool.execute(reason="code update")
    assert event.is_set()
    assert "herstart geinitieerd" in result
    assert "code update" in result


async def test_restart_server_without_reason():
    event = asyncio.Event()
    tool = RestartServer(event)
    result = await tool.execute()
    assert event.is_set()
    assert "herstart geinitieerd" in result
    assert ": " not in result.split("geinitieerd")[1].split(".")[0] or "Ik ben zo terug" in result


async def test_restart_server_permission_level():
    event = asyncio.Event()
    tool = RestartServer(event)
    assert tool.required_permission == PermissionLevel.ADMIN


async def test_restart_server_schema():
    event = asyncio.Event()
    tool = RestartServer(event)
    schema = tool.to_schema()
    assert schema["function"]["name"] == "restart_server"
    assert "reason" in schema["function"]["parameters"]["properties"]


async def test_restart_server_sanitizes_reason():
    """Ongeldige karakters in reason worden genegeerd."""
    event = asyncio.Event()
    tool = RestartServer(event)
    result = await tool.execute(reason="test<script>alert('xss')</script>")
    assert "<script>" not in result


async def test_restart_server_truncates_long_reason():
    """Te lange redenen worden afgekapt."""
    event = asyncio.Event()
    tool = RestartServer(event)
    long_reason = "a" * 300
    result = await tool.execute(reason=long_reason)
    # De reden moet afgekapt zijn tot 200 karakters
    assert event.is_set()
    # De reden in het resultaat mag max 200 karakters zijn (afgekapt)
    assert "a" * 200 in result
    assert "a" * 300 not in result
