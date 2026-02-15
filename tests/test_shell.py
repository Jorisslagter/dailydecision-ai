"""Tests voor shell executor selectie (host vs Docker sandbox)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from cortexbot.models.agents import AgentProfile, TrustLevel
from cortexbot.models.types import PermissionLevel
from cortexbot.security.sandbox import (
    HostExecutor,
    SandboxResult,
    _HOST_ENV_WHITELIST,
    _truncate_output,
)
from cortexbot.tools.shell import ShellExec


def _make_profile(trust: TrustLevel = TrustLevel.OWNER) -> AgentProfile:
    return AgentProfile(
        name="test",
        trust_level=trust,
        permission_level=PermissionLevel.EXECUTE,
    )


def _mock_sandbox() -> MagicMock:
    sandbox = MagicMock()
    sandbox.execute.return_value = SandboxResult("sandbox-out", "", 0)
    sandbox.timeout = 30
    return sandbox


def _mock_host_executor() -> MagicMock:
    host = MagicMock(spec=HostExecutor)
    host.execute.return_value = SandboxResult("host-out", "", 0)
    host.timeout = 60
    return host


# --- Executor selectie ---


async def test_owner_uses_host_executor():
    """OWNER met host_executor beschikbaar -> host executor."""
    sandbox = _mock_sandbox()
    host = _mock_host_executor()
    tool = ShellExec(sandbox, host_executor=host)
    tool.active_agent_profile = _make_profile(TrustLevel.OWNER)

    result = await tool.execute(command="echo hi")

    host.execute.assert_called_once_with("echo hi")
    sandbox.execute.assert_not_called()
    assert "host-out" in result


async def test_trusted_uses_sandbox():
    """TRUSTED -> altijd sandbox, ook als host_executor beschikbaar is."""
    sandbox = _mock_sandbox()
    host = _mock_host_executor()
    tool = ShellExec(sandbox, host_executor=host)
    tool.active_agent_profile = _make_profile(TrustLevel.TRUSTED)

    result = await tool.execute(command="echo hi")

    sandbox.execute.assert_called_once_with("echo hi")
    host.execute.assert_not_called()
    assert "sandbox-out" in result


async def test_external_uses_sandbox():
    """EXTERNAL -> altijd sandbox."""
    sandbox = _mock_sandbox()
    host = _mock_host_executor()
    tool = ShellExec(sandbox, host_executor=host)
    tool.active_agent_profile = _make_profile(TrustLevel.EXTERNAL)

    result = await tool.execute(command="echo hi")

    sandbox.execute.assert_called_once()
    host.execute.assert_not_called()


async def test_no_host_executor_always_sandbox():
    """Geen host_executor -> sandbox, ongeacht trust level."""
    sandbox = _mock_sandbox()
    tool = ShellExec(sandbox, host_executor=None)
    tool.active_agent_profile = _make_profile(TrustLevel.OWNER)

    result = await tool.execute(command="echo hi")

    sandbox.execute.assert_called_once()
    assert "sandbox-out" in result


async def test_no_agent_profile_with_host_uses_host():
    """Geen agent_profile (CLI modus) + host_executor beschikbaar -> host (OWNER by default)."""
    sandbox = _mock_sandbox()
    host = _mock_host_executor()
    tool = ShellExec(sandbox, host_executor=host)
    # active_agent_profile is None (default) = CLI modus = OWNER

    result = await tool.execute(command="echo hi")

    host.execute.assert_called_once()
    sandbox.execute.assert_not_called()
    assert "host-out" in result


async def test_no_agent_profile_no_host_uses_sandbox():
    """Geen agent_profile + geen host_executor -> sandbox (fallback)."""
    sandbox = _mock_sandbox()
    tool = ShellExec(sandbox, host_executor=None)

    await tool.execute(command="echo hi")
    sandbox.execute.assert_called_once()


async def test_owner_host_disabled_uses_sandbox():
    """OWNER maar host_executor is None (host_execution_enabled=false) -> sandbox."""
    sandbox = _mock_sandbox()
    tool = ShellExec(sandbox, host_executor=None)
    tool.active_agent_profile = _make_profile(TrustLevel.OWNER)

    await tool.execute(command="ls")
    sandbox.execute.assert_called_once()


async def test_empty_command_returns_error():
    sandbox = _mock_sandbox()
    tool = ShellExec(sandbox)
    result = await tool.execute(command="")
    assert "Error" in result
    sandbox.execute.assert_not_called()


# --- HostExecutor ---


def test_host_executor_env_whitelist(tmp_path: Path):
    """HostExecutor filtert environment op whitelist."""
    with patch.dict("os.environ", {"PATH": "/usr/bin", "SECRET_KEY": "leaked"}, clear=True):
        executor = HostExecutor(tmp_path)
        assert "PATH" in executor._env
        assert "SECRET_KEY" not in executor._env


def test_host_executor_extra_env(tmp_path: Path):
    """Extra env vars worden toegevoegd bovenop whitelist."""
    with patch.dict("os.environ", {"PATH": "/usr/bin"}, clear=True):
        executor = HostExecutor(tmp_path, extra_env={"CUSTOM": "value"})
        assert executor._env["CUSTOM"] == "value"
        assert "PATH" in executor._env


def test_host_executor_timeout(tmp_path: Path):
    """HostExecutor timeout werkt correct."""
    executor = HostExecutor(tmp_path, timeout=1)
    result = executor.execute("sleep 10", timeout=1)
    assert result.timed_out
    assert result.returncode == 1


def test_host_executor_basic_command(tmp_path: Path):
    """HostExecutor kan een simpel commando uitvoeren."""
    executor = HostExecutor(tmp_path)
    result = executor.execute("echo hello")
    assert result.returncode == 0
    assert "hello" in result.stdout


def test_host_executor_cwd(tmp_path: Path):
    """HostExecutor draait in de juiste werkdirectory."""
    executor = HostExecutor(tmp_path)
    result = executor.execute("pwd")
    assert result.returncode == 0
    assert str(tmp_path) in result.stdout


# --- Truncatie helper ---


def test_truncate_short_output():
    assert _truncate_output("kort") == "kort"


def test_truncate_long_output():
    long_text = "x" * 60_000
    result = _truncate_output(long_text)
    assert len(result) < 60_000
    assert "afgekapt" in result


def test_truncate_exact_boundary():
    text = "x" * 50_000
    assert _truncate_output(text) == text  # Precies op de grens, geen truncatie
