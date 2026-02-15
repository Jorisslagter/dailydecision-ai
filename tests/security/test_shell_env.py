"""Tests voor shell .env bescherming (Fase 2.1)."""

from __future__ import annotations

import pytest

from cortexbot.tools.shell import _is_env_access


class TestEnvAccessDetection:
    """Test dat .env access patronen correct gedetecteerd worden."""

    @pytest.mark.parametrize("command", [
        "cat .env",
        "cat /workspace/.env",
        "less .env",
        "head -5 .env",
        "tail .env",
        "grep API_KEY .env",
        "sed -i 's/old/new/' .env",
        "vim .env",
        "nano .env",
        "cp .env .env.bak",
        "source .env",
        "printenv | grep KEY",
        "env | head",
        "export -p",
        "set | grep SECRET",
    ])
    def test_blocked_commands(self, command: str) -> None:
        assert _is_env_access(command), f"Zou geblokkeerd moeten zijn: {command}"

    @pytest.mark.parametrize("command", [
        "cat README.md",
        "ls -la",
        "python script.py",
        "pip install requests",
        "grep TODO src/main.py",
        "echo hello",
        "env_setup.sh",  # env als deel van een naam, niet als commando
        "cat .envrc",  # niet exact .env
        "npm run dev",
    ])
    def test_allowed_commands(self, command: str) -> None:
        assert not _is_env_access(command), f"Zou toegestaan moeten zijn: {command}"


class TestHostExecutorEnvBlock:
    """Test dat HostExecutor .env access blokkeert."""

    def test_host_executor_blocks_env(self, tmp_path: object) -> None:
        from pathlib import Path
        from cortexbot.security.sandbox import HostExecutor

        executor = HostExecutor(workspace=Path("/tmp"), timeout=5)
        result = executor.execute("cat .env")
        assert result.returncode == 1
        assert "niet toegestaan" in result.stderr
