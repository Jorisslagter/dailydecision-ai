"""Tests voor de GOG extension -- runner, tool, en extension setup."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from cortexbot.extensions.context import ExtensionContext

# Voeg extension dir toe aan sys.path zodat we dezelfde module objecten
# gebruiken als de extension code (die bare `import runner` doet).
_ext_dir = str(Path(__file__).resolve().parent.parent / "data" / "extensions" / "gog_oauth")
if _ext_dir not in sys.path:
    sys.path.insert(0, _ext_dir)

import runner as gog_runner
import tools as gog_tools


# --- Runner tests ---


class TestGogRunner:
    def setup_method(self):
        """Reset runner state voor elke test."""
        gog_runner._gog_path = None

    def test_run_without_gog_path_returns_error(self):
        result = gog_runner.run(["gmail", "list"])
        assert result.returncode == 1
        assert "niet geconfigureerd" in result.stderr

    def test_run_builds_correct_command(self):
        gog_runner._gog_path = "/usr/bin/gog"
        with patch("runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="ok", stderr=""
            )
            gog_runner.run(["gmail", "list", "--limit", "5"])
            args = mock_run.call_args
            assert args[0][0] == ["/usr/bin/gog", "gmail", "list", "--limit", "5"]

    def test_run_filters_environment(self):
        gog_runner._gog_path = "/usr/bin/gog"
        with patch("runner.subprocess.run") as mock_run, \
             patch.dict("os.environ", {"PATH": "/usr/bin", "SECRET_KEY": "leak"}, clear=True):
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="", stderr=""
            )
            gog_runner.run(["gmail", "list"])
            env = mock_run.call_args[1]["env"]
            assert "PATH" in env
            assert "SECRET_KEY" not in env

    def test_run_timeout_handling(self):
        gog_runner._gog_path = "/usr/bin/gog"
        with patch("runner.subprocess.run", side_effect=subprocess.TimeoutExpired("gog", 5)):
            result = gog_runner.run(["gmail", "list"], timeout=5)
            assert result.returncode == 124
            assert "timeout" in result.stderr

    def test_run_file_not_found(self):
        gog_runner._gog_path = "/nonexistent/gog"
        with patch("runner.subprocess.run", side_effect=FileNotFoundError):
            result = gog_runner.run(["gmail", "list"])
            assert result.returncode == 127
            assert "niet gevonden" in result.stderr

    def test_run_parses_json_when_flag_present(self):
        gog_runner._gog_path = "/usr/bin/gog"
        json_output = '{"messages": [{"id": 1}]}'
        with patch("runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout=json_output, stderr=""
            )
            result = gog_runner.run(["gmail", "list", "--json"])
            assert result.json_data == {"messages": [{"id": 1}]}

    def test_run_no_json_parsing_without_flag(self):
        gog_runner._gog_path = "/usr/bin/gog"
        with patch("runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout='{"data": true}', stderr=""
            )
            result = gog_runner.run(["gmail", "list"])
            assert result.json_data is None

    def test_run_invalid_json_doesnt_crash(self):
        gog_runner._gog_path = "/usr/bin/gog"
        with patch("runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="not json {", stderr=""
            )
            result = gog_runner.run(["gmail", "list", "--json"])
            assert result.json_data is None
            assert result.stdout == "not json {"


# --- Tool tests ---


class TestGogExec:
    def setup_method(self):
        """Configureer state alsof setup() is gedraaid."""
        gog_runner._gog_path = "/usr/bin/gog"
        gog_runner._allowed_services = {
            "gmail", "cal", "drive", "contacts", "tasks",
            "sheets", "docs", "slides", "people",
        }
        self.tool = gog_tools.GogExec()

    def teardown_method(self):
        gog_runner._gog_path = None
        gog_runner._allowed_services = set()

    @pytest.mark.asyncio
    async def test_execute_requires_service(self):
        result = await self.tool.execute(command="list")
        assert "verplicht" in result

    @pytest.mark.asyncio
    async def test_execute_rejects_unknown_service(self):
        result = await self.tool.execute(service="youtube", command="list")
        assert "niet toegestaan" in result
        assert "youtube" in result

    @pytest.mark.asyncio
    async def test_execute_validates_known_service(self):
        with patch.object(gog_runner, "run") as mock_run:
            mock_run.return_value = gog_runner.GogResult(
                stdout="inbox items", stderr="", returncode=0
            )
            result = await self.tool.execute(service="gmail", command="list", json_output=False)
            assert "inbox items" in result

    @pytest.mark.asyncio
    async def test_execute_adds_json_flag(self):
        with patch.object(gog_runner, "run") as mock_run:
            mock_run.return_value = gog_runner.GogResult(
                stdout="", stderr="", returncode=0, json_data={"messages": []}
            )
            await self.tool.execute(service="gmail", command="list")
            args_call = mock_run.call_args[0][0]
            assert "--json" in args_call

    @pytest.mark.asyncio
    async def test_execute_blocks_dangerous_flags(self):
        """Verifieert dat gevaarlijke flags geblokkeerd worden."""
        result = await self.tool.execute(service="gmail", command="list --force")
        assert "niet toegestaan" in result
        assert "--force" in result

    @pytest.mark.asyncio
    async def test_execute_builds_args_without_separator(self):
        """Verifieert dat args direct achter service komen (geen -- separator)."""
        with patch.object(gog_runner, "run") as mock_run:
            mock_run.return_value = gog_runner.GogResult(
                stdout="", stderr="", returncode=0, json_data={}
            )
            await self.tool.execute(service="gmail", command="labels list")
            args_call = mock_run.call_args[0][0]
            assert args_call == ["gmail", "labels", "list", "--json"]

    @pytest.mark.asyncio
    async def test_execute_auth_error_detected(self):
        """Verifieert dat verlopen OAuth tokens herkend worden."""
        with patch.object(gog_runner, "run") as mock_run:
            mock_run.return_value = gog_runner.GogResult(
                stdout='oauth2: "invalid_grant" "Token has been expired or revoked."',
                stderr="",
                returncode=1,
            )
            result = await self.tool.execute(service="gmail", command="labels list")
            assert "verlopen" in result
            assert "gog auth add" in result

    @pytest.mark.asyncio
    async def test_execute_auth_error_includes_account(self):
        """Verifieert dat account hint meekomt bij auth error."""
        with patch.object(gog_runner, "run") as mock_run:
            mock_run.return_value = gog_runner.GogResult(
                stdout="token expired",
                stderr="",
                returncode=1,
            )
            result = await self.tool.execute(
                service="gmail", command="labels list --account user@test.nl"
            )
            assert "user@test.nl" in result

    @pytest.mark.asyncio
    async def test_execute_error_output(self):
        with patch.object(gog_runner, "run") as mock_run:
            mock_run.return_value = gog_runner.GogResult(
                stdout="", stderr="auth required", returncode=1
            )
            result = await self.tool.execute(service="gmail", command="list")
            assert "Error" in result
            assert "auth required" in result

    @pytest.mark.asyncio
    async def test_execute_not_initialized(self):
        gog_runner._gog_path = None
        result = await self.tool.execute(service="gmail", command="list")
        assert "niet geinitialiseerd" in result

    @pytest.mark.asyncio
    async def test_execute_invalid_command_syntax(self):
        result = await self.tool.execute(service="gmail", command="list 'unclosed")
        assert "Error" in result
        assert "syntax" in result

    @pytest.mark.asyncio
    async def test_execute_empty_output(self):
        with patch.object(gog_runner, "run") as mock_run:
            mock_run.return_value = gog_runner.GogResult(
                stdout="", stderr="", returncode=0
            )
            result = await self.tool.execute(service="gmail", command="list", json_output=False)
            assert result == "(geen output)"

    def test_parameters_schema_has_required_fields(self):
        schema = self.tool.parameters_schema()
        assert "service" in schema["properties"]
        assert "command" in schema["properties"]
        assert "json_output" in schema["properties"]
        assert schema["required"] == ["service", "command"]


# --- Extension setup tests ---


class TestGOGExtension:
    def teardown_method(self):
        gog_runner._gog_path = None
        gog_runner._allowed_services = set()

    @pytest.mark.asyncio
    async def test_setup_fails_without_gog(self):
        from data.extensions.gog_oauth import GOGExtension
        ctx = ExtensionContext(extension_id="gog_oauth", config={})
        ext = GOGExtension(ctx)
        with patch("shutil.which", return_value=None):
            with pytest.raises(RuntimeError, match="gog CLI niet gevonden"):
                await ext.setup()

    @pytest.mark.asyncio
    async def test_setup_succeeds_with_gog(self):
        from data.extensions.gog_oauth import GOGExtension
        ctx = ExtensionContext(
            extension_id="gog_oauth",
            config={"services": ["gmail", "cal", "drive"]},
        )
        ext = GOGExtension(ctx)
        with patch("shutil.which", return_value="/opt/homebrew/bin/gog"), \
             patch.object(GOGExtension, "_check_accounts", return_value=[{"email": "test@test.nl"}]):
            await ext.setup()
        assert gog_runner._gog_path == "/opt/homebrew/bin/gog"
        assert gog_runner._allowed_services == {"gmail", "cal", "drive"}

    @pytest.mark.asyncio
    async def test_setup_uses_config_binary_path(self):
        from data.extensions.gog_oauth import GOGExtension
        ctx = ExtensionContext(
            extension_id="gog_oauth",
            config={"gog_binary": "/custom/path/gog", "services": ["gmail"]},
        )
        ext = GOGExtension(ctx)
        with patch.object(GOGExtension, "_check_accounts", return_value=[]):
            await ext.setup()
        assert gog_runner._gog_path == "/custom/path/gog"

    @pytest.mark.asyncio
    async def test_setup_warns_no_accounts(self):
        """Setup slaagt maar logt een warning als er geen accounts zijn."""
        from data.extensions.gog_oauth import GOGExtension
        ctx = ExtensionContext(
            extension_id="gog_oauth",
            config={"services": ["gmail"]},
        )
        ext = GOGExtension(ctx)
        with patch("shutil.which", return_value="/usr/bin/gog"), \
             patch.object(GOGExtension, "_check_accounts", return_value=[]):
            # Moet niet falen, alleen waarschuwen
            await ext.setup()
        assert gog_runner._gog_path == "/usr/bin/gog"

    @pytest.mark.asyncio
    async def test_teardown_clears_state(self):
        from data.extensions.gog_oauth import GOGExtension
        ctx = ExtensionContext(
            extension_id="gog_oauth",
            config={"services": ["gmail"]},
        )
        ext = GOGExtension(ctx)
        with patch("shutil.which", return_value="/usr/bin/gog"), \
             patch.object(GOGExtension, "_check_accounts", return_value=None):
            await ext.setup()
        await ext.teardown()
        assert gog_runner._gog_path is None
        assert gog_runner._allowed_services == set()

    def test_check_accounts_parses_json(self):
        from data.extensions.gog_oauth import GOGExtension
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0,
                stdout='{"accounts": [{"email": "a@b.nl"}]}',
                stderr="",
            )
            result = GOGExtension._check_accounts("/usr/bin/gog")
            assert len(result) == 1
            assert result[0]["email"] == "a@b.nl"

    def test_check_accounts_returns_none_on_error(self):
        from data.extensions.gog_oauth import GOGExtension
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr="error"
            )
            assert GOGExtension._check_accounts("/usr/bin/gog") is None
