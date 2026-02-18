"""Tests voor de GOG extension -- runner, tool, en extension setup."""

from __future__ import annotations

import io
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
        assert "redirect_url" in schema["properties"]
        assert schema["required"] == ["service", "command"]


# --- Auth add twee-fase tests ---


class TestGogAuthFlow:
    """Tests voor de twee-fase auth add flow."""

    def setup_method(self):
        gog_runner._gog_path = "/usr/bin/gog"
        gog_runner._allowed_services = {"auth", "gmail"}
        gog_tools._auth_processes.clear()
        self.tool = gog_tools.GogExec()

    def teardown_method(self):
        # Ruim eventuele processen op
        for proc in gog_tools._auth_processes.values():
            try:
                proc.kill()
            except (ProcessLookupError, OSError):
                pass
        gog_tools._auth_processes.clear()
        gog_runner._gog_path = None
        gog_runner._allowed_services = set()

    @pytest.mark.asyncio
    async def test_auth_add_fase1_returns_url(self):
        """Fase 1: start auth, retourneer OAuth URL."""
        auth_output = (
            "Visit this URL to authorize:\n"
            "https://accounts.google.com/o/oauth2/auth?client_id=123&state=abc\n\n"
            "Paste redirect URL (Enter or Ctrl-D): "
        )
        mock_proc = MagicMock()
        mock_proc.stdout = io.StringIO(auth_output)
        mock_proc.stderr = MagicMock()
        mock_proc.poll.return_value = None  # Proces leeft

        with patch("tools.subprocess.Popen", return_value=mock_proc):
            result = await self.tool.execute(
                service="auth", command="add user@test.nl"
            )

        assert "https://accounts.google.com/o/oauth2/auth" in result
        assert "user@test.nl" in result
        assert "user@test.nl" in gog_tools._auth_processes

    @pytest.mark.asyncio
    async def test_auth_add_fase2_completes(self):
        """Fase 2: voltooi auth met redirect URL."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # Proces leeft
        mock_proc.stdin = MagicMock()
        mock_proc.communicate.return_value = ("Token stored for user@test.nl", "")
        mock_proc.returncode = 0

        gog_tools._auth_processes["user@test.nl"] = mock_proc

        result = await self.tool.execute(
            service="auth",
            command="add user@test.nl",
            redirect_url="http://localhost:1/?code=4/0Abc&state=xyz",
        )

        assert "voltooid" in result
        assert "user@test.nl" in result
        mock_proc.stdin.write.assert_called_once()
        assert "user@test.nl" not in gog_tools._auth_processes

    @pytest.mark.asyncio
    async def test_auth_add_fase2_no_active_process(self):
        """Fase 2 zonder actief proces geeft duidelijke foutmelding."""
        result = await self.tool.execute(
            service="auth",
            command="add user@test.nl",
            redirect_url="http://localhost:1/?code=123",
        )

        assert "geen actief auth proces" in result
        assert "user@test.nl" in result

    @pytest.mark.asyncio
    async def test_auth_add_fase2_process_already_dead(self):
        """Fase 2 met een al beeindigd proces geeft foutmelding."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1  # Proces al gestopt
        mock_proc.returncode = 1
        mock_proc.stdout = io.StringIO("some output")
        mock_proc.stderr = io.StringIO("some error")

        gog_tools._auth_processes["user@test.nl"] = mock_proc

        result = await self.tool.execute(
            service="auth",
            command="add user@test.nl",
            redirect_url="http://localhost:1/?code=123",
        )

        assert "al beeindigd" in result

    @pytest.mark.asyncio
    async def test_auth_add_fase1_cleans_old_process(self):
        """Fase 1 ruimt een oud proces op voordat een nieuw wordt gestart."""
        old_proc = MagicMock()
        old_proc.kill.return_value = None
        old_proc.wait.return_value = None
        gog_tools._auth_processes["user@test.nl"] = old_proc

        auth_output = (
            "Visit this URL to authorize:\n"
            "https://accounts.google.com/o/oauth2/auth?client_id=123\n\n"
            "Paste redirect URL (Enter or Ctrl-D): "
        )
        new_proc = MagicMock()
        new_proc.stdout = io.StringIO(auth_output)
        new_proc.stderr = MagicMock()
        new_proc.poll.return_value = None

        with patch("tools.subprocess.Popen", return_value=new_proc):
            await self.tool.execute(service="auth", command="add user@test.nl")

        old_proc.kill.assert_called_once()
        assert gog_tools._auth_processes["user@test.nl"] is new_proc

    @pytest.mark.asyncio
    async def test_auth_add_injects_manual_flag(self):
        """Verifieert dat --manual altijd wordt toegevoegd."""
        auth_output = (
            "Visit this URL to authorize:\n"
            "https://accounts.google.com/o/oauth2/auth?client_id=123\n\n"
            "Paste redirect URL (Enter or Ctrl-D): "
        )
        mock_proc = MagicMock()
        mock_proc.stdout = io.StringIO(auth_output)
        mock_proc.stderr = MagicMock()

        with patch("tools.subprocess.Popen", return_value=mock_proc) as mock_popen:
            await self.tool.execute(service="auth", command="add user@test.nl")
            cmd = mock_popen.call_args[0][0]
            assert "--manual" in cmd

    @pytest.mark.asyncio
    async def test_auth_add_no_email_returns_error(self):
        """Auth add zonder email geeft foutmelding."""
        result = await self.tool.execute(service="auth", command="add")
        assert "email" in result.lower()

    @pytest.mark.asyncio
    async def test_auth_add_fase2_broken_pipe(self):
        """Fase 2 met broken pipe (proces crashed) geeft foutmelding."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.stdin = MagicMock()
        mock_proc.stdin.write.side_effect = BrokenPipeError

        gog_tools._auth_processes["user@test.nl"] = mock_proc

        result = await self.tool.execute(
            service="auth",
            command="add user@test.nl",
            redirect_url="http://localhost:1/?code=123",
        )

        assert "onverwacht gestopt" in result

    @pytest.mark.asyncio
    async def test_auth_add_fase1_no_url_in_output(self):
        """Fase 1 waarbij geen auth URL in de output staat."""
        mock_proc = MagicMock()
        mock_proc.stdout = io.StringIO("Error: invalid credentials\n")
        mock_proc.stderr = io.StringIO("")
        mock_proc.kill.return_value = None
        mock_proc.wait.return_value = None

        with patch("tools.subprocess.Popen", return_value=mock_proc):
            result = await self.tool.execute(
                service="auth", command="add user@test.nl"
            )

        assert "kon geen auth URL vinden" in result
        assert "user@test.nl" not in gog_tools._auth_processes


# --- Helper function tests ---


class TestDecodeEscapeSequences:
    """Tests voor _decode_escape_sequences helper."""

    def test_literal_newline_becomes_real_newline(self):
        assert gog_tools._decode_escape_sequences("Hallo\\nWereld") == "Hallo\nWereld"

    def test_literal_tab_becomes_real_tab(self):
        assert gog_tools._decode_escape_sequences("col1\\tcol2") == "col1\tcol2"

    def test_literal_return_becomes_real_return(self):
        assert gog_tools._decode_escape_sequences("line\\r") == "line\r"

    def test_text_without_escapes_unchanged(self):
        plain = "Gewone tekst zonder speciale tekens"
        assert gog_tools._decode_escape_sequences(plain) == plain

    def test_dutch_characters_survive(self):
        """Nederlandse tekens met accenten overleven de decoding."""
        text = "Café résumé naïef\\nTweede regel"
        result = gog_tools._decode_escape_sequences(text)
        assert result == "Café résumé naïef\nTweede regel"

    def test_multiple_newlines(self):
        text = "Regel 1\\nRegel 2\\nRegel 3"
        result = gog_tools._decode_escape_sequences(text)
        assert result == "Regel 1\nRegel 2\nRegel 3"

    def test_mixed_escapes(self):
        text = "Header\\n\\tIndented\\nEnd"
        result = gog_tools._decode_escape_sequences(text)
        assert result == "Header\n\tIndented\nEnd"


class TestDecodeEscapeInExecute:
    """Integratie test: execute() decodeert escape sequences in command args."""

    def setup_method(self):
        gog_runner._gog_path = "/usr/bin/gog"
        gog_runner._allowed_services = {"gmail"}
        self.tool = gog_tools.GogExec()

    def teardown_method(self):
        gog_runner._gog_path = None
        gog_runner._allowed_services = set()

    @pytest.mark.asyncio
    async def test_execute_decodes_body_newlines(self):
        """Escaped \\n in --body wordt omgezet naar echte newline voor de runner."""
        with patch.object(gog_runner, "run") as mock_run:
            mock_run.return_value = gog_runner.GogResult(
                stdout="sent", stderr="", returncode=0
            )
            await self.tool.execute(
                service="gmail",
                command="send --to x@y.nl --subject Test --body 'Hallo\\nGroet'",
                json_output=False,
            )
            args = mock_run.call_args[0][0]
            # De body moet een echte newline bevatten
            body_idx = args.index("--body") + 1
            assert "\n" in args[body_idx]
            assert "\\n" not in args[body_idx]


class TestAuthHelpers:
    def test_extract_email_from_parts(self):
        assert gog_tools._extract_email_from_parts(["add", "user@test.nl"]) == "user@test.nl"
        assert gog_tools._extract_email_from_parts(["add", "user@test.nl", "--manual"]) == "user@test.nl"
        assert gog_tools._extract_email_from_parts(["add", "--manual"]) is None
        assert gog_tools._extract_email_from_parts(["add"]) is None

    def test_extract_auth_url(self):
        output = "Visit this URL:\nhttps://accounts.google.com/o/oauth2/auth?client_id=123&scope=email\nPaste:"
        url = gog_tools._extract_auth_url(output)
        assert url == "https://accounts.google.com/o/oauth2/auth?client_id=123&scope=email"

        assert gog_tools._extract_auth_url("no url here") is None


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
