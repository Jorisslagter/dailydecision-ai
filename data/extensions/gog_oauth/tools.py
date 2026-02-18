"""GOG tools -- gog_exec voor Google Workspace CLI."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import threading
from typing import Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.security.sandbox import _HOST_ENV_WHITELIST, _truncate_output
from cortexbot.tools.base import Tool

from pathlib import Path

import runner as gog_runner

# Module-level runner referentie, gezet door GOGExtension.setup()
# NB: _runner IS het runner module (gedeeld via sys.modules), dus
# _runner._gog_path en _runner._allowed_services zijn altijd actueel.
_runner = gog_runner

# Attachments directory voor downloads
_ATTACHMENTS_DIR = Path(__file__).resolve().parent.parent.parent / "attachments"

# Commando-patronen die bijlagen downloaden
_ATTACHMENT_COMMANDS = re.compile(
    r"^(attachment\b|thread\s+(get|attachments)\b.*--download)"
)

# Patronen die duiden op een verlopen/ingetrokken OAuth token
_AUTH_ERROR_PATTERNS = [
    re.compile(r"invalid_grant", re.IGNORECASE),
    re.compile(r"token has been expired or revoked", re.IGNORECASE),
    re.compile(r"token.?expired", re.IGNORECASE),
    re.compile(r"oauth2.*error", re.IGNORECASE),
    re.compile(r"credentials.*invalid", re.IGNORECASE),
]

# Gevaarlijke gog-global flags die de LLM niet mag injecteren
_BLOCKED_FLAGS = frozenset({
    "--force", "--no-input", "--client", "--enable-commands",
})

# Actieve auth processen: email -> Popen object
_auth_processes: dict[str, subprocess.Popen] = {}


def _is_auth_error(output: str) -> bool:
    """Check of de output duidt op een OAuth authenticatie probleem."""
    return any(p.search(output) for p in _AUTH_ERROR_PATTERNS)


def _decode_escape_sequences(text: str) -> str:
    """Zet letterlijke \\n, \\t, \\r om naar echte newlines/tabs/returns.

    Bewust simpele .replace() i.p.v. unicode_escape codec -- die laatste
    breekt op niet-ASCII tekst (bijv. Nederlandse tekens met accenten).
    """
    return text.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")


def _validate_command_parts(parts: list[str]) -> str | None:
    """Valideer command parts op geblokkeerde flags. Retourneert foutmelding of None."""
    for part in parts:
        if part in _BLOCKED_FLAGS:
            return f"Error: flag '{part}' is niet toegestaan via gog_exec"
    return None


def _extract_email_from_parts(parts: list[str]) -> str | None:
    """Haal email adres uit auth add command parts."""
    # auth add <email> [flags] -- email is het eerste niet-flag argument na 'add'
    for part in parts[1:]:  # Skip 'add'
        if not part.startswith("-"):
            return part
    return None


def _extract_auth_url(output: str) -> str | None:
    """Haal de OAuth URL uit gog auth add output."""
    match = re.search(r"(https://accounts\.google\.com/o/oauth2/auth\S+)", output)
    return match.group(1) if match else None


def _read_until_prompt(proc: subprocess.Popen, timeout: float = 15) -> str:
    """Lees stdout van een Popen proces tot de 'Paste redirect URL' prompt."""
    output_parts: list[str] = []

    def _reader():
        assert proc.stdout is not None
        while True:
            char = proc.stdout.read(1)
            if not char:
                break
            output_parts.append(char)
            # Stop zodra we de prompt zien
            current = "".join(output_parts)
            if "Paste redirect URL" in current:
                break

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()
    reader_thread.join(timeout=timeout)

    return "".join(output_parts)


class GogExec(Tool):
    name = "gog_exec"
    description = (
        "Voer een Google Workspace commando uit via de gog CLI. "
        "Ondersteunt gmail, calendar, drive, contacts, tasks, sheets, docs, slides, people. "
        "Calendar: events lezen via 'events list', aanmaken via 'create <calendarId> --summary ... --from ... --to ...', "
        "bijwerken via 'update <calendarId> <eventId>', verwijderen via 'delete <calendarId> <eventId>'. "
        "LET OP: 'create' is een top-level calendar commando, NIET 'events create'. "
        "Gmail threads: gebruik 'thread get <threadId> --full' om een volledige thread te lezen. "
        "LEES ALTIJD DE THREAD voor volledige context, niet alleen individuele berichten. "
        "Bijlagen: 'thread attachments <threadId> --download' downloadt alle bijlagen, "
        "'attachment <messageId> <attachmentId>' downloadt een enkele bijlage. "
        "Downloads worden automatisch opgeslagen in data/attachments/. "
        "Voor auth add: stap 1 zonder redirect_url geeft de auth URL, "
        "stap 2 met redirect_url voltooit de authenticatie."
    )
    required_permission = PermissionLevel.EXECUTE

    async def execute(self, **kwargs: Any) -> str:
        if not _runner._gog_path:
            return "Error: GOG extension niet geinitialiseerd"

        service = kwargs.get("service", "").strip()
        command = kwargs.get("command", "").strip()
        json_output = kwargs.get("json_output", True)
        redirect_url = kwargs.get("redirect_url", "").strip()

        # Valideer service (met alias-mapping voor veelgemaakte fouten)
        # NB: gog CLI gebruikt "calendar" als service naam
        _SERVICE_ALIASES = {"cal": "calendar", "gcal": "calendar", "google_calendar": "calendar"}
        if not service:
            return "Error: 'service' is verplicht"
        service = _SERVICE_ALIASES.get(service, service)
        if service not in _runner._allowed_services:
            return (
                f"Error: service '{service}' niet toegestaan. "
                f"Keuze uit: {', '.join(sorted(_runner._allowed_services))}"
            )

        # Bouw argument lijst
        try:
            command_parts = shlex.split(command) if command else []
        except ValueError as e:
            return f"Error: ongeldige command syntax: {e}"

        # Decode escape sequences (LLM stuurt \n als letterlijke tekens)
        command_parts = [_decode_escape_sequences(p) for p in command_parts]

        # Valideer op geblokkeerde flags
        error = _validate_command_parts(command_parts)
        if error:
            return error

        # Auth add flow: twee-fase interactief proces
        if service == "auth" and len(command_parts) >= 1 and command_parts[0] == "add":
            return await self._handle_auth_add(command_parts, redirect_url)

        # Bouw args: service + subcommands/flags (geen '--' separator,
        # want gog gebruikt geneste subcommands die dat niet ondersteunen)
        args = [service, *command_parts]

        # Attachment downloads: stel output directory in en gebruik langere timeout
        is_attachment_download = (
            service == "gmail"
            and _ATTACHMENT_COMMANDS.search(command)
        )
        timeout = 30
        if is_attachment_download:
            timeout = 120
            _ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
            # Voeg --out/--out-dir toe als die niet al gezet is
            if "--out-dir" not in command and "--out" not in command:
                # thread commando's gebruiken --out-dir, attachment gebruikt --out
                if "thread" in command:
                    args.extend(["--out-dir", str(_ATTACHMENTS_DIR)])
                else:
                    args.extend(["--out", str(_ATTACHMENTS_DIR)])

        if json_output:
            args.append("--json")

        result = _runner.run(args, timeout=timeout)

        # Check op auth errors
        combined_output = f"{result.stdout}\n{result.stderr}"
        if result.returncode != 0 and _is_auth_error(combined_output):
            account_hint = ""
            account_match = re.search(r"--account[= ](\S+)", command)
            if account_match:
                account_hint = f" voor account {account_match.group(1)}"
            logger.warning("GOG OAuth token verlopen{}", account_hint)
            return (
                f"Error: OAuth token is verlopen of ingetrokken{account_hint}. "
                f"De gebruiker moet opnieuw authenticeren met: gog auth add <email>"
            )

        # Overige foutafhandeling
        if result.returncode != 0:
            error_msg = result.stderr.strip() or result.stdout.strip() or "Onbekende fout"
            return f"Error (exit {result.returncode}): {error_msg}"

        # Geef gestructureerde output terug
        output = ""
        if result.json_data is not None:
            output = _format_json(result.json_data)
        else:
            output = result.stdout.strip() or "(geen output)"

        # Bij attachment downloads: meld de opgeslagen bestanden
        if is_attachment_download and result.returncode == 0:
            saved = _list_recent_attachments()
            if saved:
                output += "\n\nBijlagen opgeslagen in data/attachments/:\n" + "\n".join(
                    f"  - {f}" for f in saved
                )

        return output

    async def _handle_auth_add(self, command_parts: list[str], redirect_url: str) -> str:
        """Twee-fase auth add flow.

        Fase 1 (geen redirect_url): Start gog auth add --manual, retourneer auth URL.
        Fase 2 (met redirect_url): Feed redirect URL naar het wachtende proces.
        """
        email = _extract_email_from_parts(command_parts)
        if not email:
            return "Error: email adres ontbreekt in auth add commando"

        # Fase 2: voltooien met redirect URL
        if redirect_url:
            return self._complete_auth(email, redirect_url)

        # Fase 1: start auth proces en retourneer URL
        return self._start_auth(email, command_parts)

    def _start_auth(self, email: str, command_parts: list[str]) -> str:
        """Start gog auth add --manual en retourneer de auth URL."""
        # Ruim eventueel oud proces op
        if email in _auth_processes:
            old_proc = _auth_processes.pop(email)
            try:
                old_proc.kill()
                old_proc.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass

        # Bouw commando: auth add <email> --manual [overige flags]
        parts = [*command_parts]
        if "--manual" not in parts:
            parts.append("--manual")

        cmd = [_runner._gog_path, "auth", *parts]

        env = {k: v for k, v in os.environ.items() if k in _HOST_ENV_WHITELIST}

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
        except FileNotFoundError:
            return f"Error: gog binary niet gevonden op {_runner._gog_path}"

        # Lees output tot de prompt verschijnt
        output = _read_until_prompt(proc, timeout=15)

        auth_url = _extract_auth_url(output)
        if not auth_url:
            # Proces is waarschijnlijk gecrashed
            proc.kill()
            proc.wait(timeout=5)
            stderr = proc.stderr.read() if proc.stderr else ""
            return f"Error: kon geen auth URL vinden in output.\n{output}\n{stderr}"

        # Bewaar proces voor fase 2
        _auth_processes[email] = proc
        logger.info("GOG auth gestart voor {}, wacht op redirect URL", email)

        return (
            f"Auth URL voor {email}:\n{auth_url}\n\n"
            f"Navigeer naar deze URL en laat de gebruiker inloggen. "
            f"Na het inloggen redirect de browser naar een localhost URL die niet laadt. "
            f"Kopieer die volledige URL uit de adresbalk en roep gog_exec opnieuw aan met:\n"
            f'service="auth", command="add {email}", redirect_url="<de volledige localhost URL>"'
        )

    def _complete_auth(self, email: str, redirect_url: str) -> str:
        """Voltooi auth door redirect URL naar het wachtende proces te sturen."""
        proc = _auth_processes.pop(email, None)
        if proc is None:
            return (
                f"Error: geen actief auth proces voor {email}. "
                f"Start eerst fase 1: service='auth', command='add {email}'"
            )

        # Check of het proces nog leeft
        if proc.poll() is not None:
            stdout = proc.stdout.read() if proc.stdout else ""
            stderr = proc.stderr.read() if proc.stderr else ""
            return (
                f"Error: auth proces voor {email} is al beeindigd (exit {proc.returncode}).\n"
                f"{_truncate_output(stdout)}\n{_truncate_output(stderr)}\n"
                f"Start opnieuw met: service='auth', command='add {email}'"
            )

        try:
            # Stuur redirect URL naar stdin
            assert proc.stdin is not None
            proc.stdin.write(redirect_url + "\n")
            proc.stdin.flush()

            # Wacht op voltooiing
            stdout, stderr = proc.communicate(timeout=30)
            stdout = _truncate_output(stdout)
            stderr = _truncate_output(stderr)

            if proc.returncode == 0:
                logger.info("GOG auth voltooid voor {}", email)
                return f"Authenticatie voltooid voor {email}.\n{stdout}"
            else:
                return f"Error (exit {proc.returncode}): {stderr or stdout or 'Onbekende fout'}"

        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            return f"Error: auth voltooiing timeout voor {email}"
        except BrokenPipeError:
            return (
                f"Error: auth proces voor {email} is onverwacht gestopt. "
                f"Start opnieuw met: service='auth', command='add {email}'"
            )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "service": {
                    "type": "string",
                    "description": "Google service: gmail, calendar (NOT 'cal'), drive, contacts, tasks, sheets, docs, slides, people, auth",
                    "enum": sorted(_runner._allowed_services) if _runner._allowed_services else [
                        "auth", "gmail", "calendar", "drive", "contacts", "tasks",
                        "sheets", "docs", "slides", "people",
                    ],
                },
                "command": {
                    "type": "string",
                    "description": (
                        "Het gog subcommando en argumenten, bijv. "
                        "'labels list --account user@example.com', "
                        "'send --to user@example.com --subject Hallo --body Tekst', "
                        "'create primary --summary Titel --from 2026-02-20T14:00:00 --to 2026-02-20T15:00:00 --account x' (calendar event aanmaken). "
                        "LET OP voor calendar: gebruik 'create', NIET 'events create'."
                    ),
                },
                "json_output": {
                    "type": "boolean",
                    "description": "Vraag JSON output aan (default: true)",
                    "default": True,
                },
                "redirect_url": {
                    "type": "string",
                    "description": (
                        "Alleen voor auth add fase 2: de volledige redirect URL "
                        "uit de browser adresbalk (http://localhost:1/?state=...&code=...)"
                    ),
                },
            },
            "required": ["service", "command"],
        }


def _list_recent_attachments(max_age_seconds: int = 30) -> list[str]:
    """Lijst bestanden in de attachments dir die recent zijn aangemaakt."""
    import time

    if not _ATTACHMENTS_DIR.exists():
        return []

    cutoff = time.time() - max_age_seconds
    recent = []
    for f in _ATTACHMENTS_DIR.iterdir():
        if f.is_file() and f.stat().st_mtime >= cutoff:
            recent.append(f.name)
    return sorted(recent)


def _format_json(data: Any, max_items: int = 50) -> str:
    """Formatteer JSON data leesbaar, met limiet op aantal items."""
    if isinstance(data, list):
        total = len(data)
        if total > max_items:
            data = data[:max_items]
            suffix = f"\n... ({total - max_items} items niet getoond)"
        else:
            suffix = ""

        import json
        return json.dumps(data, indent=2, ensure_ascii=False, default=str) + suffix

    import json
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)
