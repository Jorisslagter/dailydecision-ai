"""GOG tools -- gog_exec voor Google Workspace CLI."""

from __future__ import annotations

import datetime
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

# Patronen die duiden op een ontbrekende tijdzone definitie
_MISSING_TIMEZONE_PATTERNS = [
    re.compile(r"missing time zone", re.IGNORECASE),
    re.compile(r"time zone.*required", re.IGNORECASE),
    re.compile(r"timeZone.*required", re.IGNORECASE),
]

# Datetime zonder tijdzone: YYYY-MM-DDTHH:MM:SS (geen +, - of Z erachter)
_DATETIME_NO_TZ_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?![\+\-Z\d])")

# Gevaarlijke gog-global flags die de LLM niet mag injecteren
_BLOCKED_FLAGS = frozenset({
    "--force", "--no-input", "--client", "--enable-commands",
})

# Veelgemaakte command fouten per service: (patroon, vervanging)
_COMMAND_FIXES: dict[str, list[tuple[re.Pattern, str]]] = {
    "calendar": [
        # "calendars list" is geen geldig subcommand; "list" wel
        (re.compile(r"^calendars\s+list\b"), "list"),
        # "events create" -> "create"
        (re.compile(r"^events\s+create\b"), "create"),
    ],
}

# Actieve auth processen: email -> Popen object
_auth_processes: dict[str, subprocess.Popen] = {}


def _local_tz_offset() -> str:
    """Retourneer lokale timezone offset als string, bijv. '+01:00'."""
    offset = datetime.datetime.now(datetime.timezone.utc).astimezone().utcoffset()
    assert offset is not None
    total_seconds = int(offset.total_seconds())
    sign = "+" if total_seconds >= 0 else "-"
    total_seconds = abs(total_seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes = remainder // 60
    return f"{sign}{hours:02d}:{minutes:02d}"


def _inject_timezone(command: str) -> str:
    """Voeg lokale timezone toe aan datetime strings zonder timezone."""
    tz = _local_tz_offset()
    return _DATETIME_NO_TZ_RE.sub(lambda m: m.group(1) + tz, command)


def _is_timezone_error(output: str) -> bool:
    return any(p.search(output) for p in _MISSING_TIMEZONE_PATTERNS)


def _normalize_command(service: str, command: str) -> str:
    """Corrigeer veelgemaakte commando-fouten voor een specifieke service."""
    fixes = _COMMAND_FIXES.get(service, [])
    for pattern, replacement in fixes:
        fixed = pattern.sub(replacement, command, count=1)
        if fixed != command:
            logger.info("GOG command auto-fix: '{}' -> '{}' (service={})", command, fixed, service)
            return fixed
    return command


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
        "Ondersteunt gmail, calendar (ook 'cal' als alias), drive, contacts, tasks, sheets, docs, slides, people. "
        "Calendar events lezen: 'events list --account x', 'events list --days 7 --account x'. "
        "Calendar event aanmaken: 'create primary --summary Titel --from 2026-02-20T14:00:00+01:00 --to 2026-02-20T15:00:00+01:00 --account x'. "
        "LET OP: gebruik 'create', NIET 'events create'. Tijden ALTIJD met tijdzone (+01:00 of +00:00). "
        "Missende tijdzone wordt automatisch hersteld. "
        "Gmail threads lezen: 'thread get <threadId> --full --account x'. "
        "Bijlagen: 'thread attachments <threadId> --download --account x'. "
        "Voor auth add: stap 1 zonder redirect_url geeft de auth URL, stap 2 met redirect_url voltooit de authenticatie."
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

        # Normaliseer veelgemaakte command fouten (bijv. "calendars list" -> "list")
        command = _normalize_command(service, command)
        try:
            command_parts = shlex.split(command) if command else []
        except ValueError as e:
            return f"Error: ongeldige command syntax na normalisatie: {e}"
        command_parts = [_decode_escape_sequences(p) for p in command_parts]

        is_attachment_download = service == "gmail" and bool(_ATTACHMENT_COMMANDS.search(command))
        result = self._build_and_run(service, command, command_parts, json_output, is_attachment_download)

        # Check op timezone-fout: auto-retry met timezone toegevoegd
        combined_output = f"{result.stdout}\n{result.stderr}"
        if result.returncode != 0 and _is_timezone_error(combined_output):
            fixed_command = _inject_timezone(command)
            if fixed_command != command:
                logger.info("GOG timezone auto-fix: opnieuw proberen met tijdzone")
                try:
                    fixed_parts = [_decode_escape_sequences(p) for p in shlex.split(fixed_command)]
                except ValueError:
                    fixed_parts = command_parts
                result = self._build_and_run(service, fixed_command, fixed_parts, json_output, is_attachment_download)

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
        if result.json_data is not None:
            output = _format_json(result.json_data)
        else:
            output = result.stdout.strip() or "(geen output)"

        # Bij attachment downloads: meld de opgeslagen bestanden
        if is_attachment_download:
            saved = _list_recent_attachments()
            if saved:
                output += "\n\nBijlagen opgeslagen in data/attachments/:\n" + "\n".join(
                    f"  - {f}" for f in saved
                )

        return output

    def _build_and_run(
        self,
        service: str,
        command: str,
        command_parts: list[str],
        json_output: bool,
        is_attachment_download: bool,
    ):
        """Bouw args en roep de gog runner aan."""
        args = [service, *command_parts]

        timeout = 30
        if is_attachment_download:
            timeout = 120
            _ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
            if "--out-dir" not in command and "--out" not in command:
                if "thread" in command:
                    args.extend(["--out-dir", str(_ATTACHMENTS_DIR)])
                else:
                    args.extend(["--out", str(_ATTACHMENTS_DIR)])

        if json_output:
            args.append("--json")

        return _runner.run(args, timeout=timeout)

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
                    "description": "Google service: gmail, calendar (alias: cal), drive, contacts, tasks, sheets, docs, slides, people, auth",
                    "enum": (
                        sorted(_runner._allowed_services | {"cal"})
                        if _runner._allowed_services
                        else ["auth", "cal", "calendar", "contacts", "docs", "drive",
                              "gmail", "people", "sheets", "slides", "tasks"]
                    ),
                },
                "command": {
                    "type": "string",
                    "description": (
                        "Het gog subcommando en argumenten. Voorbeelden: "
                        "gmail: 'search \"in:inbox\" --account x', 'thread get <id> --full --account x'. "
                        "calendar: 'events list --days 7 --account x', "
                        "'create primary --summary Titel --from 2026-02-20T14:00:00+01:00 --to 2026-02-20T15:00:00+01:00 --account x'. "
                        "Tijdzone (+01:00) wordt automatisch toegevoegd als die ontbreekt."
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
