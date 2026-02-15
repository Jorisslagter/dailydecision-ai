"""GOG tools -- gog_exec voor Google Workspace CLI."""

from __future__ import annotations

import re
import shlex
from typing import Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

import runner as gog_runner

# Module-level runner referentie, gezet door GOGExtension.setup()
# NB: _runner IS het runner module (gedeeld via sys.modules), dus
# _runner._gog_path en _runner._allowed_services zijn altijd actueel.
_runner = gog_runner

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


def _is_auth_error(output: str) -> bool:
    """Check of de output duidt op een OAuth authenticatie probleem."""
    return any(p.search(output) for p in _AUTH_ERROR_PATTERNS)


def _validate_command_parts(parts: list[str]) -> str | None:
    """Valideer command parts op geblokkeerde flags. Retourneert foutmelding of None."""
    for part in parts:
        if part in _BLOCKED_FLAGS:
            return f"Error: flag '{part}' is niet toegestaan via gog_exec"
    return None


class GogExec(Tool):
    name = "gog_exec"
    description = (
        "Voer een Google Workspace commando uit via de gog CLI. "
        "Ondersteunt gmail, cal, drive, contacts, tasks, sheets, docs, slides, people."
    )
    required_permission = PermissionLevel.EXECUTE

    async def execute(self, **kwargs: Any) -> str:
        if not _runner._gog_path:
            return "Error: GOG extension niet geinitialiseerd"

        service = kwargs.get("service", "").strip()
        command = kwargs.get("command", "").strip()
        json_output = kwargs.get("json_output", True)

        # Valideer service
        if not service:
            return "Error: 'service' is verplicht"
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

        # Valideer op geblokkeerde flags
        error = _validate_command_parts(command_parts)
        if error:
            return error

        # Bouw args: service + subcommands/flags (geen '--' separator,
        # want gog gebruikt geneste subcommands die dat niet ondersteunen)
        args = [service, *command_parts]

        if json_output:
            args.append("--json")

        result = _runner.run(args)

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
            return _format_json(result.json_data)

        return result.stdout.strip() or "(geen output)"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "service": {
                    "type": "string",
                    "description": "Google service (gmail, cal, drive, contacts, tasks, sheets, docs, slides, people)",
                    "enum": sorted(_runner._allowed_services) if _runner._allowed_services else [
                        "gmail", "cal", "drive", "contacts", "tasks",
                        "sheets", "docs", "slides", "people",
                    ],
                },
                "command": {
                    "type": "string",
                    "description": (
                        "Het gog subcommando en argumenten, bijv. "
                        "'labels list --account user@example.com', "
                        "'send --to user@example.com --subject Hallo --body Tekst'"
                    ),
                },
                "json_output": {
                    "type": "boolean",
                    "description": "Vraag JSON output aan (default: true)",
                    "default": True,
                },
            },
            "required": ["service", "command"],
        }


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
