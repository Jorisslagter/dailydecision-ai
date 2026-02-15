"""GogRunner -- subprocess wrapper voor de gog CLI."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any

from cortexbot.security.sandbox import _HOST_ENV_WHITELIST, _truncate_output

# Gezet door GOGExtension.setup()
_gog_path: str | None = None
_allowed_services: set[str] = set()


@dataclass
class GogResult:
    """Resultaat van een gog CLI aanroep."""

    stdout: str
    stderr: str
    returncode: int
    json_data: Any = field(default=None)


def run(args: list[str], timeout: int = 30) -> GogResult:
    """Voer een gog commando uit.

    Args:
        args: CLI argumenten (bijv. ["gmail", "list", "--limit", "5"]).
        timeout: Maximale wachttijd in seconden.

    Returns:
        GogResult met stdout, stderr, returncode en optioneel geparseerde JSON.
    """
    if not _gog_path:
        return GogResult(
            stdout="",
            stderr="Error: gog binary niet geconfigureerd",
            returncode=1,
        )

    cmd = [_gog_path, *args]

    env = {k: v for k, v in os.environ.items() if k in _HOST_ENV_WHITELIST}

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return GogResult(
            stdout="",
            stderr=f"Error: gog commando timeout na {timeout}s",
            returncode=124,
        )
    except FileNotFoundError:
        return GogResult(
            stdout="",
            stderr=f"Error: gog binary niet gevonden op {_gog_path}",
            returncode=127,
        )

    stdout = _truncate_output(proc.stdout)
    stderr = _truncate_output(proc.stderr)

    # Probeer JSON te parsen als --json in de args zat
    json_data = None
    if "--json" in args and proc.returncode == 0 and stdout.strip():
        try:
            json_data = json.loads(stdout)
        except json.JSONDecodeError:
            pass  # Niet alle commando's geven valide JSON terug

    return GogResult(
        stdout=stdout,
        stderr=stderr,
        returncode=proc.returncode,
        json_data=json_data,
    )
