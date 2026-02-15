"""GOG Extension -- Google Workspace integratie via gog CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

# Voeg extensie-directory toe aan sys.path zodat sibling imports werken
_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

from loguru import logger

from cortexbot.extensions.base import Extension

import runner as gog_runner


class GOGExtension(Extension):
    """Google Workspace integratie via de gog CLI."""

    async def setup(self) -> None:
        # Bepaal gog binary pad: config of autodetect
        config_path = self.context.config.get("gog_binary")
        if config_path:
            gog_path = config_path
        else:
            gog_path = shutil.which("gog")

        if not gog_path:
            raise RuntimeError(
                "gog CLI niet gevonden. Installeer gog of configureer "
                "'gog_binary' in de extension config."
            )

        # Zet module-level referenties
        gog_runner._gog_path = gog_path

        # Configureer allowed services op runner (gedeeld module object)
        services = self.context.config.get("services", [])
        gog_runner._allowed_services = set(services)

        # Auth check: controleer of er accounts geconfigureerd zijn
        accounts = self._check_accounts(gog_path)
        if accounts is None:
            logger.warning("GOG auth check mislukt -- kon geen accounts ophalen")
        elif len(accounts) == 0:
            logger.warning(
                "GOG: geen accounts geconfigureerd. "
                "Voer 'gog auth add <email>' uit om een account toe te voegen."
            )
        else:
            emails = [a.get("email", "?") for a in accounts]
            logger.info("GOG extensie geladen ({} accounts: {})", len(accounts), ", ".join(emails))
            return

        logger.info("GOG extensie geladen (binary: {})", gog_path)

    async def teardown(self) -> None:
        gog_runner._gog_path = None
        gog_runner._allowed_services = set()
        logger.info("GOG extensie afgesloten")

    @staticmethod
    def _check_accounts(gog_path: str) -> list[dict] | None:
        """Haal geconfigureerde accounts op. Retourneert None bij fout."""
        try:
            proc = subprocess.run(
                [gog_path, "auth", "list", "--json"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode != 0:
                return None
            data = json.loads(proc.stdout)
            return data.get("accounts", [])
        except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError):
            return None
