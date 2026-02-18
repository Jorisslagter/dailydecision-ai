"""Moneybird Extension -- boekhoudintegratie via Moneybird API (multi-administratie)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Voeg extensie-directory toe aan sys.path zodat sibling imports werken
_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

from dotenv import dotenv_values
from loguru import logger

from cortexbot.extensions.base import Extension

import client as mb_client


def _env_get(key: str, dotenv_vals: dict[str, str | None]) -> str | None:
    """Lees env var: eerst os.environ, dan .env als fallback."""
    return os.environ.get(key) or dotenv_vals.get(key) or None


class MoneybirdExtension(Extension):
    """Moneybird boekhoudintegratie via de Moneybird REST API (multi-administratie)."""

    async def setup(self) -> None:
        config = self.context.config
        api_url = config.get("api_url", "https://moneybird.com/api/v2")
        default_hourly_rate = float(config.get("default_hourly_rate", 85.0))

        administrations_config = config.get("administrations", [])
        if not administrations_config:
            raise RuntimeError(
                "Geen administraties geconfigureerd in extension.yaml. "
                "Voeg minstens 1 administratie toe onder config.administrations."
            )

        # Laad .env als fallback voor env vars (uv run/python laden .env niet automatisch)
        dotenv_vals = dotenv_values(".env")

        # Verzamel administraties waarvoor env vars beschikbaar zijn
        loaded: list[dict[str, str]] = []
        for admin in administrations_config:
            admin_id = admin.get("id")
            token_env = admin.get("api_token_env", "")
            admin_id_env = admin.get("administration_id_env", "")

            if not admin_id or not token_env or not admin_id_env:
                logger.warning(
                    "Moneybird: administratie overgeslagen (onvolledige config): {}",
                    admin,
                )
                continue

            api_token = _env_get(token_env, dotenv_vals)
            administration_id = _env_get(admin_id_env, dotenv_vals)

            if not api_token or not administration_id:
                logger.warning(
                    "Moneybird: administratie '{}' overgeslagen -- "
                    "env vars {} en/of {} niet gezet",
                    admin_id,
                    token_env,
                    admin_id_env,
                )
                continue

            loaded.append({
                "id": admin_id,
                "api_token": api_token,
                "administration_id": administration_id,
            })

        if not loaded:
            raise RuntimeError(
                "Geen enkele Moneybird administratie kon laden. "
                "Controleer de env vars in .env voor minstens 1 administratie."
            )

        await mb_client.init(
            loaded,
            api_url=api_url,
            default_hourly_rate=default_hourly_rate,
        )

        names = [a["id"] for a in loaded]
        logger.info(
            "Moneybird extensie geladen ({} administratie(s): {})",
            len(loaded),
            ", ".join(names),
        )

    async def teardown(self) -> None:
        await mb_client.close()
        logger.info("Moneybird extensie afgesloten")
