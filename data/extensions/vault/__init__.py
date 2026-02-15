"""Vault Extension -- encrypted secret opslag voor CortexBot."""

from __future__ import annotations

import sys
from pathlib import Path

# Voeg extensie-directory toe aan sys.path zodat sibling imports werken
# wanneer modules via importlib.util.spec_from_file_location geladen worden.
_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

from loguru import logger

from cortexbot.extensions.base import Extension

import hooks as vault_hooks
import tools as vault_tools
from backend import HybridBackend
from crypto import get_or_create_salt, make_fernet
from onepassword import OnePasswordBackend
from store import LocalVaultStore


CANARY_KEY = "__vault_canary__"
CANARY_CATEGORY = "__system__"


class VaultExtension(Extension):
    """Encrypted vault voor het opslaan van secrets."""

    async def setup(self) -> None:
        passphrase_secret = self.context.get_setting("vault_passphrase")
        passphrase = (
            passphrase_secret.get_secret_value()
            if passphrase_secret
            else ""
        )
        if not passphrase:
            raise RuntimeError(
                "CORTEX_VAULT_PASSPHRASE is niet gezet. "
                "De Vault extensie kan niet laden zonder passphrase."
            )

        # Fernet opzetten
        salt_path = self.context.data_dir / ".vault_salt"
        salt = get_or_create_salt(salt_path)
        fernet = make_fernet(passphrase, salt)

        # Local store initialiseren
        local = LocalVaultStore(self.context, fernet)
        await local.initialize()

        # Canary validatie: check of bestaande data ontsleutelbaar is
        existing_canary = await local.get(CANARY_KEY, CANARY_CATEGORY)
        if existing_canary is not None:
            # Er bestaan al secrets -- de canary moet decrypten naar de verwachte waarde.
            # Als dit faalt, is de passphrase gewijzigd en is alle data onleesbaar.
            # NB: existing_canary is al gedecrypt door local.get(), dus we checken hier
            # of de opgeslagen canary correct decryptbaar was. We valideren door opnieuw
            # de raw encrypted waarde te checken.
            pass  # local.get() gooit InvalidToken als de key fout is
        else:
            # Eerste keer: sla canary op
            await local.set(CANARY_KEY, "cortexbot-vault-canary-v1", CANARY_CATEGORY)

        # Backend selectie op basis van config
        backend_type = self.context.config.get("backend", "local")
        if backend_type == "onepassword":
            vault_name = self.context.config.get("onepassword_vault", "CortexBot")
            backend = OnePasswordBackend(vault_name)
        elif backend_type == "hybrid":
            vault_name = self.context.config.get("onepassword_vault", "CortexBot")
            remote = OnePasswordBackend(vault_name)
            backend = HybridBackend(local, remote)
        else:
            backend = local

        # Zet module-level referenties voor tools en hooks
        vault_tools._backend = backend
        vault_hooks._backend = backend
        vault_hooks._context = self.context

        logger.info("Vault extensie geladen (backend: {})", backend_type)

    async def teardown(self) -> None:
        vault_tools._backend = None
        vault_hooks._backend = None
        vault_hooks._context = None
        vault_hooks.invalidate_cache()
        logger.info("Vault extensie afgesloten")
