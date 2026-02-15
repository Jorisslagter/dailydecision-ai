"""1Password CLI backend voor de Vault extensie."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from loguru import logger

_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

from backend import VaultBackend


class OnePasswordBackend(VaultBackend):
    """Vault backend via de 1Password CLI (`op`).

    Vereist dat `op` geinstalleerd is en er een actieve sessie is
    (via `op signin` of service account token).
    """

    def __init__(self, vault_name: str = "CortexBot") -> None:
        self._vault = vault_name

    def _item_title(self, key: str, category: str) -> str:
        """Bepaal de 1Password item titel voor een key/category combinatie.

        Gebruikt namespaced format: "CortexBot/{category}/{key}"
        Dit geeft duidelijke hierarchie in de 1Password UI en voorkomt
        naamconflicten met andere items in dezelfde vault.
        """
        # TODO: Implementeer jouw naming strategy hier.
        # Zie de learning mode prompt voor trade-offs.
        return f"CortexBot/{category}/{key}"

    async def _run_op(self, *args: str) -> tuple[bool, str]:
        """Voer een `op` CLI commando uit. Retourneert (success, output).

        Gebruikt create_subprocess_exec (geen shell) om command injection te voorkomen.
        Alle argumenten worden als aparte strings doorgegeven.
        """
        try:
            proc = await asyncio.create_subprocess_exec(
                "op", *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
            if proc.returncode == 0:
                return True, stdout.decode("utf-8").strip()
            return False, stderr.decode("utf-8").strip()
        except FileNotFoundError:
            return False, "1Password CLI (op) niet gevonden"
        except asyncio.TimeoutError:
            return False, "1Password CLI timeout (15s)"

    async def get(self, key: str, category: str = "default") -> str | None:
        title = self._item_title(key, category)
        ok, output = await self._run_op(
            "item", "get", title,
            "--vault", self._vault,
            "--fields", "label=secret",
            "--format", "json",
        )
        if not ok:
            return None
        try:
            data = json.loads(output)
            return data.get("value")
        except (json.JSONDecodeError, KeyError):
            return None

    async def set(self, key: str, value: str, category: str = "default") -> None:
        title = self._item_title(key, category)
        exists = await self.exists(key, category)
        if exists:
            ok, err = await self._run_op(
                "item", "edit", title,
                "--vault", self._vault,
                f"secret={value}",
            )
        else:
            ok, err = await self._run_op(
                "item", "create",
                "--category", "Password",
                "--title", title,
                "--vault", self._vault,
                f"secret={value}",
                "--tags", f"cortexbot,{category}",
            )
        if not ok:
            raise RuntimeError(f"1Password set mislukt voor '{key}': {err}")

    async def delete(self, key: str, category: str = "default") -> bool:
        title = self._item_title(key, category)
        ok, _ = await self._run_op(
            "item", "delete", title,
            "--vault", self._vault,
        )
        return ok

    async def list_keys(self, category: str = "") -> list[str]:
        args = ["item", "list", "--vault", self._vault, "--format", "json"]
        if category:
            args.extend(["--tags", category])
        ok, output = await self._run_op(*args)
        if not ok:
            return []
        try:
            items = json.loads(output)
            prefix = f"CortexBot/{category}/" if category else "CortexBot/"
            return [
                item["title"].removeprefix("CortexBot/")
                for item in items
                if item.get("title", "").startswith(prefix)
            ]
        except (json.JSONDecodeError, KeyError):
            return []

    async def exists(self, key: str, category: str = "default") -> bool:
        title = self._item_title(key, category)
        ok, _ = await self._run_op(
            "item", "get", title,
            "--vault", self._vault,
            "--format", "json",
        )
        return ok
