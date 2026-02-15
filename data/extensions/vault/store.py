"""LocalVaultStore -- encrypted secret opslag via SQLite en ExtensionContext."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from cryptography.fernet import Fernet

_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

from backend import VaultBackend
from crypto import decrypt, encrypt

if TYPE_CHECKING:
    from cortexbot.extensions.context import ExtensionContext

TABLE = "ext_vault_secrets"

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    key TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'default',
    encrypted_value TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (key, category)
)
"""


class LocalVaultStore(VaultBackend):
    """Fernet-encrypted secrets in SQLite via ExtensionContext."""

    def __init__(self, context: ExtensionContext, fernet: Fernet) -> None:
        self._ctx = context
        self._fernet = fernet

    async def initialize(self) -> None:
        """Maak de secrets tabel aan als die nog niet bestaat."""
        await self._ctx.execute_db(CREATE_TABLE_SQL)

    async def get(self, key: str, category: str = "default") -> str | None:
        rows = await self._ctx.query_db(
            TABLE, where="key = ? AND category = ?", params=(key, category)
        )
        if not rows:
            return None
        return decrypt(self._fernet, rows[0]["encrypted_value"])

    async def set(self, key: str, value: str, category: str = "default") -> None:
        encrypted = encrypt(self._fernet, value)
        now = datetime.now(timezone.utc).isoformat()
        # INSERT OR REPLACE via execute_db
        await self._ctx.execute_db(
            f"INSERT OR REPLACE INTO {TABLE} (key, category, encrypted_value, created_at, updated_at) "
            f"VALUES (?, ?, ?, ?, ?)",
            (key, category, encrypted, now, now),
        )

    async def delete(self, key: str, category: str = "default") -> bool:
        exists = await self.exists(key, category)
        if not exists:
            return False
        await self._ctx.delete_db(TABLE, where="key = ? AND category = ?", params=(key, category))
        return True

    async def list_keys(self, category: str = "") -> list[str]:
        if category:
            rows = await self._ctx.query_db(TABLE, where="category = ?", params=(category,))
        else:
            rows = await self._ctx.query_db(TABLE)
        return [f"{row['category']}/{row['key']}" for row in rows]

    async def exists(self, key: str, category: str = "default") -> bool:
        rows = await self._ctx.query_db(
            TABLE, where="key = ? AND category = ?", params=(key, category)
        )
        return len(rows) > 0
