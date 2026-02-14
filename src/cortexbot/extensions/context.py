"""ExtensionContext -- gecontroleerde toegang voor extensions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class ExtensionContext:
    """Biedt gecontroleerde toegang tot CortexBot internals voor een extension.

    Extensions krijgen GEEN directe Cortex/LLM/Hippocampus toegang.
    DB schrijf-acties zijn beperkt tot ext_{id}_* tabellen en audit_log.
    """

    extension_id: str
    config: dict[str, Any] = field(default_factory=dict)
    data_dir: Path = field(default_factory=lambda: Path("."))
    _db: Any = field(default=None, repr=False)
    _bus: Any = field(default=None, repr=False)
    _settings: Any = field(default=None, repr=False)

    async def query_db(
        self, table: str, where: str = "", params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        """Read-only database query."""
        if not self._db:
            return []
        return await self._db.query(table, where=where, params=params)

    async def insert_db(self, table: str, data: dict[str, Any]) -> None:
        """Insert in database -- alleen ext_{id}_* en audit_log tabellen."""
        allowed_prefix = f"ext_{self.extension_id}_"
        if table != "audit_log" and not table.startswith(allowed_prefix):
            raise PermissionError(
                f"Extension '{self.extension_id}' mag niet schrijven naar tabel '{table}'. "
                f"Gebruik tabellen met prefix '{allowed_prefix}' of 'audit_log'."
            )
        if not self._db:
            raise RuntimeError("Geen database beschikbaar")
        await self._db.insert(table, data)

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Lees een setting (read-only)."""
        if not self._settings:
            return default
        return getattr(self._settings, key, default)

    async def publish_message(self, content: str, source: str = "") -> None:
        """Publiceer een bericht via de MessageBus."""
        if not self._bus:
            logger.warning("Geen MessageBus beschikbaar voor extension '{}'", self.extension_id)
            return
        from cortexbot.bus.events import OutboundMessage

        await self._bus.publish_outbound(
            OutboundMessage(
                content=content,
                source=source or f"ext_{self.extension_id}",
            )
        )
