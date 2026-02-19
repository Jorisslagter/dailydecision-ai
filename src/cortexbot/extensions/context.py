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
        self._validate_table_access(table)
        if not self._db:
            raise RuntimeError("Geen database beschikbaar")
        await self._db.insert(table, data)

    async def delete_db(
        self, table: str, where: str, params: tuple[Any, ...] = ()
    ) -> None:
        """Delete rijen uit database -- alleen ext_{id}_* tabellen."""
        if not where:
            raise ValueError("WHERE clause is verplicht voor delete_db (voorkomt full table delete)")
        self._validate_table_access(table)
        if not self._db:
            raise RuntimeError("Geen database beschikbaar")
        await self._db.execute(f"DELETE FROM {table} WHERE {where}", params)

    async def execute_db(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Voer een enkele SQL query uit -- alleen op ext_{id}_* tabellen.

        Retourneert rijen bij SELECT, lege lijst bij schrijf-operaties.
        Meerdere statements (;) zijn niet toegestaan.
        """
        # Blokkeer meerdere statements
        stripped = sql.strip().rstrip(";")
        if ";" in stripped:
            raise PermissionError("Meerdere SQL statements zijn niet toegestaan in execute_db")

        # Valideer dat de query ext_{id}_* tabellen betreft
        allowed_prefix = f"ext_{self.extension_id}_"
        sql_upper = sql.upper()
        # Sta audit_log toe voor INSERT, alle andere mutaties alleen ext_ prefix
        is_read = sql_upper.lstrip().startswith("SELECT")
        if not is_read:
            # Zoek tabelnaam in SQL (INSERT INTO x, UPDATE x, DELETE FROM x, CREATE TABLE x)
            if "AUDIT_LOG" not in sql_upper and allowed_prefix.upper() not in sql_upper:
                raise PermissionError(
                    f"Extension '{self.extension_id}' mag alleen ext_{self.extension_id}_* "
                    f"tabellen muteren of audit_log."
                )
        if not self._db:
            raise RuntimeError("Geen database beschikbaar")

        if is_read:
            cursor = await self._db.db.execute(sql, params)
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
        else:
            await self._db.execute(sql, params)
            return []

    def _validate_table_access(self, table: str) -> None:
        """Valideer dat een tabel toegankelijk is voor deze extension."""
        allowed_prefix = f"ext_{self.extension_id}_"
        if table != "audit_log" and not table.startswith(allowed_prefix):
            raise PermissionError(
                f"Extension '{self.extension_id}' mag niet schrijven naar tabel '{table}'. "
                f"Gebruik tabellen met prefix '{allowed_prefix}' of 'audit_log'."
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Lees een setting (read-only)."""
        if not self._settings:
            return default
        return getattr(self._settings, key, default)

    async def publish_inbound_task(
        self,
        task_description: str,
        agent: str = "",
        from_agent: str = "",
        context: dict | None = None,
    ) -> None:
        """Injecteer een taak als InboundMessage in de lokale bus.

        Bedoeld voor extensies die NATS-berichten of externe events willen
        omzetten naar een normale agenttaak.
        """
        if not self._bus:
            logger.warning("Geen bus beschikbaar voor extension '{}'", self.extension_id)
            return
        from cortexbot.bus.events import InboundMessage
        from cortexbot.models.types import Task

        msg = InboundMessage(
            task=Task(
                description=task_description,
                context={"from_agent": from_agent, **(context or {})},
            ),
            source=f"agent:{from_agent}" if from_agent else f"ext_{self.extension_id}",
            agent_profile=None,  # Wordt opgezocht via agent naam in de SessionManager
            bypass_debounce=True,
        )
        # Als een target agent opgegeven is, zet de source zodat de juiste sessie aangemaakt wordt
        if agent:
            msg.source = f"agent:{from_agent}" if from_agent else f"ext_{self.extension_id}"
            # Geef de task context mee zodat Cortex de juiste agent kan opzoeken
            msg.task.context["target_agent"] = agent
        await self._bus.publish_inbound(msg)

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
