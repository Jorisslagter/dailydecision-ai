"""Tests voor uitgebreide audit logging (Fase 2.4)."""

from __future__ import annotations

import pytest

from cortexbot.store.database import Database, MIGRATIONS


class TestAuditLogMigration:
    """Test dat migratie 15 de juiste kolommen toevoegt."""

    def test_migration_15_exists(self) -> None:
        versions = [v for v, _ in MIGRATIONS]
        assert 15 in versions

    def test_migration_15_adds_columns(self) -> None:
        for version, statements in MIGRATIONS:
            if version == 15:
                sql_text = " ".join(statements)
                assert "session_id" in sql_text
                assert "agent_profile" in sql_text
                assert "connection_id" in sql_text
                assert "risk_level" in sql_text
                break

    @pytest.mark.asyncio()
    async def test_audit_log_with_new_columns(self, tmp_path: object) -> None:
        from pathlib import Path
        db = Database(Path(str(tmp_path)) / "test.db")
        await db.connect()

        # Insert met nieuwe kolommen
        await db.insert("audit_log", {
            "event_type": "test_event",
            "task_id": "task-123",
            "details": "{}",
            "session_id": "sess-456",
            "agent_profile": "guest",
            "connection_id": "discord-main",
            "risk_level": "high",
        })

        rows = await db.query("audit_log", where="event_type = ?", params=("test_event",))
        assert len(rows) == 1
        row = rows[0]
        assert row["session_id"] == "sess-456"
        assert row["agent_profile"] == "guest"
        assert row["connection_id"] == "discord-main"
        assert row["risk_level"] == "high"

        await db.close()

    @pytest.mark.asyncio()
    async def test_audit_log_query_by_risk(self, tmp_path: object) -> None:
        from pathlib import Path
        db = Database(Path(str(tmp_path)) / "test.db")
        await db.connect()

        # Insert meerdere events met verschillende risk levels
        for rl in ["low", "medium", "high", "critical"]:
            await db.insert("audit_log", {
                "event_type": f"test_{rl}",
                "risk_level": rl,
            })

        high_events = await db.query(
            "audit_log", where="risk_level = ?", params=("high",)
        )
        assert len(high_events) == 1

        critical_events = await db.query(
            "audit_log", where="risk_level IN (?, ?)", params=("high", "critical")
        )
        assert len(critical_events) == 2

        await db.close()
