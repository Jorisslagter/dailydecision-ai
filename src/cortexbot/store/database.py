"""SQLite opslag met aiosqlite, WAL mode en generieke CRUD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import aiosqlite
from loguru import logger

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    layer TEXT NOT NULL CHECK(layer IN ('short_term', 'long_term')),
    importance REAL DEFAULT 0.5,
    access_count INTEGER DEFAULT 0,
    created_at TEXT DEFAULT (datetime('now')),
    last_accessed TEXT DEFAULT (datetime('now')),
    expires_at TEXT,
    metadata TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS cycles (
    id TEXT PRIMARY KEY,
    task_description TEXT,
    strategy TEXT,
    tier TEXT,
    risk_level TEXT,
    tokens_used INTEGER DEFAULT 0,
    iterations INTEGER DEFAULT 0,
    success INTEGER DEFAULT 0,
    started_at TEXT DEFAULT (datetime('now')),
    duration_ms INTEGER
);

CREATE TABLE IF NOT EXISTS strategies (
    name TEXT PRIMARY KEY,
    weight REAL DEFAULT 1.0,
    total_uses INTEGER DEFAULT 0,
    total_successes INTEGER DEFAULT 0,
    ema_score REAL DEFAULT 0.5,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT DEFAULT (datetime('now')),
    event_type TEXT NOT NULL,
    task_id TEXT,
    details TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS budget_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    tier TEXT NOT NULL,
    tokens_used INTEGER NOT NULL,
    timestamp TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    started_at TEXT DEFAULT (datetime('now')),
    last_active TEXT DEFAULT (datetime('now')),
    metadata TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);
"""

# Migraties: lijst van (versie, SQL statements)
MIGRATIONS: list[tuple[int, list[str]]] = [
    (1, [
        "ALTER TABLE sessions ADD COLUMN source TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE sessions ADD COLUMN user_id TEXT DEFAULT NULL",
        "ALTER TABLE sessions ADD COLUMN message_count INTEGER DEFAULT 0",
        "ALTER TABLE sessions ADD COLUMN token_count INTEGER DEFAULT 0",
        "ALTER TABLE sessions ADD COLUMN compaction_count INTEGER DEFAULT 0",
        "ALTER TABLE sessions ADD COLUMN status TEXT DEFAULT 'active'",
        """CREATE TABLE IF NOT EXISTS conversation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'tool', 'summary')),
            content TEXT NOT NULL,
            tool_calls TEXT,
            tool_call_id TEXT,
            token_count INTEGER DEFAULT 0,
            is_compacted INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )""",
        "CREATE INDEX IF NOT EXISTS idx_ch_session ON conversation_history(session_id, is_compacted, created_at)",
        """CREATE TABLE IF NOT EXISTS compaction_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            summary TEXT NOT NULL,
            messages_compacted INTEGER NOT NULL,
            tokens_before INTEGER DEFAULT 0,
            tokens_after INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )""",
    ]),
    (2, [
        """CREATE TABLE IF NOT EXISTS insights (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general',
            source_task_id TEXT,
            importance REAL DEFAULT 0.5,
            access_count INTEGER DEFAULT 0,
            applied_count INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now')),
            last_accessed TEXT DEFAULT (datetime('now')),
            metadata TEXT DEFAULT '{}'
        )""",
        "CREATE INDEX IF NOT EXISTS idx_insights_category ON insights(category, importance DESC)",
        """CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT NOT NULL,
            session_id TEXT,
            rating INTEGER CHECK(rating BETWEEN -1 AND 1),
            comment TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )""",
        "CREATE INDEX IF NOT EXISTS idx_feedback_task ON feedback(task_id)",
    ]),
    (3, [
        """CREATE TABLE IF NOT EXISTS restart_context (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            reason TEXT DEFAULT '',
            summary TEXT NOT NULL,
            source TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now')),
            consumed INTEGER DEFAULT 0
        )""",
    ]),
    (4, [
        """CREATE TABLE IF NOT EXISTS session_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            summary_type TEXT NOT NULL CHECK(summary_type IN ('final', 'reset')),
            summary TEXT NOT NULL,
            reason TEXT DEFAULT '',
            messages_included INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )""",
    ]),
    (5, [
        """CREATE TABLE IF NOT EXISTS purpose_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            purpose_id TEXT NOT NULL,
            triggered_at TEXT DEFAULT (datetime('now')),
            completed_at TEXT,
            success INTEGER DEFAULT 0,
            tokens_used INTEGER DEFAULT 0,
            task_id TEXT,
            response_preview TEXT DEFAULT ''
        )""",
        "CREATE INDEX IF NOT EXISTS idx_purpose_runs_id ON purpose_runs(purpose_id, triggered_at DESC)",
        """CREATE TABLE IF NOT EXISTS purpose_state (
            purpose_id TEXT PRIMARY KEY,
            status TEXT NOT NULL DEFAULT 'active',
            last_run_at TEXT,
            runs_today INTEGER DEFAULT 0,
            runs_today_date TEXT,
            total_runs INTEGER DEFAULT 0,
            total_successes INTEGER DEFAULT 0,
            tokens_used_today INTEGER DEFAULT 0,
            is_running INTEGER DEFAULT 0
        )""",
    ]),
    (6, [
        """CREATE TABLE IF NOT EXISTS contacts (
            id TEXT PRIMARY KEY,
            platform_id TEXT NOT NULL,
            platform TEXT NOT NULL CHECK(platform IN ('discord', 'cli')),
            display_name TEXT NOT NULL,
            agent_profile TEXT NOT NULL,
            notes TEXT DEFAULT '',
            added_by TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now')),
            updated_at TEXT DEFAULT (datetime('now')),
            UNIQUE(platform_id, platform)
        )""",
        "CREATE INDEX IF NOT EXISTS idx_contacts_platform ON contacts(platform_id, platform)",
        "CREATE INDEX IF NOT EXISTS idx_contacts_name ON contacts(display_name)",
    ]),
    (7, [
        """CREATE TABLE IF NOT EXISTS error_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT DEFAULT (datetime('now')),
            subsystem TEXT NOT NULL,
            error_type TEXT NOT NULL,
            message TEXT NOT NULL,
            task_id TEXT DEFAULT '',
            context TEXT DEFAULT '{}',
            stack_trace TEXT DEFAULT '',
            resolved INTEGER DEFAULT 0,
            insight_id TEXT DEFAULT '',
            occurrence_count INTEGER DEFAULT 1
        )""",
        "CREATE INDEX IF NOT EXISTS idx_error_subsystem_ts ON error_log(subsystem, timestamp DESC)",
        "CREATE INDEX IF NOT EXISTS idx_error_type_sub ON error_log(error_type, subsystem)",
    ]),
    (8, [
        "ALTER TABLE budget_log ADD COLUMN cost_usd REAL DEFAULT 0.0",
    ]),
    (9, [
        "ALTER TABLE insights ADD COLUMN embedding BLOB DEFAULT NULL",
    ]),
    (10, [
        # Verwijder de hardcoded CHECK constraint op platform -- nieuwe adapters moeten
        # vrij toegevoegd kunnen worden zonder migratie.
        # SQLite kan geen constraint droppen, dus we rebuilden de tabel.
        """CREATE TABLE contacts_new (
            id TEXT PRIMARY KEY,
            platform_id TEXT NOT NULL,
            platform TEXT NOT NULL,
            display_name TEXT NOT NULL,
            agent_profile TEXT NOT NULL,
            notes TEXT DEFAULT '',
            added_by TEXT DEFAULT '',
            created_at TEXT DEFAULT (datetime('now')),
            updated_at TEXT DEFAULT (datetime('now')),
            UNIQUE(platform_id, platform)
        )""",
        "INSERT INTO contacts_new SELECT * FROM contacts",
        "DROP TABLE contacts",
        "ALTER TABLE contacts_new RENAME TO contacts",
        "CREATE INDEX IF NOT EXISTS idx_contacts_platform ON contacts(platform_id, platform)",
    ]),
    (11, [
        # Memos tabel voor intake receptionist systeem
        """CREATE TABLE IF NOT EXISTS memos (
            id TEXT PRIMARY KEY,
            contact_id TEXT,
            sender_platform_id TEXT NOT NULL,
            sender_platform TEXT NOT NULL,
            sender_name TEXT NOT NULL,
            subject TEXT NOT NULL,
            body TEXT NOT NULL,
            urgency TEXT DEFAULT 'normal' CHECK(urgency IN ('low', 'normal', 'high', 'urgent')),
            status TEXT DEFAULT 'notified' CHECK(status IN ('notified', 'seen', 'snoozed', 'acted', 'expired')),
            source_channel TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now')),
            notified_at TEXT DEFAULT (datetime('now')),
            seen_at TEXT,
            snoozed_until TEXT,
            acted_at TEXT,
            reminder_count INTEGER DEFAULT 0,
            metadata TEXT DEFAULT '{}'
        )""",
        "CREATE INDEX IF NOT EXISTS idx_memos_status ON memos(status, created_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_memos_contact ON memos(contact_id)",
        # Contact verificatie velden (DOB wordt gehasht opgeslagen)
        "ALTER TABLE contacts ADD COLUMN dob_hash TEXT DEFAULT NULL",
        "ALTER TABLE contacts ADD COLUMN dob_salt TEXT DEFAULT NULL",
        "ALTER TABLE contacts ADD COLUMN verified INTEGER DEFAULT 0",
        "ALTER TABLE contacts ADD COLUMN last_verified_at TEXT DEFAULT NULL",
    ]),
    (12, [
        # Fix opgeblazen token_count: herbereken op basis van content lengte / 4
        """UPDATE conversation_history
           SET token_count = MAX(1, LENGTH(content) / 4)
           WHERE role = 'assistant'
             AND token_count > LENGTH(content) / 2""",
    ]),
]


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA busy_timeout=5000")
        await self._db.executescript(SCHEMA_DDL)
        await self._db.commit()
        await self._run_migrations()

    async def _run_migrations(self) -> None:
        """Voer migraties uit op basis van schema_version tabel."""
        cursor = await self.db.execute(
            "SELECT COALESCE(MAX(version), 0) FROM schema_version"
        )
        row = await cursor.fetchone()
        current_version = row[0] if row else 0

        for version, statements in MIGRATIONS:
            if version <= current_version:
                continue
            logger.info("Database migratie v{} uitvoeren...", version)
            for sql in statements:
                try:
                    await self.db.execute(sql)
                except Exception as e:
                    # ALTER TABLE ADD COLUMN faalt als kolom al bestaat
                    if "duplicate column" in str(e).lower():
                        continue
                    raise
            await self.db.execute(
                "INSERT INTO schema_version (version) VALUES (?)", (version,)
            )
            await self.db.commit()
            logger.info("Database migratie v{} voltooid", version)

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if not self._db:
            raise RuntimeError("Database niet verbonden. Roep connect() aan.")
        return self._db

    async def insert(self, table: str, data: dict[str, Any]) -> None:
        cols = ", ".join(data.keys())
        placeholders = ", ".join("?" for _ in data)
        values = [
            json.dumps(v) if isinstance(v, dict) else v for v in data.values()
        ]
        await self.db.execute(
            f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({placeholders})",
            values,
        )
        await self.db.commit()

    async def query(
        self,
        table: str,
        where: str = "",
        params: tuple = (),
        order_by: str = "",
        limit: int = 0,
    ) -> list[dict[str, Any]]:
        sql = f"SELECT * FROM {table}"
        if where:
            sql += f" WHERE {where}"
        if order_by:
            sql += f" ORDER BY {order_by}"
        if limit:
            sql += f" LIMIT {limit}"
        cursor = await self.db.execute(sql, params)
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def execute(self, sql: str, params: tuple = ()) -> None:
        await self.db.execute(sql, params)
        await self.db.commit()

    async def fetch_one(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        cursor = await self.db.execute(sql, params)
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def count(self, table: str, where: str = "", params: tuple = ()) -> int:
        sql = f"SELECT COUNT(*) as cnt FROM {table}"
        if where:
            sql += f" WHERE {where}"
        cursor = await self.db.execute(sql, params)
        row = await cursor.fetchone()
        return row[0] if row else 0
