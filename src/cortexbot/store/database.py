"""SQLite opslag met aiosqlite, WAL mode, generieke CRUD en backup/rollback."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import aiosqlite
from loguru import logger

# Backup configuratie
_BACKUP_DIR_NAME = "backups"
_MAX_BACKUPS = 7  # Bewaar max 7 backups (1 week bij dagelijkse backups)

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
    (13, [
        # Embedding kolom op memories tabel voor semantic search
        "ALTER TABLE memories ADD COLUMN embedding BLOB DEFAULT NULL",
    ]),
    (14, [
        """CREATE TABLE IF NOT EXISTS healing_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT NOT NULL,
            severity TEXT NOT NULL,
            trigger_reason TEXT NOT NULL,
            healing_response TEXT DEFAULT '',
            success INTEGER DEFAULT 0,
            tokens_used INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now'))
        )""",
        "CREATE INDEX IF NOT EXISTS idx_healing_task ON healing_log(task_id, created_at DESC)",
    ]),
    (15, [
        # Uitbreiding audit_log met security-relevante kolommen
        "ALTER TABLE audit_log ADD COLUMN session_id TEXT DEFAULT ''",
        "ALTER TABLE audit_log ADD COLUMN agent_profile TEXT DEFAULT ''",
        "ALTER TABLE audit_log ADD COLUMN connection_id TEXT DEFAULT ''",
        "ALTER TABLE audit_log ADD COLUMN risk_level TEXT DEFAULT ''",
        "CREATE INDEX IF NOT EXISTS idx_audit_risk ON audit_log(risk_level, timestamp DESC)",
        "CREATE INDEX IF NOT EXISTS idx_audit_agent ON audit_log(agent_profile, timestamp DESC)",
        "CREATE INDEX IF NOT EXISTS idx_audit_event ON audit_log(event_type, timestamp DESC)",
    ]),
    (16, [
        # Hormonaal systeem: huidige staat + historie
        """CREATE TABLE IF NOT EXISTS hormonal_state (
            hormone TEXT PRIMARY KEY,
            level REAL NOT NULL,
            baseline REAL NOT NULL,
            decay_rate REAL NOT NULL,
            last_updated TEXT DEFAULT (datetime('now'))
        )""",
        """CREATE TABLE IF NOT EXISTS hormonal_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT,
            session_id TEXT,
            dopamine REAL,
            serotonine REAL,
            noradrenaline REAL,
            cortisol REAL,
            oxytocine REAL,
            mood TEXT,
            event TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )""",
        "CREATE INDEX IF NOT EXISTS idx_hormonal_hist ON hormonal_history(created_at DESC)",
    ]),
    (17, [
        # Endorfine als 6e hormoon
        "ALTER TABLE hormonal_history ADD COLUMN endorfine REAL DEFAULT 0.15",
    ]),
    (18, [
        # CBS Flows: stateful multi-turn behavioral flows
        """CREATE TABLE IF NOT EXISTS cbs_flow_instances (
            instance_id TEXT PRIMARY KEY,
            flow_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            current_step_id TEXT NOT NULL,
            variables TEXT DEFAULT '{}',
            step_turns INTEGER DEFAULT 0,
            total_turns INTEGER DEFAULT 0,
            started_at TEXT DEFAULT (datetime('now')),
            last_active TEXT DEFAULT (datetime('now')),
            status TEXT DEFAULT 'active',
            step_history TEXT DEFAULT '[]',
            fallback_counts TEXT DEFAULT '{}'
        )""",
        "CREATE INDEX IF NOT EXISTS idx_cbs_session ON cbs_flow_instances(session_id, status)",
    ]),
    (19, [
        # Follow-up tracking systeem ("Vinger aan de Pols")
        """CREATE TABLE IF NOT EXISTS followups (
            id TEXT PRIMARY KEY,
            connection_id TEXT NOT NULL,
            reply_to TEXT NOT NULL,
            recipient TEXT DEFAULT '',
            recipient_platform_id TEXT DEFAULT '',
            platform TEXT NOT NULL,
            original_content TEXT NOT NULL,
            original_task_id TEXT DEFAULT '',
            follow_up_after_hours REAL NOT NULL DEFAULT 24.0,
            max_follow_ups INTEGER NOT NULL DEFAULT 2,
            escalate_to_owner INTEGER DEFAULT 0,
            follow_up_style TEXT DEFAULT 'friendly',
            custom_instruction TEXT DEFAULT '',
            status TEXT DEFAULT 'awaiting_reply',
            follow_up_count INTEGER DEFAULT 0,
            sent_at TEXT DEFAULT (datetime('now')),
            next_check_at TEXT NOT NULL,
            last_follow_up_at TEXT,
            replied_at TEXT,
            session_id TEXT DEFAULT '',
            metadata TEXT DEFAULT '{}'
        )""",
        "CREATE INDEX IF NOT EXISTS idx_followups_status ON followups(status, next_check_at)",
        "CREATE INDEX IF NOT EXISTS idx_followups_recipient ON followups(recipient_platform_id, platform)",
    ]),
    (20, [
        # Insight promotie naar CBS permanent rules
        "ALTER TABLE insights ADD COLUMN promoted_to_cbs TEXT DEFAULT NULL",
        """CREATE TABLE IF NOT EXISTS insight_promotions (
            id TEXT PRIMARY KEY,
            insight_id TEXT NOT NULL,
            insight_content TEXT NOT NULL,
            cbs_rule_id TEXT NOT NULL,
            cbs_file_path TEXT NOT NULL,
            promoted_at TEXT DEFAULT (datetime('now')),
            applied_count_at_promotion INTEGER DEFAULT 0,
            importance_at_promotion REAL DEFAULT 0.0
        )""",
        """CREATE TABLE IF NOT EXISTS system_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT DEFAULT (datetime('now'))
        )""",
    ]),
    (21, [
        """CREATE TABLE IF NOT EXISTS known_failures (
            pattern TEXT PRIMARY KEY,
            error_summary TEXT NOT NULL,
            failure_count INTEGER DEFAULT 1,
            last_failed TEXT DEFAULT (datetime('now'))
        )""",
    ]),
    (22, [
        "ALTER TABLE conversation_history ADD COLUMN embedding BLOB DEFAULT NULL",
        "CREATE INDEX IF NOT EXISTS idx_ch_embedding ON conversation_history(id DESC, role, session_id) WHERE embedding IS NOT NULL",
    ]),
    (23, [
        # CRM relaties: contacten kunnen relaties hebben met andere contacten
        # Bijv. "Leverancier van Joris" of "Partner van Joris"
        "ALTER TABLE contacts ADD COLUMN related_to_contact_id TEXT DEFAULT NULL",
        "ALTER TABLE contacts ADD COLUMN relation_type TEXT DEFAULT NULL",
        "ALTER TABLE contacts ADD COLUMN relation_context TEXT DEFAULT NULL",
        "CREATE INDEX IF NOT EXISTS idx_contacts_related ON contacts(related_to_contact_id)",
    ]),
    (24, [
        "ALTER TABLE budget_log ADD COLUMN model TEXT DEFAULT ''",
    ]),
]


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None
        self._closing: bool = False

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA busy_timeout=10000")
        await self._db.executescript(SCHEMA_DDL)
        await self._db.commit()
        await self._run_migrations()

    async def _run_migrations(self) -> None:
        """Voer migraties uit op basis van schema_version tabel.

        Maakt automatisch een backup voor de eerste migratie zodat
        rollback mogelijk is bij fouten.
        """
        cursor = await self.db.execute(
            "SELECT COALESCE(MAX(version), 0) FROM schema_version"
        )
        row = await cursor.fetchone()
        current_version = row[0] if row else 0

        pending = [(v, s) for v, s in MIGRATIONS if v > current_version]
        if not pending:
            return

        # Backup voor migraties (synchroon, database is al open)
        backup_path = await self._pre_migration_backup(current_version)
        if backup_path:
            logger.info("Pre-migratie backup: {}", backup_path)

        for version, statements in pending:
            logger.info("Database migratie v{} uitvoeren...", version)
            try:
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
            except Exception as e:
                logger.error("Migratie v{} mislukt: {}", version, e)
                logger.error(
                    "Database is mogelijk inconsistent. "
                    "Herstel vanuit backup: {}",
                    backup_path or "(geen backup beschikbaar)",
                )
                raise

    async def close(self) -> None:
        self._closing = True
        if self._db:
            await self._db.close()
            self._db = None

    @property
    def is_available(self) -> bool:
        """Check of de database beschikbaar is voor schrijfoperaties."""
        return self._db is not None and not getattr(self, "_closing", False)

    @property
    def db(self) -> aiosqlite.Connection:
        if not self._db:
            raise RuntimeError("Database niet verbonden. Roep connect() aan.")
        return self._db

    async def insert(self, table: str, data: dict[str, Any]) -> None:
        if not self.is_available:
            logger.debug("DB insert overgeslagen (shutdown): {}", table)
            return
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

    async def execute_raw(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        """Voer een willekeurige SQL query uit en retourneer alle rijen als dictionaries."""
        cursor = await self.db.execute(sql, params)
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def count(self, table: str, where: str = "", params: tuple = ()) -> int:
        sql = f"SELECT COUNT(*) as cnt FROM {table}"
        if where:
            sql += f" WHERE {where}"
        cursor = await self.db.execute(sql, params)
        row = await cursor.fetchone()
        return row[0] if row else 0

    # --- Backup & Restore ---

    async def backup(self, label: str = "") -> Path | None:
        """Maak een consistente backup van de database via VACUUM INTO.

        Retourneert het pad naar de backup, of None bij fouten.
        """
        backup_dir = self.db_path.parent / _BACKUP_DIR_NAME
        backup_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{label}" if label else ""
        backup_path = backup_dir / f"cortexbot_{timestamp}{suffix}.db"

        try:
            await self.db.execute(f"VACUUM INTO '{backup_path}'")
            logger.info("Database backup gemaakt: {}", backup_path)
            self._cleanup_old_backups(backup_dir)
            return backup_path
        except Exception as e:
            logger.error("Database backup mislukt: {}", e)
            return None

    async def _pre_migration_backup(self, current_version: int) -> Path | None:
        """Maak een backup voor migraties."""
        return await self.backup(label=f"pre_migrate_v{current_version}")

    @staticmethod
    def _cleanup_old_backups(backup_dir: Path) -> None:
        """Verwijder oude backups, bewaar de nieuwste _MAX_BACKUPS."""
        backups = sorted(
            backup_dir.glob("cortexbot_*.db"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in backups[_MAX_BACKUPS:]:
            try:
                old.unlink()
                logger.debug("Oude backup verwijderd: {}", old.name)
            except OSError:
                pass

    async def restore_from_backup(self, backup_path: Path) -> bool:
        """Herstel de database vanuit een backup.

        Sluit de huidige verbinding, vervangt het db bestand, en heropent.
        """
        if not backup_path.exists():
            logger.error("Backup bestand bestaat niet: {}", backup_path)
            return False

        try:
            await self.close()
            # Verplaats huidige db als .old
            old_path = self.db_path.with_suffix(".db.old")
            if self.db_path.exists():
                shutil.move(str(self.db_path), str(old_path))
            # Kopieer backup
            shutil.copy2(str(backup_path), str(self.db_path))
            # Verwijder WAL/SHM bestanden (horen bij de oude db)
            for ext in (".db-wal", ".db-shm"):
                wal_path = self.db_path.parent / (self.db_path.stem + ext)
                if wal_path.exists():
                    wal_path.unlink()
            # Heropen
            await self.connect()
            # Verwijder .old na succesvolle restore
            if old_path.exists():
                old_path.unlink()
            logger.info("Database hersteld vanuit: {}", backup_path)
            return True
        except Exception as e:
            logger.error("Database restore mislukt: {}", e)
            return False

    # --- System Settings ---

    async def get_setting(self, key: str) -> str | None:
        """Haal een system setting op, of None als niet gevonden."""
        row = await self.fetch_one(
            "SELECT value FROM system_settings WHERE key = ?", (key,)
        )
        return row["value"] if row else None

    async def set_setting(self, key: str, value: str) -> None:
        """Zet een system setting (insert or replace)."""
        await self.db.execute(
            "INSERT OR REPLACE INTO system_settings (key, value, updated_at) "
            "VALUES (?, ?, datetime('now'))",
            (key, value),
        )
        await self.db.commit()

    # --- Session/Memory Cleanup ---

    async def cleanup_old_sessions(self, max_age_days: int = 30) -> int:
        """Verwijder inactieve sessies ouder dan max_age_days.

        Verwijdert ook bijbehorende conversation_history en summaries.
        """
        cutoff = datetime.now().replace(hour=0, minute=0, second=0)
        from datetime import timedelta
        cutoff = (cutoff - timedelta(days=max_age_days)).isoformat()

        # Zoek oude sessies
        cursor = await self.db.execute(
            "SELECT id FROM sessions WHERE last_active < ? AND status != 'active'",
            (cutoff,),
        )
        rows = await cursor.fetchall()
        if not rows:
            return 0

        session_ids = [r[0] for r in rows]
        placeholders = ",".join("?" for _ in session_ids)

        # Verwijder gerelateerde data
        await self.db.execute(
            f"DELETE FROM conversation_history WHERE session_id IN ({placeholders})",
            tuple(session_ids),
        )
        await self.db.execute(
            f"DELETE FROM compaction_summaries WHERE session_id IN ({placeholders})",
            tuple(session_ids),
        )
        await self.db.execute(
            f"DELETE FROM session_summaries WHERE session_id IN ({placeholders})",
            tuple(session_ids),
        )
        await self.db.execute(
            f"DELETE FROM sessions WHERE id IN ({placeholders})",
            tuple(session_ids),
        )
        await self.db.commit()

        logger.info("{} oude sessies opgeruimd (ouder dan {} dagen)", len(session_ids), max_age_days)
        return len(session_ids)
