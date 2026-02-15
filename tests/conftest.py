"""Gedeelde test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from cortexbot.config import Settings
from cortexbot.store.database import Database


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings met temp database en workspace."""
    identity_dir = tmp_path / "identity"
    identity_dir.mkdir()
    # Maak default identity aan zodat bootstrap niet triggert in normale tests
    (identity_dir / "soul.md").write_text("Ik ben een test-AI.")
    (identity_dir / "personality.md").write_text("Ik ben behulpzaam en bondig.")
    return Settings(
        openrouter_api_key="sk-or-test-key-12345",
        db_path=tmp_path / "test.db",
        workspace_dir=tmp_path / "workspace",
        identity_dir=identity_dir,
        log_dir=tmp_path / "logs",
        daily_token_budget=10_000,
        max_tokens_per_task=5_000,
        max_iterations=5,
        response_evaluation_enabled=False,
    )


@pytest.fixture
async def db(settings: Settings) -> Database:
    """Geinitialiseerde test database."""
    database = Database(settings.db_path)
    await database.connect()
    yield database
    await database.close()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Tijdelijke workspace directory."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws
