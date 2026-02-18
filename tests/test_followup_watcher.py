"""Tests voor het follow-up tracking systeem (FollowUpWatcher)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from cortexbot.brain.followup_watcher import FollowUpWatcher
from cortexbot.config import Settings
from cortexbot.store.database import Database


# --- Helpers ---


async def _create_watcher(
    db: Database,
    settings: Settings,
    on_followup: AsyncMock | None = None,
    on_escalate: AsyncMock | None = None,
) -> FollowUpWatcher:
    return FollowUpWatcher(
        db=db,
        settings=settings,
        on_followup=on_followup or AsyncMock(),
        on_escalate=on_escalate or AsyncMock(),
    )


# --- Tests ---


async def test_register_followup(db: Database, settings: Settings):
    """Registreer een follow-up en verifieer dat het in de DB staat."""
    watcher = await _create_watcher(db, settings)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="channel-123",
        recipient="Test User",
        recipient_platform_id="12345",
        platform="discord",
        original_content="Heb je de factuur al verstuurd?",
    )

    assert fu_id
    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "awaiting_reply"
    assert row["follow_up_count"] == 0
    assert row["recipient"] == "Test User"
    assert row["platform"] == "discord"
    assert row["follow_up_after_hours"] == settings.followup_default_hours


async def test_register_with_custom_params(db: Database, settings: Settings):
    """Registreer met aangepaste follow-up parameters."""
    watcher = await _create_watcher(db, settings)

    fu_id = await watcher.register_followup(
        connection_id="whatsapp",
        reply_to="",
        recipient="Klant",
        recipient_platform_id="31612345678",
        platform="whatsapp",
        original_content="Offerte verstuurd",
        follow_up_after_hours=48.0,
        max_follow_ups=3,
        escalate_to_owner=True,
        follow_up_style="formal",
        custom_instruction="Vraag of de offerte ontvangen is",
    )

    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    row = rows[0]
    assert row["follow_up_after_hours"] == 48.0
    assert row["max_follow_ups"] == 3
    assert row["escalate_to_owner"] == 1
    assert row["follow_up_style"] == "formal"
    assert "offerte" in row["custom_instruction"].lower()


async def test_check_reply_marks_replied(db: Database, settings: Settings):
    """Een reply van de ontvanger sluit de follow-up."""
    watcher = await _create_watcher(db, settings)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="Test",
        recipient_platform_id="12345",
        platform="discord",
        original_content="test",
    )

    closed = await watcher.check_reply(
        sender_platform_id="12345",
        platform="discord",
    )

    assert closed == 1
    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    assert rows[0]["status"] == "replied"
    assert rows[0]["replied_at"] is not None


async def test_check_reply_no_match(db: Database, settings: Settings):
    """Reply van een andere gebruiker sluit de follow-up niet."""
    watcher = await _create_watcher(db, settings)

    await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="Test",
        recipient_platform_id="12345",
        platform="discord",
        original_content="test",
    )

    closed = await watcher.check_reply(
        sender_platform_id="99999",
        platform="discord",
    )
    assert closed == 0


async def test_check_reply_group_match(db: Database, settings: Settings):
    """In groepsgesprekken matcht op reply_to."""
    watcher = await _create_watcher(db, settings)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="channel-456",
        recipient="GroupUser",
        recipient_platform_id="12345",
        platform="discord",
        original_content="test groep",
    )

    # Verkeerde channel -> geen match
    closed = await watcher.check_reply("12345", "discord", reply_to="channel-789")
    assert closed == 0

    # Juiste channel -> match
    closed = await watcher.check_reply("12345", "discord", reply_to="channel-456")
    assert closed == 1


async def test_pulse_triggers_followup(db: Database, settings: Settings):
    """Pulse triggert follow-up callback als next_check_at verstreken is."""
    on_followup = AsyncMock()
    watcher = await _create_watcher(db, settings, on_followup=on_followup)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="ch-1",
        recipient="User",
        recipient_platform_id="111",
        platform="discord",
        original_content="Hoi, reactie verwacht",
        follow_up_after_hours=0.001,  # Bijna direct
    )

    # Wacht even zodat next_check_at verstreken is
    await asyncio.sleep(0.01)

    # Zet next_check_at handmatig in het verleden
    past = (datetime.now() - timedelta(hours=1)).isoformat()
    await db.execute(
        "UPDATE followups SET next_check_at = ? WHERE id = ?",
        (past, fu_id),
    )

    await watcher._pulse()

    on_followup.assert_called_once()
    call_kwargs = on_followup.call_args.kwargs
    assert call_kwargs["followup_id"] == fu_id
    assert call_kwargs["follow_up_count"] == 1
    assert call_kwargs["connection_id"] == "discord-main"

    # Verifieer dat de teller is bijgewerkt
    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    assert rows[0]["follow_up_count"] == 1
    assert rows[0]["status"] == "awaiting_reply"


async def test_pulse_expires_after_max(db: Database, settings: Settings):
    """Na max follow-ups wordt de follow-up expired (zonder escalatie)."""
    on_followup = AsyncMock()
    watcher = await _create_watcher(db, settings, on_followup=on_followup)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="User",
        recipient_platform_id="111",
        platform="discord",
        original_content="test",
        max_follow_ups=2,
        escalate_to_owner=False,
    )

    # Simuleer dat max al bereikt is
    await db.execute(
        "UPDATE followups SET follow_up_count = 2, next_check_at = ? WHERE id = ?",
        ((datetime.now() - timedelta(hours=1)).isoformat(), fu_id),
    )

    await watcher._pulse()

    on_followup.assert_not_called()
    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    assert rows[0]["status"] == "expired"


async def test_pulse_escalates_after_max(db: Database, settings: Settings):
    """Na max follow-ups met escalate_to_owner wordt er geescaleerd."""
    on_escalate = AsyncMock()
    watcher = await _create_watcher(db, settings, on_escalate=on_escalate)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="User",
        recipient_platform_id="111",
        platform="discord",
        original_content="Dringend verzoek",
        max_follow_ups=1,
        escalate_to_owner=True,
    )

    # Simuleer dat max al bereikt is
    await db.execute(
        "UPDATE followups SET follow_up_count = 1, next_check_at = ? WHERE id = ?",
        ((datetime.now() - timedelta(hours=1)).isoformat(), fu_id),
    )

    await watcher._pulse()

    on_escalate.assert_called_once()
    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    assert rows[0]["status"] == "escalated"


async def test_expire_old_followups(db: Database, settings: Settings):
    """Follow-ups ouder dan expire_after_days worden expired."""
    watcher = await _create_watcher(db, settings)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="OldUser",
        recipient_platform_id="222",
        platform="discord",
        original_content="heel oud bericht",
    )

    # Zet sent_at naar 30 dagen geleden
    old_date = (datetime.now() - timedelta(days=30)).isoformat()
    await db.execute(
        "UPDATE followups SET sent_at = ? WHERE id = ?",
        (old_date, fu_id),
    )

    await watcher._pulse()

    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    assert rows[0]["status"] == "expired"


async def test_loop_prevention_sending_status(db: Database, settings: Settings):
    """De 'sending' status voorkomt dat dezelfde follow-up dubbel getriggerd wordt."""
    on_followup = AsyncMock()
    watcher = await _create_watcher(db, settings, on_followup=on_followup)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="User",
        recipient_platform_id="333",
        platform="discord",
        original_content="test",
    )

    # Zet status handmatig naar 'sending' (alsof een andere pulse dit al pakte)
    past = (datetime.now() - timedelta(minutes=1)).isoformat()
    await db.execute(
        "UPDATE followups SET status = 'sending', next_check_at = ? WHERE id = ?",
        (past, fu_id),
    )

    await watcher._pulse()

    # Callback mag niet aangeroepen zijn (status was al sending en nog niet stuck)
    on_followup.assert_not_called()


async def test_reply_during_sending_marks_replied(db: Database, settings: Settings):
    """Een reply die binnenkomt tijdens 'sending' status wordt toch gematcht."""
    watcher = await _create_watcher(db, settings)

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="User",
        recipient_platform_id="444",
        platform="discord",
        original_content="test",
    )

    # Simuleer sending status
    await db.execute(
        "UPDATE followups SET status = 'sending' WHERE id = ?",
        (fu_id,),
    )

    # Reply komt binnen
    closed = await watcher.check_reply("444", "discord")
    assert closed == 1

    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    assert rows[0]["status"] == "replied"


async def test_get_active_followups(db: Database, settings: Settings):
    """get_active_followups retourneert alleen actieve items."""
    watcher = await _create_watcher(db, settings)

    await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="Active",
        recipient_platform_id="555",
        platform="discord",
        original_content="actief",
    )

    # Sluit een andere
    fu2 = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="Replied",
        recipient_platform_id="666",
        platform="discord",
        original_content="beantwoord",
    )
    await watcher.check_reply("666", "discord")

    active = await watcher.get_active_followups()
    assert len(active) == 1
    assert active[0]["recipient"] == "Active"


async def test_empty_sender_returns_zero(db: Database, settings: Settings):
    """check_reply met lege sender retourneert 0."""
    watcher = await _create_watcher(db, settings)
    assert await watcher.check_reply("", "discord") == 0
    assert await watcher.check_reply("123", "") == 0


async def test_content_truncated_for_privacy(db: Database, settings: Settings):
    """Originele content wordt afgekapt op 500 tekens."""
    watcher = await _create_watcher(db, settings)
    long_content = "x" * 1000

    fu_id = await watcher.register_followup(
        connection_id="discord-main",
        reply_to="",
        recipient="User",
        recipient_platform_id="777",
        platform="discord",
        original_content=long_content,
    )

    rows = await db.query("followups", where="id = ?", params=(fu_id,))
    assert len(rows[0]["original_content"]) == 500
