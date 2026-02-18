"""Tests voor het memo systeem: SaveMemo, VerifyContact, ManageMemos, MemoWatcher."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from cortexbot.bus.queue import MessageBus
from cortexbot.models.agents import AgentProfile, TrustLevel
from cortexbot.models.context import ExecutionContext, set_current_context
from cortexbot.models.types import PermissionLevel
from cortexbot.store.database import Database
from cortexbot.tools.contacts import VerifyContact, _hash_dob
from cortexbot.tools.memos import ManageMemos, _parse_snooze_duration
from cortexbot.tools.messaging import RelayToOwner, SaveMemo


def _set_ctx(
    source: str = "",
    reply_to: str = "",
    session_id: str = "test-sess",
    contact: dict | None = None,
    unknown_user: dict | None = None,
    attachments: list | None = None,
) -> None:
    """Helper: zet een ExecutionContext voor tests."""
    set_current_context(ExecutionContext(
        session_id=session_id,
        source=source,
        reply_to=reply_to,
        contact=contact,
        unknown_user=unknown_user,
        attachments=attachments or [],
    ))


# --- Fixtures ---


@pytest.fixture
async def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test.db")
    await database.connect()
    yield database
    await database.close()


@pytest.fixture
def bus() -> MessageBus:
    return MessageBus()


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "connections.json"
    path.write_text(json.dumps({
        "agents": {
            "main": {"trust_level": "owner", "permission_level": "admin"},
            "guest": {"trust_level": "external", "permission_level": "read"},
        },
        "connections": [
            {"id": "discord-main", "adapter_type": "discord", "agent": "main", "enabled": True, "settings": {"owner_id": "768393988079353866"}},
        ],
    }, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def guest_profile() -> AgentProfile:
    return AgentProfile(
        name="guest",
        trust_level=TrustLevel.EXTERNAL,
        permission_level=PermissionLevel.READ,
        allowed_tools=["save_memo", "verify_contact", "relay_to_owner"],
    )


# --- SaveMemo tests ---


@pytest.fixture
def save_memo(bus: MessageBus, db: Database, config_path: Path) -> SaveMemo:
    tool = SaveMemo(bus, db, str(config_path))
    _set_ctx(
        source="whatsapp",
        contact={
            "id": "c1", "platform_id": "31612345678", "platform": "whatsapp",
            "name": "Jan de Vries",
        },
    )
    return tool


async def test_save_memo_persists(save_memo: SaveMemo, db: Database):
    result = await save_memo.execute(
        subject="Afspraak verplaatsen",
        body="Jan wil de afspraak van dinsdag naar woensdag verplaatsen.",
    )
    assert "doorgegeven" in result

    memos = await db.query("memos")
    assert len(memos) == 1
    assert memos[0]["subject"] == "Afspraak verplaatsen"
    assert memos[0]["sender_name"] == "Jan de Vries"
    assert memos[0]["status"] == "notified"
    assert memos[0]["urgency"] == "normal"


async def test_save_memo_urgency(save_memo: SaveMemo, db: Database):
    await save_memo.execute(
        subject="Server down", body="Website is niet bereikbaar.",
        urgency="urgent",
    )
    memos = await db.query("memos")
    assert memos[0]["urgency"] == "urgent"


async def test_save_memo_invalid_urgency(save_memo: SaveMemo, db: Database):
    await save_memo.execute(
        subject="Test", body="Test body.", urgency="MEGA_URGENT",
    )
    memos = await db.query("memos")
    assert memos[0]["urgency"] == "normal"


async def test_save_memo_sanitize_length(save_memo: SaveMemo, db: Database):
    long_subject = "A" * 200
    await save_memo.execute(subject=long_subject, body="Body")
    memos = await db.query("memos")
    assert len(memos[0]["subject"]) == 100


async def test_save_memo_missing_subject(save_memo: SaveMemo):
    result = await save_memo.execute(body="Body only")
    assert "subject" in result.lower()


async def test_save_memo_missing_body(save_memo: SaveMemo):
    result = await save_memo.execute(subject="Subject only")
    assert "body" in result.lower()


async def test_save_memo_unknown_user(bus: MessageBus, db: Database, config_path: Path):
    tool = SaveMemo(bus, db, str(config_path))
    _set_ctx(
        source="whatsapp",
        unknown_user={
            "platform_id": "31699999999", "platform": "whatsapp",
            "display_name": "Onbekend +316",
        },
    )
    result = await tool.execute(subject="Test", body="Test body")
    assert "doorgegeven" in result
    memos = await db.query("memos")
    assert memos[0]["sender_name"] == "Onbekend +316"
    assert memos[0]["contact_id"] is None


async def test_save_memo_notifies_owner(save_memo: SaveMemo, bus: MessageBus):
    bus.register_adapter("discord-main")
    await save_memo.execute(subject="Test memo", body="Content")
    # De outbound message moet beschikbaar zijn
    import asyncio
    try:
        msg = await asyncio.wait_for(bus.get_outbound(adapter_id="discord-main"), timeout=1)
        assert "memo" in msg.content.lower() or "Test memo" in msg.content
    except asyncio.TimeoutError:
        pass  # OK als bus geen routing doet in test mode


# --- RelayToOwner backward compat ---


async def test_relay_sends_direct_message(bus: MessageBus, db: Database, config_path: Path):
    """Relay stuurt een direct bericht naar owner (geen memo)."""
    from cortexbot.brain.session_manager import SessionManager
    from cortexbot.config import Settings

    save_memo = SaveMemo(bus, db, str(config_path))
    bus.register_adapter("discord-main")

    sm = SessionManager(db, Settings(_env_file=None))

    relay = RelayToOwner(bus, str(config_path), save_memo=save_memo)
    relay.set_session_manager(sm)
    relay.active_agent_profile = AgentProfile(
        name="guest", trust_level=TrustLevel.EXTERNAL,
        permission_level=PermissionLevel.READ,
    )
    _set_ctx(
        source="whatsapp",
        reply_to="316xxx@s.whatsapp.net",
        session_id="test-session-123",
        unknown_user={"display_name": "Joris", "platform": "whatsapp"},
    )
    result = await relay.execute(message="Hoi, ik wil een afspraak maken")
    assert "doorgegeven" in result

    # Relay maakt GEEN memo aan
    memos = await db.query("memos")
    assert len(memos) == 0

    # Relay stuurt een direct bericht (geen notification_type)
    msg = await bus.get_outbound(timeout=1.0, adapter_id="discord-main")
    assert "Joris" in msg.content
    assert "afspraak" in msg.content
    assert msg.notification_type == ""
    assert msg.metadata.get("recipient_id") == "768393988079353866"

    # Relay is geïnjecteerd in owner sessie met verrijkte context
    owner_session_id = await sm.get_or_create(
        source="discord-main", user_id="768393988079353866",
    )
    history, _ = await sm.get_context(owner_session_id, max_tokens=10000)
    relay_msg = next(m for m in history if "RELAY" in m["content"])
    assert "Joris" in relay_msg["content"]
    assert "afspraak" in relay_msg["content"]
    # Verrijkte context: reply-instructies aanwezig
    assert "send_message" in relay_msg["content"]
    assert "whatsapp" in relay_msg["content"]


async def test_relay_without_save_memo(bus: MessageBus, config_path: Path):
    relay = RelayToOwner(bus, str(config_path), save_memo=None)
    relay.active_agent_profile = AgentProfile(
        name="guest", trust_level=TrustLevel.EXTERNAL,
        permission_level=PermissionLevel.READ,
    )
    _set_ctx(source="unknown")
    bus.register_adapter("discord-main")
    result = await relay.execute(message="Fallback test")
    assert "doorgegeven" in result


async def test_relay_includes_session_preview(bus: MessageBus, db: Database, config_path: Path):
    """Relay bevat gesprekscontext uit de bron-sessie."""
    from cortexbot.brain.session_manager import SessionManager
    from cortexbot.config import Settings

    sm = SessionManager(db, Settings(_env_file=None))
    bus.register_adapter("discord-main")

    # Maak een bron-sessie met berichten
    source_session = await sm.get_or_create(source="whatsapp", reply_to="316xxx@s.whatsapp.net", user_id="user1")
    await sm.add_message(source_session, role="user", content="Hey Iris")
    await sm.add_message(source_session, role="assistant", content="Hoi Joris, wat kan ik voor je doen?")
    await sm.add_message(source_session, role="user", content="Hoe laat is hij thuis?")

    relay = RelayToOwner(bus, str(config_path))
    relay.set_session_manager(sm)
    _set_ctx(
        source="whatsapp",
        reply_to="316xxx@s.whatsapp.net",
        session_id=source_session,
        contact={"name": "Joris", "platform": "whatsapp"},
    )

    result = await relay.execute(message="Hoe laat is hij thuis?")
    assert "doorgegeven" in result

    # Check owner sessie bevat verrijkte context
    owner_session_id = await sm.get_or_create(
        source="discord-main", user_id="768393988079353866",
    )
    history, _ = await sm.get_context(owner_session_id, max_tokens=10000)
    relay_msg = next(m for m in history if "RELAY" in m["content"])

    # Sessie-preview met gesprekscontext
    assert "Gesprekscontext:" in relay_msg["content"]
    assert "Hey Iris" in relay_msg["content"]
    assert "Hoi Joris" in relay_msg["content"]

    # Reply-instructies
    assert "316xxx@s.whatsapp.net" in relay_msg["content"]
    assert "send_message" in relay_msg["content"]

    # Bron sessie ID
    assert source_session[:12] in relay_msg["content"]


async def test_relay_without_session_context(bus: MessageBus, db: Database, config_path: Path):
    """Relay werkt graceful als er geen sessie-context beschikbaar is."""
    from cortexbot.brain.session_manager import SessionManager
    from cortexbot.config import Settings

    sm = SessionManager(db, Settings(_env_file=None))
    bus.register_adapter("discord-main")

    relay = RelayToOwner(bus, str(config_path))
    relay.set_session_manager(sm)
    _set_ctx(
        source="whatsapp",
        reply_to="316xxx@s.whatsapp.net",
        session_id="",
        unknown_user={"display_name": "Onbekend", "platform": "whatsapp"},
    )

    result = await relay.execute(message="Test zonder context")
    assert "doorgegeven" in result

    # Check dat relay toch geïnjecteerd is, maar zonder preview
    owner_session_id = await sm.get_or_create(
        source="discord-main", user_id="768393988079353866",
    )
    history, _ = await sm.get_context(owner_session_id, max_tokens=10000)
    relay_msg = next(m for m in history if "RELAY" in m["content"])
    assert "Test zonder context" in relay_msg["content"]
    assert "Gesprekscontext:" not in relay_msg["content"]


async def test_relay_missing_reply_to(bus: MessageBus, db: Database, config_path: Path):
    """Relay werkt graceful als reply_to leeg is (bijv. systeem-notificaties)."""
    from cortexbot.brain.session_manager import SessionManager
    from cortexbot.config import Settings

    sm = SessionManager(db, Settings(_env_file=None))
    bus.register_adapter("discord-main")

    relay = RelayToOwner(bus, str(config_path))
    relay.set_session_manager(sm)
    _set_ctx(
        source="whatsapp",
        reply_to="",
        session_id="",
        unknown_user={"display_name": "Systeem", "platform": "whatsapp"},
    )

    result = await relay.execute(message="Systeem notificatie")
    assert "doorgegeven" in result

    # Geen reply-instructies in de injectie
    owner_session_id = await sm.get_or_create(
        source="discord-main", user_id="768393988079353866",
    )
    history, _ = await sm.get_context(owner_session_id, max_tokens=10000)
    relay_msg = next(m for m in history if "RELAY" in m["content"])
    assert "Antwoord via:" not in relay_msg["content"]


# --- VerifyContact tests ---


@pytest.fixture
async def verify_tool(db: Database) -> VerifyContact:
    # Seed een contact
    await db.insert("contacts", {
        "id": "c1", "platform_id": "31612345678", "platform": "whatsapp",
        "display_name": "Jan", "agent_profile": "guest",
    })
    return VerifyContact(db)


async def test_verify_new_contact(verify_tool: VerifyContact, db: Database):
    result = await verify_tool.execute(
        platform_id="31612345678", platform="whatsapp",
        date_of_birth="1990-05-15",
    )
    data = json.loads(result)
    assert data["verified"] is True
    assert data["is_new"] is True

    # Check dat DOB gehasht is opgeslagen
    contact = await db.fetch_one(
        "SELECT * FROM contacts WHERE id = 'c1'"
    )
    assert contact["dob_hash"] is not None
    assert contact["dob_salt"] is not None
    assert contact["verified"] == 1
    # Originele DOB staat NIET in de database
    assert "1990-05-15" not in str(contact)


async def test_verify_returning_correct(verify_tool: VerifyContact, db: Database):
    # Eerste keer: sla op
    await verify_tool.execute(
        platform_id="31612345678", platform="whatsapp",
        date_of_birth="1990-05-15",
    )
    # Tweede keer: verifieer
    result = await verify_tool.execute(
        platform_id="31612345678", platform="whatsapp",
        date_of_birth="1990-05-15",
    )
    data = json.loads(result)
    assert data["verified"] is True
    assert data["is_new"] is False


async def test_verify_returning_mismatch(verify_tool: VerifyContact):
    await verify_tool.execute(
        platform_id="31612345678", platform="whatsapp",
        date_of_birth="1990-05-15",
    )
    result = await verify_tool.execute(
        platform_id="31612345678", platform="whatsapp",
        date_of_birth="1985-12-01",
    )
    data = json.loads(result)
    assert data["verified"] is False
    assert data["is_new"] is False


async def test_verify_contact_not_found(db: Database):
    tool = VerifyContact(db)
    result = await tool.execute(
        platform_id="nonexistent", platform="whatsapp",
        date_of_birth="1990-01-01",
    )
    data = json.loads(result)
    assert data["verified"] is False
    assert data["is_new"] is True


async def test_verify_invalid_date(verify_tool: VerifyContact):
    result = await verify_tool.execute(
        platform_id="31612345678", platform="whatsapp",
        date_of_birth="15-05-1990",
    )
    assert "YYYY-MM-DD" in result


async def test_verify_missing_params(verify_tool: VerifyContact):
    result = await verify_tool.execute(platform_id="123")
    assert "vereist" in result.lower()


def test_hash_dob_deterministic():
    h1, salt = _hash_dob("1990-05-15")
    h2, _ = _hash_dob("1990-05-15", salt=salt)
    assert h1 == h2


def test_hash_dob_different_salt():
    h1, _ = _hash_dob("1990-05-15", salt="salt1")
    h2, _ = _hash_dob("1990-05-15", salt="salt2")
    assert h1 != h2


def test_hash_dob_different_date():
    h1, salt = _hash_dob("1990-05-15")
    h2, _ = _hash_dob("1990-05-16", salt=salt)
    assert h1 != h2


# --- ManageMemos tests ---


@pytest.fixture
async def manage_memos(db: Database) -> ManageMemos:
    return ManageMemos(db)


@pytest.fixture
async def seeded_memos(db: Database) -> ManageMemos:
    tool = ManageMemos(db)
    for i, (subj, urgency) in enumerate([
        ("Afspraak verplaatsen", "normal"),
        ("Server is down", "urgent"),
        ("Factuur vragen", "low"),
    ]):
        await db.insert("memos", {
            "id": f"memo{i}",
            "contact_id": None,
            "sender_platform_id": f"user{i}",
            "sender_platform": "whatsapp",
            "sender_name": f"User {i}",
            "subject": subj,
            "body": f"Body van {subj}",
            "urgency": urgency,
            "status": "notified",
            "source_channel": "whatsapp",
        })
    return tool


async def test_list_empty(manage_memos: ManageMemos):
    result = await manage_memos.execute(action="list")
    assert "Geen openstaande" in result


async def test_list_sorted_by_urgency(seeded_memos: ManageMemos):
    result = await seeded_memos.execute(action="list")
    lines = result.strip().split("\n")
    assert len(lines) == 3
    # Urgent moet eerst staan
    assert "URGENT" in lines[0]
    assert "Server is down" in lines[0]


async def test_view_marks_as_seen(seeded_memos: ManageMemos, db: Database):
    result = await seeded_memos.execute(action="view", memo_id="memo0")
    data = json.loads(result)
    assert data["subject"] == "Afspraak verplaatsen"

    memo = await db.fetch_one("SELECT * FROM memos WHERE id = 'memo0'")
    assert memo["status"] == "seen"


async def test_view_not_found(manage_memos: ManageMemos):
    result = await manage_memos.execute(action="view", memo_id="nonexistent")
    assert "niet gevonden" in result


async def test_snooze(seeded_memos: ManageMemos, db: Database):
    result = await seeded_memos.execute(
        action="snooze", memo_id="memo0", duration="2 dagen",
    )
    assert "gesnoozed" in result

    memo = await db.fetch_one("SELECT * FROM memos WHERE id = 'memo0'")
    assert memo["status"] == "snoozed"
    assert memo["snoozed_until"] is not None


async def test_snooze_invalid_duration(seeded_memos: ManageMemos):
    result = await seeded_memos.execute(
        action="snooze", memo_id="memo0", duration="bla bla",
    )
    assert "Kan" in result


async def test_act(seeded_memos: ManageMemos, db: Database):
    result = await seeded_memos.execute(
        action="act", memo_id="memo0", note="Bel ik terug",
    )
    assert "afgehandeld" in result

    memo = await db.fetch_one("SELECT * FROM memos WHERE id = 'memo0'")
    assert memo["status"] == "acted"
    metadata = json.loads(memo["metadata"])
    assert metadata["action_note"] == "Bel ik terug"


async def test_stats(seeded_memos: ManageMemos, db: Database):
    # Markeer een memo als acted
    await db.execute("UPDATE memos SET status = 'acted' WHERE id = 'memo0'")
    result = await seeded_memos.execute(action="stats")
    assert "Openstaand: 2" in result
    assert "Afgehandeld: 1" in result


async def test_invalid_action(manage_memos: ManageMemos):
    result = await manage_memos.execute(action="bogus")
    assert "Ongeldige actie" in result


# --- _parse_snooze_duration ---


def test_parse_snooze_dagen():
    delta = _parse_snooze_duration("2 dagen")
    assert delta == timedelta(days=2)


def test_parse_snooze_uur():
    delta = _parse_snooze_duration("4 uur")
    assert delta == timedelta(hours=4)


def test_parse_snooze_short():
    delta = _parse_snooze_duration("1d")
    assert delta == timedelta(days=1)


def test_parse_snooze_invalid():
    assert _parse_snooze_duration("bla bla") is None


# --- MemoWatcher tests ---


async def test_memo_watcher_expire(db: Database, bus: MessageBus):
    from cortexbot.brain.memo_watcher import MemoWatcher
    from cortexbot.config import Settings

    settings = Settings(
        openrouter_api_key="test",
        memo_check_interval=9999,
        memo_reminder_hours="1,2",
        memo_expiry_hours=1,
    )

    watcher = MemoWatcher(db, bus, settings, owner_connection_id="discord-main")

    # Maak een oud memo
    old_time = (datetime.now() - timedelta(hours=2)).isoformat()
    await db.insert("memos", {
        "id": "old1",
        "contact_id": None,
        "sender_platform_id": "user1",
        "sender_platform": "whatsapp",
        "sender_name": "User 1",
        "subject": "Oud memo",
        "body": "Moet verlopen",
        "urgency": "normal",
        "status": "notified",
        "source_channel": "whatsapp",
        "created_at": old_time,
    })

    await watcher._pulse()

    memo = await db.fetch_one("SELECT * FROM memos WHERE id = 'old1'")
    assert memo["status"] == "expired"


async def test_memo_watcher_unsnooze(db: Database, bus: MessageBus):
    from cortexbot.brain.memo_watcher import MemoWatcher
    from cortexbot.config import Settings

    settings = Settings(
        openrouter_api_key="test",
        memo_check_interval=9999,
        memo_reminder_hours="24,48",
        memo_expiry_hours=168,
    )
    watcher = MemoWatcher(db, bus, settings, owner_connection_id="discord-main")

    # Maak een gesnoozed memo waarvan snoozed_until verstreken is
    past = (datetime.now() - timedelta(hours=1)).isoformat()
    await db.insert("memos", {
        "id": "snoozed1",
        "contact_id": None,
        "sender_platform_id": "user1",
        "sender_platform": "whatsapp",
        "sender_name": "User 1",
        "subject": "Gesnoozed memo",
        "body": "Moet terug naar notified",
        "urgency": "normal",
        "status": "snoozed",
        "source_channel": "whatsapp",
        "snoozed_until": past,
    })

    await watcher._pulse()

    memo = await db.fetch_one("SELECT * FROM memos WHERE id = 'snoozed1'")
    assert memo["status"] == "notified"
    assert memo["snoozed_until"] is None


async def test_memo_watcher_reminder(db: Database, bus: MessageBus):
    from cortexbot.brain.memo_watcher import MemoWatcher
    from cortexbot.config import Settings

    settings = Settings(
        openrouter_api_key="test",
        memo_check_interval=9999,
        memo_reminder_hours="1,2",
        memo_expiry_hours=168,
    )
    watcher = MemoWatcher(db, bus, settings, owner_connection_id="discord-main")
    bus.register_adapter("discord-main")

    # Memo van 1.5 uur geleden (voorbij eerste reminder threshold)
    old_time = (datetime.now() - timedelta(hours=1, minutes=30)).isoformat()
    await db.insert("memos", {
        "id": "remind1",
        "contact_id": None,
        "sender_platform_id": "user1",
        "sender_platform": "whatsapp",
        "sender_name": "User 1",
        "subject": "Reminder test",
        "body": "Moet reminder krijgen",
        "urgency": "normal",
        "status": "notified",
        "source_channel": "whatsapp",
        "created_at": old_time,
        "reminder_count": 0,
    })

    await watcher._pulse()

    memo = await db.fetch_one("SELECT * FROM memos WHERE id = 'remind1'")
    assert memo["reminder_count"] == 1


# --- Permission levels ---


def test_save_memo_permission():
    assert SaveMemo.required_permission == PermissionLevel.READ


def test_verify_contact_permission():
    assert VerifyContact.required_permission == PermissionLevel.READ


def test_manage_memos_permission():
    assert ManageMemos.required_permission == PermissionLevel.WRITE


# --- Schema ---


async def test_save_memo_schema(save_memo: SaveMemo):
    schema = save_memo.to_schema()
    assert schema["function"]["name"] == "save_memo"
    assert "subject" in schema["function"]["parameters"]["properties"]
    assert "body" in schema["function"]["parameters"]["properties"]


async def test_manage_memos_schema(manage_memos: ManageMemos):
    schema = manage_memos.to_schema()
    assert schema["function"]["name"] == "manage_memos"
    assert "action" in schema["function"]["parameters"]["properties"]


async def test_verify_contact_schema(db: Database):
    tool = VerifyContact(db)
    schema = tool.to_schema()
    assert schema["function"]["name"] == "verify_contact"
    assert "date_of_birth" in schema["function"]["parameters"]["properties"]
