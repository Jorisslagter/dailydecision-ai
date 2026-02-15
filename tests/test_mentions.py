"""Tests voor MentionResolver."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cortexbot.brain.mentions import MentionResolver
from cortexbot.store.database import Database


@pytest.fixture
async def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test.db")
    await database.connect()
    yield database
    await database.close()


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "connections.json"
    path.write_text(json.dumps({
        "agents": {
            "main": {"trust_level": "owner", "permission_level": "admin"},
            "developer": {"trust_level": "trusted", "permission_level": "execute"},
            "guest": {"trust_level": "external", "permission_level": "read"},
        },
        "connections": [],
    }, indent=2), encoding="utf-8")
    return path


@pytest.fixture
async def seeded_db(db: Database) -> Database:
    """DB met contacten en memories."""
    await db.insert("contacts", {
        "id": "c1",
        "platform_id": "123456",
        "platform": "discord",
        "display_name": "Joris",
        "agent_profile": "main",
        "notes": "De baas",
    })
    await db.insert("contacts", {
        "id": "c2",
        "platform_id": "789012",
        "platform": "discord",
        "display_name": "Jan",
        "agent_profile": "guest",
    })
    await db.insert("contacts", {
        "id": "c3",
        "platform_id": "345678",
        "platform": "discord",
        "display_name": "Piet",
        "agent_profile": "guest",
    })
    await db.insert("memories", {
        "id": "mem123",
        "content": "Dit is een belangrijke herinnering over het project.",
        "layer": "long_term",
        "importance": 0.9,
    })
    return db


@pytest.fixture
def resolver(seeded_db: Database, config_path: Path) -> MentionResolver:
    return MentionResolver(seeded_db, config_path)


# --- @contact mentions ---


async def test_resolve_contact(resolver: MentionResolver):
    text = "Vraag @contact:Joris over het project"
    _, mentions = await resolver.resolve(text)

    assert len(mentions) == 1
    m = mentions[0]
    assert m.raw == "@contact:Joris"
    assert m.mention_type == "contact"
    assert m.key == "Joris"
    assert "main" in m.resolved
    assert m.metadata["status"] == "found"
    assert m.metadata["agent_profile"] == "main"


async def test_resolve_contact_case_insensitive(resolver: MentionResolver):
    _, mentions = await resolver.resolve("Hoi @contact:joris")
    assert len(mentions) == 1
    assert mentions[0].metadata["status"] == "found"


async def test_resolve_contact_not_found(resolver: MentionResolver):
    _, mentions = await resolver.resolve("Wie is @contact:nonexistent?")
    assert len(mentions) == 1
    assert mentions[0].metadata["status"] == "not_found"
    assert "niet gevonden" in mentions[0].resolved


# --- @contact:role mentions ---


async def test_resolve_contact_role(resolver: MentionResolver):
    _, mentions = await resolver.resolve("Alle @contact:role:guest gebruikers")
    assert len(mentions) == 1
    m = mentions[0]
    assert m.mention_type == "contact:role"
    assert m.metadata["count"] == 2
    assert "Jan" in m.metadata["names"]
    assert "Piet" in m.metadata["names"]


async def test_resolve_contact_role_not_found(resolver: MentionResolver):
    _, mentions = await resolver.resolve("@contact:role:nonexistent")
    assert len(mentions) == 1
    assert mentions[0].metadata["status"] == "not_found"


# --- @agent mentions ---


async def test_resolve_agent(resolver: MentionResolver):
    _, mentions = await resolver.resolve("Bekijk @agent:developer")
    assert len(mentions) == 1
    m = mentions[0]
    assert m.mention_type == "agent"
    assert "trusted" in m.resolved
    assert m.metadata["status"] == "found"


async def test_resolve_agent_not_found(resolver: MentionResolver):
    _, mentions = await resolver.resolve("@agent:nonexistent")
    assert len(mentions) == 1
    assert mentions[0].metadata["status"] == "not_found"


# --- @memory mentions ---


async def test_resolve_memory(resolver: MentionResolver):
    # Geef een dummy hippocampus mee zodat memory niet "unavailable" is
    resolver._hippocampus = True  # truthy is voldoende voor de None-check
    _, mentions = await resolver.resolve("Herinnering @memory:mem123")
    assert len(mentions) == 1
    m = mentions[0]
    assert m.mention_type == "memory"
    assert "belangrijk" in m.resolved.lower() or "long_term" in m.resolved
    assert m.metadata["status"] == "found"
    assert m.metadata["layer"] == "long_term"


async def test_resolve_memory_not_found(resolver: MentionResolver):
    resolver._hippocampus = True
    _, mentions = await resolver.resolve("@memory:nonexistent")
    assert len(mentions) == 1
    assert mentions[0].metadata["status"] == "not_found"


async def test_resolve_memory_unavailable(resolver: MentionResolver):
    """Zonder hippocampus geeft memory 'unavailable' status."""
    _, mentions = await resolver.resolve("@memory:mem123")
    assert len(mentions) == 1
    assert mentions[0].metadata["status"] == "unavailable"


# --- Meerdere mentions ---


async def test_resolve_multiple_mentions(resolver: MentionResolver):
    text = "@contact:Joris vroeg @agent:developer om @contact:Jan te helpen"
    _, mentions = await resolver.resolve(text)
    assert len(mentions) == 3
    types = {m.mention_type for m in mentions}
    assert types == {"contact", "agent"}


async def test_resolve_duplicate_mentions(resolver: MentionResolver):
    """Dezelfde mention wordt maar 1x geresolved."""
    text = "@contact:Joris zei tegen @contact:Joris"
    _, mentions = await resolver.resolve(text)
    assert len(mentions) == 1


# --- Geen mentions ---


async def test_no_mentions(resolver: MentionResolver):
    text = "Gewoon een normaal bericht zonder mentions"
    _, mentions = await resolver.resolve(text)
    assert len(mentions) == 0


async def test_invalid_mention_syntax(resolver: MentionResolver):
    """Ongeldige mention syntax wordt genegeerd."""
    text = "@invalid:type en @contact:<script> worden genegeerd"
    _, mentions = await resolver.resolve(text)
    assert len(mentions) == 0


async def test_mention_with_special_chars_ignored(resolver: MentionResolver):
    """Mentions met speciale tekens matchen niet op de regex."""
    text = "@contact:test@hack en @contact:test;drop worden genegeerd"
    _, mentions = await resolver.resolve(text)
    # Alleen @contact:test matcht (voor de @hack / ;drop)
    for m in mentions:
        assert ";" not in m.key
        assert "@" not in m.key


# --- Originele tekst ongewijzigd ---


async def test_original_text_preserved(resolver: MentionResolver):
    text = "Hoi @contact:Joris hoe gaat het?"
    returned_text, _ = await resolver.resolve(text)
    assert returned_text == text
