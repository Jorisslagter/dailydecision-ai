"""Tests voor ManageContacts tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cortexbot.models.agents import AgentProfile, TrustLevel
from cortexbot.models.types import PermissionLevel
from cortexbot.store.database import Database
from cortexbot.tools.contacts import ManageContacts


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
def tool(db: Database, config_path: Path) -> ManageContacts:
    return ManageContacts(db, config_path)


@pytest.fixture
async def seeded_tool(db: Database, config_path: Path) -> ManageContacts:
    """Tool met bestaande contacten."""
    t = ManageContacts(db, config_path)
    await t.execute(
        action="add", display_name="Joris", platform_id="123456",
        platform="discord", agent_profile="main", added_by="system",
    )
    await t.execute(
        action="add", display_name="Jan", platform_id="789012",
        platform="discord", agent_profile="guest", added_by="system",
    )
    await t.execute(
        action="add", display_name="CLI User", platform_id="cli-user-1",
        platform="cli", agent_profile="developer",
    )
    return t


# --- Happy paths ---


async def test_list_empty(tool: ManageContacts):
    result = await tool.execute(action="list")
    assert "Geen contacten" in result


async def test_list_all(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="list")
    assert "Joris" in result
    assert "Jan" in result
    assert "CLI User" in result


async def test_list_filter_platform(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="list", platform="discord")
    assert "Joris" in result
    assert "Jan" in result
    assert "CLI User" not in result


async def test_list_filter_agent_profile(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="list", agent_profile="guest")
    assert "Jan" in result
    assert "Joris" not in result


async def test_get_by_name(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="get", name="Joris")
    data = json.loads(result)
    assert data["platform_id"] == "123456"
    assert data["agent_profile"] == "main"


async def test_get_by_platform_id(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(
        action="get", platform_id="789012", platform="discord",
    )
    data = json.loads(result)
    assert data["display_name"] == "Jan"


async def test_get_not_found(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="get", name="Nonexistent")
    assert "niet gevonden" in result


async def test_get_missing_params(tool: ManageContacts):
    result = await tool.execute(action="get")
    assert "vereist" in result.lower()


async def test_add_contact(tool: ManageContacts):
    result = await tool.execute(
        action="add", display_name="Test User", platform_id="111",
        platform="discord", agent_profile="guest",
    )
    assert "aangemaakt" in result

    # Controleer dat het in de DB staat
    get_result = await tool.execute(action="get", name="Test User")
    data = json.loads(get_result)
    assert data["agent_profile"] == "guest"


async def test_add_contact_default_profile(tool: ManageContacts):
    """Zonder agent_profile wordt 'guest' gebruikt."""
    result = await tool.execute(
        action="add", display_name="Default", platform_id="222",
        platform="discord",
    )
    assert "aangemaakt" in result
    assert "guest" in result


async def test_add_contact_duplicate(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(
        action="add", display_name="Duplicate", platform_id="123456",
        platform="discord", agent_profile="guest",
    )
    assert "bestaat al" in result


async def test_add_missing_params(tool: ManageContacts):
    result = await tool.execute(action="add", display_name="Test")
    assert "vereist" in result.lower()


async def test_update_notes(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(
        action="update", name="Jan", notes="Goede vriend van Joris",
    )
    assert "bijgewerkt" in result

    get_result = await seeded_tool.execute(action="get", name="Jan")
    data = json.loads(get_result)
    assert data["notes"] == "Goede vriend van Joris"


async def test_update_display_name(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(
        action="update", name="Jan", display_name="Jan de Vries",
    )
    assert "bijgewerkt" in result


async def test_update_not_found(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(
        action="update", name="Nonexistent", notes="test",
    )
    assert "niet gevonden" in result


async def test_update_no_fields(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="update", name="Jan")
    assert "Geen velden" in result


async def test_remove_contact(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="remove", name="Jan")
    assert "verwijderd" in result

    get_result = await seeded_tool.execute(action="get", name="Jan")
    assert "niet gevonden" in get_result


async def test_remove_not_found(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="remove", name="Ghost")
    assert "niet gevonden" in result


# --- Validatie ---


async def test_invalid_action(tool: ManageContacts):
    result = await tool.execute(action="bogus")
    assert "Ongeldige actie" in result


async def test_invalid_display_name(tool: ManageContacts):
    result = await tool.execute(
        action="add", display_name="a" * 51, platform_id="111",
        platform="discord", agent_profile="guest",
    )
    assert "Ongeldige display_name" in result


async def test_invalid_display_name_special_chars(tool: ManageContacts):
    result = await tool.execute(
        action="add", display_name="<script>alert(1)</script>",
        platform_id="111", platform="discord", agent_profile="guest",
    )
    assert "Ongeldige display_name" in result


async def test_invalid_platform(tool: ManageContacts):
    result = await tool.execute(
        action="add", display_name="Test", platform_id="111",
        platform="telegram", agent_profile="guest",
    )
    assert "Ongeldig platform" in result


async def test_invalid_agent_profile(tool: ManageContacts):
    result = await tool.execute(
        action="add", display_name="Test", platform_id="111",
        platform="discord", agent_profile="nonexistent",
    )
    assert "bestaat niet" in result


# --- Permissie checks ---


async def test_add_elevated_profile_requires_admin(db: Database, config_path: Path):
    """Niet-admin agent mag geen elevated profile toewijzen."""
    tool = ManageContacts(db, config_path)
    tool.active_agent_profile = AgentProfile(
        name="helper",
        trust_level=TrustLevel.TRUSTED,
        permission_level=PermissionLevel.WRITE,
    )
    result = await tool.execute(
        action="add", display_name="Test", platform_id="111",
        platform="discord", agent_profile="developer",
    )
    assert "ADMIN rechten vereist" in result


async def test_add_guest_profile_allowed_for_write(db: Database, config_path: Path):
    """WRITE agent mag wel guest profile toevoegen (auto-discovery)."""
    tool = ManageContacts(db, config_path)
    tool.active_agent_profile = AgentProfile(
        name="helper",
        trust_level=TrustLevel.TRUSTED,
        permission_level=PermissionLevel.WRITE,
    )
    result = await tool.execute(
        action="add", display_name="New User", platform_id="333",
        platform="discord", agent_profile="guest",
    )
    assert "aangemaakt" in result


async def test_update_agent_profile_requires_admin(seeded_tool: ManageContacts):
    """Niet-admin mag agent_profile niet upgraden."""
    seeded_tool.active_agent_profile = AgentProfile(
        name="helper",
        trust_level=TrustLevel.TRUSTED,
        permission_level=PermissionLevel.WRITE,
    )
    result = await seeded_tool.execute(
        action="update", name="Jan", agent_profile="developer",
    )
    assert "ADMIN rechten vereist" in result


async def test_remove_requires_admin(seeded_tool: ManageContacts):
    """Niet-admin mag geen contacten verwijderen."""
    seeded_tool.active_agent_profile = AgentProfile(
        name="helper",
        trust_level=TrustLevel.TRUSTED,
        permission_level=PermissionLevel.WRITE,
    )
    result = await seeded_tool.execute(action="remove", name="Jan")
    assert "ADMIN rechten vereist" in result


# --- Permission level ---


async def test_permission_is_write(tool: ManageContacts):
    assert tool.required_permission == PermissionLevel.WRITE


# --- Schema ---


async def test_schema(tool: ManageContacts):
    schema = tool.to_schema()
    assert schema["function"]["name"] == "manage_contacts"
    params = schema["function"]["parameters"]
    assert "action" in params["properties"]
    assert params["required"] == ["action"]


# --- Callback ---


async def test_on_contacts_changed_called(db: Database, config_path: Path):
    called = []
    tool = ManageContacts(db, config_path, on_contacts_changed=lambda: called.append(True))
    await tool.execute(
        action="add", display_name="Callback Test", platform_id="444",
        platform="discord", agent_profile="guest",
    )
    assert len(called) == 1


async def test_on_contacts_changed_not_called_on_error(db: Database, config_path: Path):
    called = []
    tool = ManageContacts(db, config_path, on_contacts_changed=lambda: called.append(True))
    await tool.execute(action="add", display_name="Missing params")
    assert len(called) == 0


# --- Case insensitive lookup ---


async def test_get_case_insensitive(seeded_tool: ManageContacts):
    result = await seeded_tool.execute(action="get", name="joris")
    data = json.loads(result)
    assert data["display_name"] == "Joris"
