"""Tests voor ManageAgents tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.agents import ManageAgents


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    return tmp_path / "connections.json"


@pytest.fixture
def tool(config_path: Path) -> ManageAgents:
    return ManageAgents(config_path)


@pytest.fixture
def seeded_tool(config_path: Path) -> ManageAgents:
    """Tool met bestaande agent profiles en connections."""
    config_path.write_text(json.dumps({
        "agents": {
            "main": {
                "trust_level": "owner",
                "permission_level": "admin",
                "allowed_tools": None,
                "blocked_tools": [],
                "can_spawn_agents": ["helper"],
                "max_iterations": 25,
                "max_tokens_per_task": 100000,
            },
            "helper": {
                "trust_level": "trusted",
                "permission_level": "execute",
                "allowed_tools": None,
                "blocked_tools": ["shell_exec"],
                "can_spawn_agents": [],
                "max_iterations": 10,
                "max_tokens_per_task": 50000,
            },
        },
        "connections": [
            {"id": "cli", "adapter_type": "cli", "agent": "main"},
        ],
    }, indent=2), encoding="utf-8")
    return ManageAgents(config_path)


# --- Happy paths ---


async def test_list_empty(tool: ManageAgents):
    result = await tool.execute(action="list")
    assert "Geen agent profiles" in result


async def test_list_with_agents(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(action="list")
    assert "main" in result
    assert "helper" in result
    assert "owner" in result
    assert "trusted" in result


async def test_get_agent(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(action="get", name="main")
    data = json.loads(result)
    assert data["trust_level"] == "owner"
    assert data["permission_level"] == "admin"


async def test_get_agent_not_found(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(action="get", name="nonexistent")
    assert "niet gevonden" in result


async def test_create_agent(tool: ManageAgents):
    result = await tool.execute(
        action="create",
        name="guest",
        trust_level="external",
        permission_level="read",
        blocked_tools=["shell_exec", "write_file"],
        max_iterations=5,
        max_tokens_per_task=10000,
    )
    assert "aangemaakt" in result

    # Controleer dat het in de file staat
    data = json.loads(tool._config_path.read_text(encoding="utf-8"))
    assert "guest" in data["agents"]
    assert data["agents"]["guest"]["trust_level"] == "external"
    assert data["agents"]["guest"]["max_iterations"] == 5


async def test_create_agent_defaults(tool: ManageAgents):
    """Create met minimale parameters gebruikt defaults."""
    result = await tool.execute(action="create", name="minimal")
    assert "aangemaakt" in result

    data = json.loads(tool._config_path.read_text(encoding="utf-8"))
    agent = data["agents"]["minimal"]
    assert agent["trust_level"] == "trusted"
    assert agent["permission_level"] == "read"
    assert agent["max_iterations"] == 25


async def test_create_agent_duplicate(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(
        action="create", name="main", trust_level="trusted",
    )
    assert "bestaat al" in result


async def test_update_agent(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(
        action="update",
        name="helper",
        permission_level="write",
        max_iterations=20,
    )
    assert "bijgewerkt" in result

    data = json.loads(seeded_tool._config_path.read_text(encoding="utf-8"))
    assert data["agents"]["helper"]["permission_level"] == "write"
    assert data["agents"]["helper"]["max_iterations"] == 20
    # Niet-gewijzigde velden blijven intact
    assert data["agents"]["helper"]["trust_level"] == "trusted"


async def test_update_agent_not_found(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(
        action="update", name="nonexistent", trust_level="owner",
    )
    assert "niet gevonden" in result


async def test_update_no_fields(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(action="update", name="helper")
    assert "Geen velden" in result


async def test_delete_agent(seeded_tool: ManageAgents):
    """helper heeft geen connections, mag verwijderd worden."""
    result = await seeded_tool.execute(action="delete", name="helper")
    assert "verwijderd" in result

    data = json.loads(seeded_tool._config_path.read_text(encoding="utf-8"))
    assert "helper" not in data["agents"]


async def test_delete_cleans_spawn_refs(seeded_tool: ManageAgents):
    """Na delete van 'helper' wordt die uit can_spawn_agents van 'main' verwijderd."""
    await seeded_tool.execute(action="delete", name="helper")
    data = json.loads(seeded_tool._config_path.read_text(encoding="utf-8"))
    assert "helper" not in data["agents"]["main"]["can_spawn_agents"]


async def test_delete_agent_with_connections(seeded_tool: ManageAgents):
    """main heeft een CLI connectie, mag niet verwijderd worden."""
    result = await seeded_tool.execute(action="delete", name="main")
    assert "niet verwijderen" in result
    assert "cli" in result


# --- Validatie ---


async def test_invalid_action(tool: ManageAgents):
    result = await tool.execute(action="bogus")
    assert "Ongeldige actie" in result


async def test_invalid_name_uppercase(tool: ManageAgents):
    result = await tool.execute(action="create", name="MyAgent")
    assert "Ongeldige naam" in result


async def test_invalid_name_too_short(tool: ManageAgents):
    result = await tool.execute(action="create", name="a")
    assert "Ongeldige naam" in result


async def test_invalid_name_special_chars(tool: ManageAgents):
    result = await tool.execute(action="create", name="agent_test")
    assert "Ongeldige naam" in result


async def test_invalid_name_starts_with_number(tool: ManageAgents):
    result = await tool.execute(action="create", name="1agent")
    assert "Ongeldige naam" in result


async def test_invalid_trust_level(tool: ManageAgents):
    result = await tool.execute(
        action="create", name="test-agent", trust_level="superuser",
    )
    assert "Ongeldig trust_level" in result


async def test_invalid_permission_level(tool: ManageAgents):
    result = await tool.execute(
        action="create", name="test-agent", permission_level="superadmin",
    )
    assert "Ongeldig permission_level" in result


async def test_invalid_max_iterations_too_low(tool: ManageAgents):
    result = await tool.execute(
        action="create", name="test-agent", max_iterations=0,
    )
    assert "max_iterations" in result


async def test_invalid_max_iterations_too_high(tool: ManageAgents):
    result = await tool.execute(
        action="create", name="test-agent", max_iterations=999,
    )
    assert "max_iterations" in result


async def test_invalid_max_tokens_too_low(tool: ManageAgents):
    result = await tool.execute(
        action="create", name="test-agent", max_tokens_per_task=500,
    )
    assert "max_tokens_per_task" in result


async def test_invalid_blocked_tools_not_list(tool: ManageAgents):
    result = await tool.execute(
        action="create", name="test-agent", blocked_tools="shell_exec",
    )
    assert "blocked_tools" in result


async def test_invalid_spawn_ref(seeded_tool: ManageAgents):
    """can_spawn_agents verwijst naar niet-bestaand profile."""
    result = await seeded_tool.execute(
        action="create",
        name="new-agent",
        can_spawn_agents=["nonexistent"],
    )
    assert "onbekend agent profile" in result


async def test_spawn_self_reference(tool: ManageAgents):
    """Een agent mag naar zichzelf verwijzen in can_spawn_agents."""
    result = await tool.execute(
        action="create",
        name="recursive",
        can_spawn_agents=["recursive"],
    )
    assert "aangemaakt" in result


# --- Permission level ---


async def test_permission_is_admin(tool: ManageAgents):
    assert tool.required_permission == PermissionLevel.ADMIN


# --- Schema ---


async def test_schema(tool: ManageAgents):
    schema = tool.to_schema()
    assert schema["function"]["name"] == "manage_agents"
    params = schema["function"]["parameters"]
    assert "action" in params["properties"]
    assert params["required"] == ["action"]


# --- Config changed callback ---


async def test_on_config_changed_called(config_path: Path):
    called = []
    tool = ManageAgents(config_path, on_config_changed=lambda: called.append(True))
    await tool.execute(action="create", name="test-agent")
    assert len(called) == 1


async def test_on_config_changed_not_called_on_error(seeded_tool: ManageAgents):
    called = []
    seeded_tool._on_config_changed = lambda: called.append(True)
    await seeded_tool.execute(action="create", name="main")  # duplicate
    assert len(called) == 0


# --- File I/O edge cases ---


async def test_creates_parent_dirs(tmp_path: Path):
    """Als de parent directory niet bestaat, wordt die aangemaakt."""
    config_path = tmp_path / "nested" / "dir" / "connections.json"
    tool = ManageAgents(config_path)
    result = await tool.execute(action="create", name="test-agent")
    assert "aangemaakt" in result
    assert config_path.exists()


async def test_no_file_returns_empty_list(tool: ManageAgents):
    """list op een niet-bestaand bestand geeft lege lijst."""
    result = await tool.execute(action="list")
    assert "Geen agent profiles" in result


async def test_get_missing_name(tool: ManageAgents):
    result = await tool.execute(action="get")
    assert "name" in result.lower() and "vereist" in result.lower()


async def test_delete_missing_name(tool: ManageAgents):
    result = await tool.execute(action="delete")
    assert "name" in result.lower() and "vereist" in result.lower()


# --- can_contact validatie ---


async def test_create_with_can_contact(tool: ManageAgents):
    await tool.execute(action="create", name="alpha")
    result = await tool.execute(
        action="create", name="beta", can_contact=["alpha"],
    )
    assert "aangemaakt" in result

    data = json.loads(tool._config_path.read_text(encoding="utf-8"))
    assert data["agents"]["beta"]["can_contact"] == ["alpha"]


async def test_create_with_can_contact_null(tool: ManageAgents):
    """can_contact=None (default) betekent alle agents."""
    result = await tool.execute(action="create", name="open-agent")
    assert "aangemaakt" in result

    data = json.loads(tool._config_path.read_text(encoding="utf-8"))
    assert data["agents"]["open-agent"]["can_contact"] is None


async def test_create_invalid_can_contact_ref(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(
        action="create", name="new-agent", can_contact=["nonexistent"],
    )
    assert "onbekend agent profile" in result


async def test_update_can_contact(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(
        action="update", name="helper", can_contact=["main"],
    )
    assert "bijgewerkt" in result

    data = json.loads(seeded_tool._config_path.read_text(encoding="utf-8"))
    assert data["agents"]["helper"]["can_contact"] == ["main"]


async def test_update_invalid_can_contact_ref(seeded_tool: ManageAgents):
    result = await seeded_tool.execute(
        action="update", name="helper", can_contact=["ghost"],
    )
    assert "onbekend agent profile" in result
