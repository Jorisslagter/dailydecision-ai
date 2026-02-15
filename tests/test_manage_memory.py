"""Tests voor de ManageMemory tool."""

from __future__ import annotations

import json

import pytest

from cortexbot.brain.hippocampus import Hippocampus
from cortexbot.tools.memory import ManageMemory


@pytest.fixture
async def hippocampus(settings, db):
    """Hippocampus met test database."""
    return Hippocampus(settings, db)


@pytest.fixture
def tool(hippocampus):
    return ManageMemory(hippocampus)


# --- Store ---


async def test_store_long_term(tool):
    result = await tool.execute(action="store", content="Ik ben vegetarier")
    assert "long_term" in result
    assert "id:" in result


async def test_store_short_term(tool):
    result = await tool.execute(action="store", content="Tijdelijk iets", layer="short_term")
    assert "short_term" in result


async def test_store_with_metadata(tool):
    result = await tool.execute(
        action="store",
        content="Favoriete kleur is blauw",
        category="preference",
        tags=["kleur", "favoriet"],
        importance=0.9,
    )
    assert "Opgeslagen" in result


async def test_store_empty_content(tool):
    result = await tool.execute(action="store", content="")
    assert "vereist" in result


async def test_store_whitespace_only(tool):
    result = await tool.execute(action="store", content="   ")
    assert "leeg" in result


async def test_store_clamps_importance(tool):
    result = await tool.execute(action="store", content="Test", importance=5.0)
    assert "Opgeslagen" in result


async def test_store_invalid_layer_defaults(tool):
    result = await tool.execute(action="store", content="Test", layer="invalid")
    assert "long_term" in result


# --- Recall ---


async def test_recall_finds_stored(tool):
    await tool.execute(action="store", content="Ik hou van pizza")
    result = await tool.execute(action="recall", query="pizza")
    parsed = json.loads(result)
    assert len(parsed) >= 1
    assert "pizza" in parsed[0]["content"].lower()


async def test_recall_returns_ids(tool):
    await tool.execute(action="store", content="Test herinnering")
    result = await tool.execute(action="recall", query="herinnering")
    parsed = json.loads(result)
    assert "id" in parsed[0]


async def test_recall_empty_query(tool):
    result = await tool.execute(action="recall", query="")
    assert "vereist" in result


async def test_recall_no_results(tool):
    result = await tool.execute(action="recall", query="xyznonexistent")
    assert "Geen herinneringen" in result


async def test_recall_includes_metadata(tool):
    await tool.execute(
        action="store", content="Allergie voor noten", category="health", tags=["allergie"]
    )
    result = await tool.execute(action="recall", query="noten")
    parsed = json.loads(result)
    assert parsed[0]["metadata"]["category"] == "health"


# --- List ---


async def test_list_empty(tool):
    result = await tool.execute(action="list")
    assert "Geen herinneringen" in result


async def test_list_shows_stored(tool):
    await tool.execute(action="store", content="Eerste herinnering")
    await tool.execute(action="store", content="Tweede herinnering")
    result = await tool.execute(action="list")
    assert "Eerste herinnering" in result
    assert "Tweede herinnering" in result


async def test_list_respects_limit(tool):
    for i in range(5):
        await tool.execute(action="store", content=f"Memory {i}")
    result = await tool.execute(action="list", limit=2)
    lines = [l for l in result.strip().split("\n") if l.startswith("-")]
    assert len(lines) == 2


# --- Forget ---


async def test_forget_removes_memory(tool):
    result = await tool.execute(action="store", content="Te verwijderen")
    # Haal ID uit "Opgeslagen in long_term geheugen (id: abc123)."
    memory_id = result.split("id: ")[1].rstrip(").")
    result = await tool.execute(action="forget", memory_id=memory_id)
    assert "verwijderd" in result


async def test_forget_nonexistent(tool):
    result = await tool.execute(action="forget", memory_id="nonexistent123")
    assert "niet gevonden" in result


async def test_forget_empty_id(tool):
    result = await tool.execute(action="forget", memory_id="")
    assert "vereist" in result


# --- Stats ---


async def test_stats_empty(tool):
    result = await tool.execute(action="stats")
    assert "Totaal: 0" in result


async def test_stats_counts(tool):
    await tool.execute(action="store", content="Long term", layer="long_term")
    await tool.execute(action="store", content="Short term", layer="short_term")
    result = await tool.execute(action="stats")
    assert "Long-term: 1" in result
    assert "Short-term: 1" in result
    assert "Totaal: 2" in result


# --- Ongeldige actie ---


async def test_invalid_action(tool):
    result = await tool.execute(action="nonexistent")
    assert "Ongeldige actie" in result
    assert "store" in result
