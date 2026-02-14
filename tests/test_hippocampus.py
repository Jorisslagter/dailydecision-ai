"""Tests voor brain/hippocampus.py."""

from cortexbot.brain.hippocampus import Hippocampus
from cortexbot.config import Settings
from cortexbot.store.database import Database


async def test_store_and_recall(settings: Settings, db: Database):
    hippo = Hippocampus(settings, db)
    await hippo.store_short_term("Python is een programmeertaal", importance=0.7)

    memories = await hippo.recall("Python")
    assert len(memories) == 1
    assert "Python" in memories[0].content


async def test_working_memory(settings: Settings, db: Database):
    hippo = Hippocampus(settings, db)
    hippo.working_set("key1", "waarde1")
    assert hippo.working_get("key1") == "waarde1"
    assert hippo.working_get("missing") is None

    hippo.working_clear()
    assert hippo.working_get("key1") is None


async def test_promotion(settings: Settings, db: Database):
    settings.promotion_threshold = 2
    hippo = Hippocampus(settings, db)

    mem_id = await hippo.store_short_term("vaak gebruikt")

    # Simuleer meerdere toegangen
    await db.execute(
        "UPDATE memories SET access_count = 3 WHERE id = ?", (mem_id,)
    )

    promoted = await hippo.run_promotion_rules()
    assert promoted == 1

    # Verifieer dat het long-term is geworden
    rows = await db.query("memories", where="id = ?", params=(mem_id,))
    assert rows[0]["layer"] == "long_term"


async def test_stats(settings: Settings, db: Database):
    hippo = Hippocampus(settings, db)
    await hippo.store_short_term("kort")
    await hippo.store_long_term("lang")

    stats = await hippo.get_stats()
    assert stats["short_term"] == 1
    assert stats["long_term"] == 1
    assert stats["total"] == 2


async def test_recall_updates_access_count(settings: Settings, db: Database):
    hippo = Hippocampus(settings, db)
    mem_id = await hippo.store_short_term("zoekterm test")

    await hippo.recall("zoekterm")
    rows = await db.query("memories", where="id = ?", params=(mem_id,))
    assert rows[0]["access_count"] == 1
