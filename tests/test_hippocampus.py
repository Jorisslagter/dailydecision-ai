"""Tests voor brain/hippocampus.py."""

from pathlib import Path

from cortexbot.brain.hippocampus import Hippocampus
from cortexbot.config import Settings
from cortexbot.store.database import Database


async def test_store_and_recall(settings: Settings, db: Database, tmp_path: Path):
    settings.knowledge_dir = tmp_path / "empty_knowledge"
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


async def test_file_recall_finds_md_files(settings: Settings, db: Database, tmp_path: Path):
    """Knowledge .md bestanden worden gevonden bij recall."""
    # Maak een knowledge directory met een testbestand
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "python-tips.md").write_text(
        "# Python Tips\n\nGebruik altijd type hints bij functies.\n"
        "Virtual environments zijn belangrijk voor dependency management.\n"
    )
    (knowledge_dir / "recepten.md").write_text(
        "# Recepten\n\nPasta carbonara: ei, pecorino, guanciale, peper.\n"
    )

    settings.knowledge_dir = knowledge_dir
    hippo = Hippocampus(settings, db)

    # Zoek naar Python -- moet python-tips.md vinden
    memories = await hippo.recall("python type hints")
    file_memories = [m for m in memories if m.layer == "file"]
    assert len(file_memories) >= 1
    assert any("type hints" in m.content.lower() for m in file_memories)

    # Zoek naar recepten
    memories = await hippo.recall("pasta carbonara recept")
    file_memories = [m for m in memories if m.layer == "file"]
    assert len(file_memories) >= 1
    assert any("carbonara" in m.content.lower() for m in file_memories)


async def test_file_recall_empty_dir(settings: Settings, db: Database, tmp_path: Path):
    """Lege knowledge directory geeft geen errors."""
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()

    settings.knowledge_dir = knowledge_dir
    hippo = Hippocampus(settings, db)

    memories = await hippo.recall("iets willekeurigs")
    file_memories = [m for m in memories if m.layer == "file"]
    assert file_memories == []


async def test_file_recall_nonexistent_dir(settings: Settings, db: Database, tmp_path: Path):
    """Niet-bestaande knowledge directory geeft geen errors."""
    settings.knowledge_dir = tmp_path / "does_not_exist"
    hippo = Hippocampus(settings, db)

    memories = await hippo.recall("test")
    file_memories = [m for m in memories if m.layer == "file"]
    assert file_memories == []


async def test_file_recall_subdirectories(settings: Settings, db: Database, tmp_path: Path):
    """Bestanden in subdirectories worden ook gevonden."""
    knowledge_dir = tmp_path / "knowledge"
    sub_dir = knowledge_dir / "projecten"
    sub_dir.mkdir(parents=True)
    (sub_dir / "cortexbot.md").write_text(
        "# CortexBot\n\nEen zelflerende AI-agent gebouwd met Python en async.\n"
    )

    settings.knowledge_dir = knowledge_dir
    hippo = Hippocampus(settings, db)

    memories = await hippo.recall("cortexbot agent")
    file_memories = [m for m in memories if m.layer == "file"]
    assert len(file_memories) >= 1
    assert any("cortexbot" in m.id.lower() for m in file_memories)


def test_extract_relevant_section():
    """Relevante sectie wordt correct geextraheerd."""
    text = (
        "# Introductie\n\nDit is een lang document over van alles.\n\n"
        "# Python\n\nPython is geweldig voor AI development.\n"
        "Type hints maken code leesbaarder.\n\n"
        "# JavaScript\n\nJavaScript draait in de browser.\n"
    )

    section = Hippocampus._extract_relevant_section(text, ["python", "hints"], max_chars=200)
    assert "Python" in section
    assert "hints" in section.lower()
