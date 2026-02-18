"""Tests voor brain/cerebellum.py."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from cortexbot.brain.cerebellum import (
    Cerebellum,
    _cosine_similarity,
    _pack_embedding,
    _unpack_embedding,
)
from cortexbot.config import Settings
from cortexbot.models.types import CycleResult, LLMResponse
from cortexbot.store.database import Database


@pytest.fixture
def mock_llm() -> AsyncMock:
    llm = AsyncMock()
    llm.chat = AsyncMock()
    # Default: embed retourneert None (API niet beschikbaar)
    llm.embed = AsyncMock(return_value=None)
    return llm


@pytest.fixture
def cerebellum(db: Database, mock_llm: AsyncMock) -> Cerebellum:
    return Cerebellum(db, mock_llm, "test-model")


def _make_result(
    success: bool = True, tokens: int = 600, iterations: int = 3, errors: list[str] | None = None,
) -> CycleResult:
    return CycleResult(
        task_id="test123",
        success=success,
        response="Dit is een test antwoord",
        strategy="zero_shot",
        tier="light",
        risk_level="low",
        tokens_used=tokens,
        iterations=iterations,
        duration_ms=1500,
        errors=errors or [],
    )


async def test_reflect_generates_insight(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Backward compat: single insight formaat wordt nog steeds geparsed."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Korte taken werken beter met zero_shot", "category": "strategy", "importance": 0.6}',
        tokens_used=100,
    )

    insights = await cerebellum.reflect(_make_result(), "Schrijf een hallo wereld script")
    assert len(insights) == 1
    assert insights[0].category == "strategy"
    assert "zero_shot" in insights[0].content

    # Controleer dat het in de database staat
    rows = await db.query("insights")
    assert len(rows) == 1
    assert rows[0]["category"] == "strategy"


async def test_reflect_skips_trivial_tasks(cerebellum: Cerebellum, mock_llm: AsyncMock):
    # Te weinig tokens (onder 500 drempel)
    result = _make_result(tokens=100)
    insights = await cerebellum.reflect(result, "hoi")
    assert insights == []
    mock_llm.chat.assert_not_called()


async def test_reflect_skips_single_turn_no_errors(cerebellum: Cerebellum, mock_llm: AsyncMock):
    """Simpele single-turn zonder errors wordt overgeslagen."""
    result = _make_result(tokens=600, iterations=1, errors=[])
    insights = await cerebellum.reflect(result, "wat is Python?")
    assert insights == []
    mock_llm.chat.assert_not_called()


async def test_reflect_allows_single_turn_with_errors(cerebellum: Cerebellum, mock_llm: AsyncMock):
    """Single-turn met errors wordt WEL gereflecteerd."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Error handling verbeteren", "category": "error_prevention", "importance": 0.7}',
        tokens_used=80,
    )
    result = _make_result(tokens=600, iterations=1, errors=["TimeoutError"])
    insights = await cerebellum.reflect(result, "API aanroep")
    assert len(insights) == 1
    assert insights[0].category == "error_prevention"


async def test_reflect_multiple_insights(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Complexe cycles genereren meerdere insights."""
    mock_llm.chat.return_value = LLMResponse(
        content=json.dumps({"insights": [
            {"insight": "Gebruik list_dir voor directory orientatie", "category": "tools", "importance": 0.7},
            {"insight": "Beperk find scope om timeouts te voorkomen", "category": "error_prevention", "importance": 0.8},
            {"insight": "Begin bij bekende paden, niet bij /", "category": "efficiency", "importance": 0.6},
        ]}),
        tokens_used=150,
    )

    insights = await cerebellum.reflect(
        _make_result(iterations=14, tokens=400000, errors=["Timeout na 60 seconden"]),
        "Zoek voice berichten en converteer naar mp3",
    )
    assert len(insights) == 3
    categories = {i.category for i in insights}
    assert "tools" in categories
    assert "error_prevention" in categories
    assert "efficiency" in categories

    rows = await db.query("insights")
    assert len(rows) == 3


async def test_reflect_max_three_insights(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Maximaal 3 insights per reflectie, ook als LLM meer stuurt."""
    mock_llm.chat.return_value = LLMResponse(
        content=json.dumps({"insights": [
            {"insight": f"Les {i}", "category": "general", "importance": 0.5}
            for i in range(5)
        ]}),
        tokens_used=100,
    )

    insights = await cerebellum.reflect(_make_result(), "complexe taak")
    assert len(insights) == 3


async def test_reflect_handles_invalid_json(cerebellum: Cerebellum, mock_llm: AsyncMock):
    mock_llm.chat.return_value = LLMResponse(content="geen json", tokens_used=50)
    insights = await cerebellum.reflect(_make_result(), "test taak")
    assert insights == []


async def test_reflect_handles_skip_response(cerebellum: Cerebellum, mock_llm: AsyncMock):
    """LLM kan aangeven dat er niets nieuws te leren is."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"skip": true}',
        tokens_used=30,
    )
    insights = await cerebellum.reflect(_make_result(), "nog een taak")
    assert insights == []


async def test_reflect_sends_existing_insights_in_prompt(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Bestaande insights worden meegestuurd in de reflectie prompt."""
    # Voeg een bestaande insight toe
    await db.insert("insights", {
        "id": "existing1",
        "content": "Test-first werkt goed",
        "category": "strategy",
        "importance": 0.7,
        "access_count": 0,
    })

    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Nieuwe les", "category": "general", "importance": 0.5}',
        tokens_used=80,
    )
    await cerebellum.reflect(_make_result(), "complexe taak")

    # Check dat de prompt de bestaande insight bevat (index 1 = user message, 0 = system)
    call_args = mock_llm.chat.call_args
    messages = call_args[0][0]
    prompt_content = messages[1]["content"]
    assert "Test-first werkt goed" in prompt_content


async def test_get_relevant_insights(cerebellum: Cerebellum, db: Database):
    # Voeg wat insights toe
    await db.insert("insights", {
        "id": "ins1", "content": "Python scripts draaien sneller met light model",
        "category": "efficiency", "importance": 0.7, "access_count": 0,
    })
    await db.insert("insights", {
        "id": "ins2", "content": "Gebruik decompose voor complexe taken",
        "category": "strategy", "importance": 0.8, "access_count": 0,
    })

    insights = await cerebellum.get_relevant_insights("Python script schrijven")
    assert len(insights) >= 1
    assert any("Python" in i.content for i in insights)


async def test_get_relevant_insights_fallback(cerebellum: Cerebellum, db: Database):
    """Als geen keyword match, pak high-importance insights."""
    await db.insert("insights", {
        "id": "ins3", "content": "Altijd eerst risico checken",
        "category": "general", "importance": 0.9, "access_count": 5,
    })

    insights = await cerebellum.get_relevant_insights("xyzuniekzoekterm")
    assert len(insights) == 1
    assert "risico" in insights[0].content


async def test_record_feedback(cerebellum: Cerebellum, db: Database):
    await cerebellum.record_feedback("task1", rating=1, comment="goed gedaan")
    rows = await db.query("feedback")
    assert len(rows) == 1
    assert rows[0]["rating"] == 1
    assert rows[0]["comment"] == "goed gedaan"


async def test_feedback_clamps_rating(cerebellum: Cerebellum, db: Database):
    await cerebellum.record_feedback("task2", rating=5)
    rows = await db.query("feedback", where="task_id = 'task2'")
    assert rows[0]["rating"] == 1  # Geclampt naar max 1


async def test_get_stats(cerebellum: Cerebellum, db: Database):
    await db.insert("insights", {
        "id": "s1", "content": "test insight", "category": "general",
        "importance": 0.5, "access_count": 3,
    })
    await cerebellum.record_feedback("t1", rating=1)
    await cerebellum.record_feedback("t2", rating=-1)

    stats = await cerebellum.get_stats()
    assert stats["insights"] == 1
    assert stats["feedback_total"] == 2
    assert stats["feedback_positive"] == 1
    assert stats["feedback_negative"] == 1


async def test_cleanup_low_value(cerebellum: Cerebellum, db: Database):
    # Insert een low-importance insight met oude datum
    await db.execute(
        "INSERT INTO insights (id, content, category, importance, access_count, created_at) "
        "VALUES (?, ?, ?, ?, ?, datetime('now', '-60 days'))",
        ("old1", "oud en onbelangrijk", "general", 0.2, 0),
    )
    await db.insert("insights", {
        "id": "new1", "content": "nieuw en belangrijk", "category": "general",
        "importance": 0.8, "access_count": 0,
    })

    deleted = await cerebellum.cleanup_low_value()
    assert deleted == 1

    remaining = await db.query("insights")
    assert len(remaining) == 1
    assert remaining[0]["id"] == "new1"


async def test_importance_clamped(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Importance wordt geclampt tussen 0.1 en 0.9."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "test", "category": "general", "importance": 1.5}',
        tokens_used=50,
    )
    insights = await cerebellum.reflect(_make_result(), "taak")
    assert len(insights) == 1
    assert insights[0].importance == 0.9


# --- Cosine similarity tests ---


def test_cosine_similarity_identical():
    vec = [1.0, 2.0, 3.0]
    assert _cosine_similarity(vec, vec) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert _cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_empty():
    assert _cosine_similarity([], [1.0]) == 0.0
    assert _cosine_similarity([], []) == 0.0


def test_cosine_similarity_different_lengths():
    assert _cosine_similarity([1.0, 2.0], [1.0]) == 0.0


def test_cosine_similarity_zero_vector():
    assert _cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


# --- Pack/unpack tests ---


def test_pack_unpack_roundtrip():
    original = [0.1, 0.2, 0.3, 1.0, -0.5]
    blob = _pack_embedding(original)
    restored = _unpack_embedding(blob)
    assert len(restored) == len(original)
    for a, b in zip(original, restored):
        assert a == pytest.approx(b, abs=1e-6)


# --- Deduplicatie tests ---


async def test_store_insight_dedup_skips_similar(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Als een semantisch vergelijkbare insight bestaat, wordt de nieuwe overgeslagen."""
    embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
    # Sla bestaande insight op met embedding
    await db.insert("insights", {
        "id": "existing",
        "content": "Test-first strategie is effectief",
        "category": "strategy",
        "importance": 0.7,
        "access_count": 0,
        "applied_count": 0,
        "embedding": _pack_embedding(embedding),
    })

    # Nieuwe insight met (bijna) identieke embedding
    mock_llm.embed.return_value = embedding  # Exact gelijk = similarity 1.0
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Test-first aanpak werkt goed", "category": "strategy", "importance": 0.6}',
        tokens_used=80,
    )

    insights = await cerebellum.reflect(_make_result(), "refactoring taak")
    # Insight wordt wel gegenereerd door de LLM...
    assert len(insights) == 1
    # ...maar de bestaande werd ge-updatet in plaats van een nieuwe opgeslagen
    rows = await db.query("insights")
    assert len(rows) == 1  # Nog steeds 1
    assert rows[0]["access_count"] == 1  # Verhoogd


async def test_store_insight_allows_different(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Een wezenlijk andere insight wordt wel opgeslagen."""
    existing_emb = [1.0, 0.0, 0.0, 0.0, 0.0]
    new_emb = [0.0, 0.0, 0.0, 0.0, 1.0]  # Orthogonaal = similarity 0.0

    await db.insert("insights", {
        "id": "existing",
        "content": "Bestaande les",
        "category": "strategy",
        "importance": 0.7,
        "access_count": 0,
        "applied_count": 0,
        "embedding": _pack_embedding(existing_emb),
    })

    mock_llm.embed.return_value = new_emb
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Compleet andere les", "category": "efficiency", "importance": 0.5}',
        tokens_used=80,
    )

    await cerebellum.reflect(_make_result(), "andere taak")
    rows = await db.query("insights")
    assert len(rows) == 2  # Beide opgeslagen


async def test_store_insight_embed_failure_fallback(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Als embed() faalt, wordt insight opgeslagen zonder deduplicatie."""
    mock_llm.embed.return_value = None  # API down
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Fallback les", "category": "general", "importance": 0.5}',
        tokens_used=80,
    )

    insights = await cerebellum.reflect(_make_result(), "taak zonder embed")
    assert len(insights) == 1

    rows = await db.query("insights")
    assert len(rows) == 1
    assert rows[0]["embedding"] is None  # Geen embedding opgeslagen


# --- Semantic retrieval tests ---


async def test_get_insights_semantic_retrieval(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Embedding-based retrieval vindt semantisch relevante insights."""
    api_emb = [0.9, 0.1, 0.0, 0.0, 0.0]
    await db.insert("insights", {
        "id": "api1", "content": "REST APIs werken beter met duidelijke resource naming",
        "category": "quality", "importance": 0.7, "access_count": 0, "applied_count": 0,
        "embedding": _pack_embedding(api_emb),
    })
    test_emb = [0.0, 0.0, 0.0, 0.9, 0.1]
    await db.insert("insights", {
        "id": "test1", "content": "Unit tests moeten geisoleerd zijn",
        "category": "strategy", "importance": 0.8, "access_count": 0, "applied_count": 0,
        "embedding": _pack_embedding(test_emb),
    })

    mock_llm.embed.return_value = [0.85, 0.15, 0.0, 0.0, 0.0]
    insights = await cerebellum.get_relevant_insights("bouw een REST API")
    assert len(insights) >= 1
    assert insights[0].id == "api1"


async def test_get_insights_falls_back_to_keywords(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Als embed() None retourneert, valt terug op keyword matching."""
    await db.insert("insights", {
        "id": "kw1", "content": "Python list comprehensions zijn sneller",
        "category": "efficiency", "importance": 0.6, "access_count": 0, "applied_count": 0,
    })
    mock_llm.embed.return_value = None
    insights = await cerebellum.get_relevant_insights("Python script optimaliseren")
    assert len(insights) >= 1
    assert any("Python" in i.content for i in insights)


async def test_get_insights_filters_low_similarity(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Insights met lage similarity (< 0.3) worden uitgefilterd door embedding retrieval."""
    await db.insert("insights", {
        "id": "orth1", "content": "Compleet ongerelateerd onderwerp hier",
        "category": "general", "importance": 0.9, "access_count": 0, "applied_count": 0,
        "embedding": _pack_embedding([0.0, 0.0, 1.0, 0.0, 0.0]),
    })
    mock_llm.embed.return_value = [1.0, 0.0, 0.0, 0.0, 0.0]
    # Embedding retrieval geeft 0 resultaten (orthogonaal, similarity=0 < 0.3)
    # Maar keyword fallback kan nog matchen, dus we testen specifiek de embedding path
    insights = await cerebellum._get_insights_by_embedding(
        [1.0, 0.0, 0.0, 0.0, 0.0], limit=3
    )
    assert len(insights) == 0


# --- Applied count / feedback loop tests ---


async def test_update_applied_success(cerebellum: Cerebellum, db: Database):
    """Bij succes: increment applied_count en boost importance."""
    await db.insert("insights", {
        "id": "app1", "content": "Test insight",
        "category": "general", "importance": 0.5, "access_count": 0, "applied_count": 0,
    })
    await cerebellum.update_applied(["app1"], success=True)

    rows = await db.query("insights", where="id = 'app1'")
    assert rows[0]["applied_count"] == 1
    assert rows[0]["importance"] == pytest.approx(0.52)


async def test_update_applied_failure(cerebellum: Cerebellum, db: Database):
    """Bij falen: decay importance."""
    await db.insert("insights", {
        "id": "app2", "content": "Test insight",
        "category": "general", "importance": 0.5, "access_count": 0, "applied_count": 0,
    })
    await cerebellum.update_applied(["app2"], success=False)

    rows = await db.query("insights", where="id = 'app2'")
    assert rows[0]["applied_count"] == 0
    assert rows[0]["importance"] == pytest.approx(0.49)


async def test_update_applied_clamps_importance(cerebellum: Cerebellum, db: Database):
    """Importance wordt geclampt op 0.95 (max) en 0.1 (min)."""
    await db.insert("insights", {
        "id": "max1", "content": "Bijna max",
        "category": "general", "importance": 0.94, "access_count": 0, "applied_count": 0,
    })
    await db.insert("insights", {
        "id": "min1", "content": "Bijna min",
        "category": "general", "importance": 0.1, "access_count": 0, "applied_count": 0,
    })

    await cerebellum.update_applied(["max1"], success=True)
    await cerebellum.update_applied(["min1"], success=False)

    max_row = await db.query("insights", where="id = 'max1'")
    assert max_row[0]["importance"] == pytest.approx(0.95)

    min_row = await db.query("insights", where="id = 'min1'")
    assert min_row[0]["importance"] == pytest.approx(0.1)


async def test_update_applied_empty_list(cerebellum: Cerebellum, db: Database):
    """Lege lijst doet niets."""
    await cerebellum.update_applied([], success=True)


# --- Curator tests ---


async def _insert_insight(db: Database, id: str, content: str, importance: float = 0.5,
                          access_count: int = 0, applied_count: int = 0) -> None:
    """Helper om een insight in te voegen voor curator tests."""
    await db.insert("insights", {
        "id": id, "content": content, "category": "general",
        "importance": importance, "access_count": access_count,
        "applied_count": applied_count,
    })


async def test_curate_insights_empty_database(cerebellum: Cerebellum, db: Database):
    """Curator op lege database retourneert lege stats."""
    stats = await cerebellum.curate_insights()
    assert stats["batches"] == 0
    assert stats["deleted"] == 0
    assert stats["improved"] == 0
    assert stats["merged"] == 0


async def test_curate_insights_keep(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """KEEP actie laat insight onaangetast."""
    await _insert_insight(db, "k1", "Goede insight", importance=0.7)

    mock_llm.chat.return_value = LLMResponse(
        content='{"actions": [{"id": "k1", "action": "KEEP"}]}',
        tokens_used=50,
    )

    stats = await cerebellum.curate_insights()
    assert stats["kept"] == 1
    assert stats["deleted"] == 0

    rows = await db.query("insights")
    assert len(rows) == 1
    assert rows[0]["content"] == "Goede insight"


async def test_curate_insights_delete(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """DELETE actie verwijdert de insight."""
    await _insert_insight(db, "d1", "Misleidende insight", importance=0.3)

    mock_llm.chat.return_value = LLMResponse(
        content='{"actions": [{"id": "d1", "action": "DELETE", "reason": "misleidend"}]}',
        tokens_used=50,
    )

    stats = await cerebellum.curate_insights()
    assert stats["deleted"] == 1

    rows = await db.query("insights")
    assert len(rows) == 0


async def test_curate_insights_improve(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """IMPROVE actie wijzigt content, importance en embedding."""
    await _insert_insight(db, "i1", "Vage insight", importance=0.3)

    mock_llm.chat.return_value = LLMResponse(
        content='{"actions": [{"id": "i1", "action": "IMPROVE", "new_content": "Specifieke verbeterde insight", "new_importance": 0.6, "reason": "te vaag"}]}',
        tokens_used=50,
    )
    mock_llm.embed.return_value = [0.1, 0.2, 0.3]

    stats = await cerebellum.curate_insights()
    assert stats["improved"] == 1

    rows = await db.query("insights", where="id = 'i1'")
    assert rows[0]["content"] == "Specifieke verbeterde insight"
    assert rows[0]["importance"] == pytest.approx(0.6)
    assert rows[0]["embedding"] is not None


async def test_curate_insights_merge(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """MERGE combineert twee insights tot een nieuwe."""
    await _insert_insight(db, "m1", "Insight A", importance=0.5, access_count=3, applied_count=1)
    await _insert_insight(db, "m2", "Insight B", importance=0.6, access_count=2, applied_count=2)

    mock_llm.chat.return_value = LLMResponse(
        content='{"actions": [{"id": "m1", "action": "MERGE", "merge_with": ["m2"], "merged_content": "Gecombineerde insight A+B", "merged_importance": 0.7, "reason": "overlap"}]}',
        tokens_used=50,
    )
    mock_llm.embed.return_value = [0.5, 0.5, 0.0]

    stats = await cerebellum.curate_insights()
    assert stats["merged"] == 2  # Beide originelen geteld

    rows = await db.query("insights")
    assert len(rows) == 1
    assert rows[0]["content"] == "Gecombineerde insight A+B"
    assert rows[0]["importance"] == pytest.approx(0.7)
    assert rows[0]["access_count"] == 5  # 3 + 2
    assert rows[0]["applied_count"] == 3  # 1 + 2


async def test_curate_insights_invalid_id_ignored(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Acties met onbekende ID's worden genegeerd."""
    await _insert_insight(db, "v1", "Valide insight", importance=0.5)

    mock_llm.chat.return_value = LLMResponse(
        content='{"actions": [{"id": "v1", "action": "KEEP"}, {"id": "nope", "action": "DELETE", "reason": "test"}]}',
        tokens_used=50,
    )

    stats = await cerebellum.curate_insights()
    assert stats["kept"] == 1
    assert stats["deleted"] == 0  # "nope" bestaat niet in batch

    rows = await db.query("insights")
    assert len(rows) == 1


async def test_curate_insights_invalid_json(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Ongeldige JSON van LLM crasht niet, batch wordt geskipt."""
    await _insert_insight(db, "j1", "Test insight", importance=0.5)

    mock_llm.chat.return_value = LLMResponse(
        content="dit is geen json",
        tokens_used=20,
    )

    stats = await cerebellum.curate_insights()
    assert stats["batches"] == 0  # Batch geskipt vanwege parse error

    # Insight is onaangetast
    rows = await db.query("insights")
    assert len(rows) == 1


async def test_curate_insights_merge_cross_batch_rejected(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """MERGE met ID buiten de batch wordt geweigerd."""
    await _insert_insight(db, "cb1", "Insight in batch", importance=0.5)
    # cb_other zou in een andere batch zitten (maar we gebruiken batch_size=1)

    mock_llm.chat.return_value = LLMResponse(
        content='{"actions": [{"id": "cb1", "action": "MERGE", "merge_with": ["cb_other"], "merged_content": "Merged", "merged_importance": 0.6, "reason": "overlap"}]}',
        tokens_used=50,
    )

    stats = await cerebellum.curate_insights(batch_size=1)
    assert stats["merged"] == 0  # Geweigerd: cb_other niet in batch

    rows = await db.query("insights")
    assert len(rows) == 1
    assert rows[0]["id"] == "cb1"


async def test_curate_insights_improve_without_content_skipped(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """IMPROVE zonder new_content wordt geskipt."""
    await _insert_insight(db, "nc1", "Insight zonder verbetering", importance=0.4)

    mock_llm.chat.return_value = LLMResponse(
        content='{"actions": [{"id": "nc1", "action": "IMPROVE", "new_importance": 0.7, "reason": "beter"}]}',
        tokens_used=50,
    )

    stats = await cerebellum.curate_insights()
    assert stats["improved"] == 0

    rows = await db.query("insights", where="id = 'nc1'")
    assert rows[0]["content"] == "Insight zonder verbetering"  # Ongewijzigd


async def test_curate_insights_importance_clamped(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Importance in IMPROVE wordt geclampt op 0.1-0.9."""
    await _insert_insight(db, "cl1", "Clamp test", importance=0.5)

    mock_llm.chat.return_value = LLMResponse(
        content='{"actions": [{"id": "cl1", "action": "IMPROVE", "new_content": "Beter", "new_importance": 1.5, "reason": "test"}]}',
        tokens_used=50,
    )
    mock_llm.embed.return_value = None

    stats = await cerebellum.curate_insights()
    assert stats["improved"] == 1

    rows = await db.query("insights", where="id = 'cl1'")
    assert rows[0]["importance"] == pytest.approx(0.9)


# --- Dedup merge tests ---


async def test_store_insight_merges_duplicate_higher_importance(
    cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database,
):
    """Bij overlap >0.85 en hogere importance: neem nieuwe formulering over."""
    embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
    await db.insert("insights", {
        "id": "existing",
        "content": "Oude formulering",
        "category": "strategy",
        "importance": 0.5,
        "access_count": 3,
        "applied_count": 2,
        "embedding": _pack_embedding(embedding),
    })

    # Nieuwe insight met hogere importance en identieke embedding
    mock_llm.embed.return_value = embedding
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Betere formulering", "category": "strategy", "importance": 0.7}',
        tokens_used=80,
    )

    await cerebellum.reflect(_make_result(), "taak")

    rows = await db.query("insights")
    assert len(rows) == 1
    assert rows[0]["content"] == "Betere formulering"
    assert rows[0]["importance"] == 0.7
    assert rows[0]["access_count"] == 4  # 3 + 1
    assert rows[0]["applied_count"] == 2  # 2 + 0 (nieuw insight heeft 0)


async def test_store_insight_merges_duplicate_lower_importance(
    cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database,
):
    """Bij overlap >0.85 en lagere importance: behoud oude formulering, merge counts."""
    embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
    await db.insert("insights", {
        "id": "existing",
        "content": "Betere bestaande formulering",
        "category": "strategy",
        "importance": 0.8,
        "access_count": 5,
        "applied_count": 3,
        "embedding": _pack_embedding(embedding),
    })

    mock_llm.embed.return_value = embedding
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Mindere formulering", "category": "strategy", "importance": 0.6}',
        tokens_used=80,
    )

    await cerebellum.reflect(_make_result(), "taak")

    rows = await db.query("insights")
    assert len(rows) == 1
    assert rows[0]["content"] == "Betere bestaande formulering"  # Ongewijzigd
    assert rows[0]["access_count"] == 6  # 5 + 1


# --- Decay tests ---


async def test_apply_decay_reduces_importance(cerebellum: Cerebellum, db: Database):
    """Decay vermindert importance met factor 0.995."""
    await db.insert("insights", {
        "id": "d1", "content": "Test", "category": "general",
        "importance": 0.8, "access_count": 0, "applied_count": 0,
    })

    result = await cerebellum.apply_decay()
    assert result is True

    rows = await db.query("insights", where="id = 'd1'")
    assert rows[0]["importance"] == pytest.approx(0.8 * 0.995, abs=1e-6)


async def test_apply_decay_floor(cerebellum: Cerebellum, db: Database):
    """Decay stopt bij floor van 0.10."""
    await db.insert("insights", {
        "id": "d2", "content": "Test", "category": "general",
        "importance": 0.10, "access_count": 0, "applied_count": 0,
    })

    await cerebellum.apply_decay()

    rows = await db.query("insights", where="id = 'd2'")
    assert rows[0]["importance"] == pytest.approx(0.10)


async def test_apply_decay_24h_idempotent(cerebellum: Cerebellum, db: Database):
    """Tweede decay call binnen 24h wordt overgeslagen."""
    await db.insert("insights", {
        "id": "d3", "content": "Test", "category": "general",
        "importance": 0.8, "access_count": 0, "applied_count": 0,
    })

    first = await cerebellum.apply_decay()
    assert first is True

    second = await cerebellum.apply_decay()
    assert second is False

    # Importance is maar 1x gedecayed
    rows = await db.query("insights", where="id = 'd3'")
    assert rows[0]["importance"] == pytest.approx(0.8 * 0.995, abs=1e-6)


async def test_apply_decay_skips_promoted(cerebellum: Cerebellum, db: Database):
    """Gepromoveerde insights worden niet gedecayed."""
    await db.insert("insights", {
        "id": "dp1", "content": "Promoted", "category": "general",
        "importance": 0.9, "access_count": 0, "applied_count": 15,
    })
    await db.execute(
        "UPDATE insights SET promoted_to_cbs = 'some-rule' WHERE id = 'dp1'"
    )

    await cerebellum.apply_decay()

    rows = await db.query("insights", where="id = 'dp1'")
    assert rows[0]["importance"] == pytest.approx(0.9)  # Ongewijzigd


# --- Diversity slot tests ---


async def test_get_insights_diversity_slots(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Diversiteits-slots retourneren insights uit verschillende categorieen."""
    # Insert insights met verschillende categorieen
    emb_a = [0.9, 0.1, 0.0, 0.0, 0.0]
    emb_b = [0.85, 0.15, 0.0, 0.0, 0.0]
    emb_c = [0.8, 0.2, 0.0, 0.0, 0.0]

    await db.insert("insights", {
        "id": "div1", "content": "Efficiency tip A",
        "category": "efficiency", "importance": 0.8, "access_count": 0,
        "applied_count": 0, "embedding": _pack_embedding(emb_a),
    })
    await db.insert("insights", {
        "id": "div2", "content": "Nog een efficiency tip",
        "category": "efficiency", "importance": 0.7, "access_count": 0,
        "applied_count": 0, "embedding": _pack_embedding(emb_b),
    })
    await db.insert("insights", {
        "id": "div3", "content": "Strategie tip",
        "category": "strategy", "importance": 0.6, "access_count": 0,
        "applied_count": 0, "embedding": _pack_embedding(emb_c),
    })

    # Query embedding die dicht bij alle drie ligt
    mock_llm.embed.return_value = [0.88, 0.12, 0.0, 0.0, 0.0]

    insights = await cerebellum.get_relevant_insights("optimaliseer dit", limit=3)
    assert len(insights) >= 2  # Minimaal 2 (slot 1 + slot 2)

    # Slot 2 moet een andere categorie zijn dan slot 1
    if len(insights) >= 2:
        categories = [i.category for i in insights]
        assert len(set(categories[:2])) == 2  # Eerste twee zijn verschillende categorieen


async def test_get_insights_excludes_promoted(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Gepromoveerde insights worden niet meer geselecteerd."""
    emb = [0.9, 0.1, 0.0, 0.0, 0.0]
    await db.insert("insights", {
        "id": "prom1", "content": "Gepromoveerde insight",
        "category": "general", "importance": 0.9, "access_count": 0,
        "applied_count": 20, "embedding": _pack_embedding(emb),
    })
    await db.execute("UPDATE insights SET promoted_to_cbs = 'rule-1' WHERE id = 'prom1'")

    mock_llm.embed.return_value = [0.9, 0.1, 0.0, 0.0, 0.0]
    insights = await cerebellum._get_insights_by_embedding(
        [0.9, 0.1, 0.0, 0.0, 0.0], limit=3
    )
    assert len(insights) == 0


# --- Promotie pipeline tests ---


async def test_check_promotions_no_cbs_context(cerebellum: Cerebellum, db: Database):
    """Zonder CBS context retourneert promotie lege stats."""
    stats = await cerebellum.check_promotions()
    assert stats["promoted"] == 0


async def test_check_promotions_threshold(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database, tmp_path):
    """Alleen insights met voldoende applied_count en importance worden geëvalueerd."""
    from cortexbot.brain.cbs.registry import FlowRegistry

    cbs_dir = tmp_path / "cbs"
    cbs_dir.mkdir()
    registry = FlowRegistry(cbs_dir)
    registry.load()
    cerebellum.set_cbs_context(cbs_dir, registry)

    # Insight onder threshold
    await db.insert("insights", {
        "id": "low1", "content": "Niet genoeg toegepast",
        "category": "general", "importance": 0.5, "access_count": 5, "applied_count": 3,
    })

    stats = await cerebellum.check_promotions()
    assert stats["promoted"] == 0
    mock_llm.chat.assert_not_called()


async def test_check_promotions_creates_yaml(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database, tmp_path):
    """Goedgekeurde promotie maakt YAML en logt in database."""
    from cortexbot.brain.cbs.registry import FlowRegistry

    cbs_dir = tmp_path / "cbs"
    cbs_dir.mkdir()
    registry = FlowRegistry(cbs_dir)
    registry.load()
    cerebellum.set_cbs_context(cbs_dir, registry)

    await db.insert("insights", {
        "id": "promo1", "content": "Altijd sandbox pad gebruiken voor file operaties",
        "category": "tools", "importance": 0.90, "access_count": 50,
        "applied_count": 25,
    })

    mock_llm.chat.return_value = LLMResponse(
        content='{"approve": true, "rule_prompt": "Gebruik altijd het sandbox pad voor alle file operaties.", "reason": "breed toepasbaar"}',
        tokens_used=100,
    )

    stats = await cerebellum.check_promotions()
    assert stats["promoted"] == 1

    # Check YAML
    promoted_dir = cbs_dir / "promoted"
    yaml_files = list(promoted_dir.glob("insight-*.yaml"))
    assert len(yaml_files) == 1

    # Check database
    rows = await db.query("insights", where="id = 'promo1'")
    assert rows[0]["promoted_to_cbs"] is not None

    promotions = await db.query("insight_promotions")
    assert len(promotions) == 1
    assert promotions[0]["insight_id"] == "promo1"


async def test_check_promotions_llm_rejects(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database, tmp_path):
    """LLM afwijzing laat insight ongepromoveerd."""
    from cortexbot.brain.cbs.registry import FlowRegistry

    cbs_dir = tmp_path / "cbs"
    cbs_dir.mkdir()
    registry = FlowRegistry(cbs_dir)
    registry.load()
    cerebellum.set_cbs_context(cbs_dir, registry)

    await db.insert("insights", {
        "id": "rej1", "content": "Te specifiek voor promotie",
        "category": "general", "importance": 0.85, "access_count": 30,
        "applied_count": 20,
    })

    mock_llm.chat.return_value = LLMResponse(
        content='{"approve": false, "reason": "te specifiek voor 1 use case"}',
        tokens_used=80,
    )

    stats = await cerebellum.check_promotions()
    assert stats["rejected"] == 1
    assert stats["promoted"] == 0

    rows = await db.query("insights", where="id = 'rej1'")
    assert rows[0]["promoted_to_cbs"] is None  # Nog steeds null


async def test_check_promotions_cleans_duplicates(
    cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database, tmp_path,
):
    """Na promotie worden semantische duplicaten verwijderd."""
    from cortexbot.brain.cbs.registry import FlowRegistry

    cbs_dir = tmp_path / "cbs"
    cbs_dir.mkdir()
    registry = FlowRegistry(cbs_dir)
    registry.load()
    cerebellum.set_cbs_context(cbs_dir, registry)

    emb = [0.9, 0.1, 0.0, 0.0, 0.0]
    # Kandidaat voor promotie
    await db.insert("insights", {
        "id": "cand1", "content": "Sandbox pad gebruiken",
        "category": "tools", "importance": 0.90, "access_count": 50,
        "applied_count": 25, "embedding": _pack_embedding(emb),
    })
    # Duplicaat (bijna zelfde embedding)
    await db.insert("insights", {
        "id": "dup1", "content": "Gebruik sandbox pad",
        "category": "tools", "importance": 0.60, "access_count": 5,
        "applied_count": 2, "embedding": _pack_embedding(emb),
    })

    mock_llm.chat.return_value = LLMResponse(
        content='{"approve": true, "rule_prompt": "Gebruik sandbox.", "reason": "goed"}',
        tokens_used=80,
    )

    stats = await cerebellum.check_promotions()
    assert stats["promoted"] == 1
    assert stats["cleaned"] == 1

    # dup1 moet verwijderd zijn
    rows = await db.query("insights", where="id = 'dup1'")
    assert len(rows) == 0


async def test_curate_insights_mixed_actions(cerebellum: Cerebellum, mock_llm: AsyncMock, db: Database):
    """Meerdere actietypes in een batch."""
    await _insert_insight(db, "mx1", "Keep deze", importance=0.8)
    await _insert_insight(db, "mx2", "Delete deze", importance=0.2)
    await _insert_insight(db, "mx3", "Improve deze", importance=0.4)

    mock_llm.chat.return_value = LLMResponse(
        content=json.dumps({"actions": [
            {"id": "mx1", "action": "KEEP"},
            {"id": "mx2", "action": "DELETE", "reason": "misleidend"},
            {"id": "mx3", "action": "IMPROVE", "new_content": "Verbeterde versie", "new_importance": 0.6, "reason": "te vaag"},
        ]}),
        tokens_used=80,
    )
    mock_llm.embed.return_value = None

    stats = await cerebellum.curate_insights()
    assert stats["kept"] == 1
    assert stats["deleted"] == 1
    assert stats["improved"] == 1

    rows = await db.query("insights", order_by="importance DESC")
    assert len(rows) == 2
    ids = {r["id"] for r in rows}
    assert "mx1" in ids
    assert "mx3" in ids
    assert "mx2" not in ids
