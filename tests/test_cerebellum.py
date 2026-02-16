"""Tests voor brain/cerebellum.py."""

from __future__ import annotations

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
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Korte taken werken beter met zero_shot", "category": "strategy", "importance": 0.6}',
        tokens_used=100,
    )

    insight = await cerebellum.reflect(_make_result(), "Schrijf een hallo wereld script")
    assert insight is not None
    assert insight.category == "strategy"
    assert "zero_shot" in insight.content

    # Controleer dat het in de database staat
    rows = await db.query("insights")
    assert len(rows) == 1
    assert rows[0]["category"] == "strategy"


async def test_reflect_skips_trivial_tasks(cerebellum: Cerebellum, mock_llm: AsyncMock):
    # Te weinig tokens (onder 500 drempel)
    result = _make_result(tokens=100)
    insight = await cerebellum.reflect(result, "hoi")
    assert insight is None
    mock_llm.chat.assert_not_called()


async def test_reflect_skips_single_turn_no_errors(cerebellum: Cerebellum, mock_llm: AsyncMock):
    """Simpele single-turn zonder errors wordt overgeslagen."""
    result = _make_result(tokens=600, iterations=1, errors=[])
    insight = await cerebellum.reflect(result, "wat is Python?")
    assert insight is None
    mock_llm.chat.assert_not_called()


async def test_reflect_allows_single_turn_with_errors(cerebellum: Cerebellum, mock_llm: AsyncMock):
    """Single-turn met errors wordt WEL gereflecteerd."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"insight": "Error handling verbeteren", "category": "error_prevention", "importance": 0.7}',
        tokens_used=80,
    )
    result = _make_result(tokens=600, iterations=1, errors=["TimeoutError"])
    insight = await cerebellum.reflect(result, "API aanroep")
    assert insight is not None
    assert insight.category == "error_prevention"


async def test_reflect_handles_invalid_json(cerebellum: Cerebellum, mock_llm: AsyncMock):
    mock_llm.chat.return_value = LLMResponse(content="geen json", tokens_used=50)
    insight = await cerebellum.reflect(_make_result(), "test taak")
    assert insight is None


async def test_reflect_handles_skip_response(cerebellum: Cerebellum, mock_llm: AsyncMock):
    """LLM kan aangeven dat er niets nieuws te leren is."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"skip": true}',
        tokens_used=30,
    )
    insight = await cerebellum.reflect(_make_result(), "nog een taak")
    assert insight is None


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
    insight = await cerebellum.reflect(_make_result(), "taak")
    assert insight is not None
    assert insight.importance == 0.9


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

    insight = await cerebellum.reflect(_make_result(), "refactoring taak")
    # Insight wordt wel gegenereerd door de LLM...
    assert insight is not None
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

    insight = await cerebellum.reflect(_make_result(), "taak zonder embed")
    assert insight is not None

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
