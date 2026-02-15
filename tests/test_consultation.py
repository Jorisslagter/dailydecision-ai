"""Tests voor ConsultationEngine en stall recovery."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from cortexbot.brain.consultation import (
    ConsultationEngine,
    ConsultationResult,
    Opinion,
    _majority_vote,
    _parse_json_response,
    _sanitize_input,
)
from cortexbot.brain.progress import ProgressTracker
from cortexbot.config import Settings


@pytest.fixture
def consultation(settings: Settings) -> ConsultationEngine:
    llm = AsyncMock()
    return ConsultationEngine(llm=llm, settings=settings)


# --- ProgressTracker uitbreiding ---


class TestProgressTrackerExtension:
    def test_get_recent_calls_empty(self):
        tracker = ProgressTracker()
        assert tracker.get_recent_calls() == []

    def test_get_recent_calls_records(self):
        tracker = ProgressTracker()
        tracker.record("write_file", {"path": "/tmp/a.txt", "content": "hello"})
        tracker.record("read_file", {"path": "/tmp/b.txt"})
        calls = tracker.get_recent_calls(limit=5)
        assert len(calls) == 2
        assert calls[0] == ("write_file", {"path": "/tmp/a.txt", "content": "hello"})
        assert calls[1] == ("read_file", {"path": "/tmp/b.txt"})

    def test_get_recent_calls_limit(self):
        tracker = ProgressTracker()
        for i in range(10):
            tracker.record("tool", {"i": i})
        calls = tracker.get_recent_calls(limit=3)
        assert len(calls) == 3
        assert calls[0][1]["i"] == 7

    def test_reset_clears_raw_calls(self):
        tracker = ProgressTracker()
        tracker.record("tool", {"a": 1})
        tracker.reset()
        assert tracker.get_recent_calls() == []
        assert not tracker.is_stalled()


# --- Hulpfuncties ---


class TestSanitizeInput:
    def test_basic_trim(self):
        assert _sanitize_input("hello world", 5) == "hello"

    def test_removes_null_bytes(self):
        assert _sanitize_input("hello\x00world", 100) == "helloworld"

    def test_preserves_newlines(self):
        assert _sanitize_input("line1\nline2", 100) == "line1\nline2"


class TestParseJsonResponse:
    def test_plain_json(self):
        result = _parse_json_response('{"key": "value"}')
        assert result == {"key": "value"}

    def test_markdown_wrapped(self):
        result = _parse_json_response('```json\n{"key": "value"}\n```')
        assert result == {"key": "value"}

    def test_json_in_text(self):
        result = _parse_json_response('Here is the result: {"key": "value"} done.')
        assert result == {"key": "value"}

    def test_invalid_json(self):
        result = _parse_json_response("not json at all")
        assert result == {}

    def test_empty_string(self):
        result = _parse_json_response("")
        assert result == {}


class TestMajorityVote:
    def test_unanimous_retry(self):
        opinions = [
            Opinion(model="a", focus="f", analysis="", recommended_action="retry", confidence=0.8, suggestion="Do X"),
            Opinion(model="b", focus="f", analysis="", recommended_action="retry", confidence=0.7, suggestion="Do Y"),
        ]
        result = _majority_vote(opinions)
        assert result.recommended_action == "retry"
        assert result.confidence == pytest.approx(0.75)

    def test_split_vote(self):
        opinions = [
            Opinion(model="a", focus="f", analysis="", recommended_action="retry", confidence=0.9, suggestion="X"),
            Opinion(model="b", focus="f", analysis="", recommended_action="abort", confidence=0.6, suggestion="Y"),
            Opinion(model="c", focus="f", analysis="", recommended_action="retry", confidence=0.7, suggestion="Z"),
        ]
        result = _majority_vote(opinions)
        assert result.recommended_action == "retry"

    def test_empty_opinions(self):
        result = _majority_vote([])
        assert result.recommended_action == "abort"


# --- ConsultationEngine ---


class TestConsultationEngine:
    @pytest.mark.asyncio
    async def test_consult_no_models(self, consultation: ConsultationEngine):
        result = await consultation.consult("ctx", "question", {})
        assert isinstance(result, ConsultationResult)
        assert result.opinions == []

    @pytest.mark.asyncio
    async def test_consult_single_model(self, settings: Settings):
        mock_llm = AsyncMock()

        # Opinion response
        opinion_response = AsyncMock()
        opinion_response.content = '{"analysis": "Root cause found", "recommended_action": "retry", "confidence": 0.8, "suggestion": "Try different path"}'
        opinion_response.tokens_used = 100
        opinion_response.cost_usd = 0.01

        # Aggregatie response
        agg_response = AsyncMock()
        agg_response.content = '{"recommended_action": "retry", "summary": "Try different path", "confidence": 0.8}'
        agg_response.tokens_used = 50
        agg_response.cost_usd = 0.005

        mock_llm.chat = AsyncMock(side_effect=[opinion_response, agg_response])

        engine = ConsultationEngine(llm=mock_llm, settings=settings)
        result = await engine.consult(
            context="Agent zit vast",
            question="Hoe verder?",
            models_with_focus={"model-a": "root cause"},
        )

        assert result.recommended_action == "retry"
        assert len(result.opinions) == 1
        assert result.opinions[0].confidence == pytest.approx(0.8)
        assert result.total_tokens == 150

    @pytest.mark.asyncio
    async def test_consult_handles_model_failure(self, settings: Settings):
        mock_llm = AsyncMock()
        mock_llm.chat = AsyncMock(side_effect=Exception("API error"))

        engine = ConsultationEngine(llm=mock_llm, settings=settings)
        result = await engine.consult(
            context="ctx",
            question="q",
            models_with_focus={"model-a": "focus"},
        )

        # Moet graceful falen
        assert result.recommended_action == "abort"
        assert len(result.opinions) == 0

    @pytest.mark.asyncio
    async def test_consult_handles_invalid_json(self, settings: Settings):
        mock_llm = AsyncMock()
        response = AsyncMock()
        response.content = "Dit is geen JSON maar gewoon tekst met advies."
        response.tokens_used = 80
        response.cost_usd = 0.008

        # Aggregatie
        agg_response = AsyncMock()
        agg_response.content = '{"recommended_action": "abort", "summary": "Onduidelijk", "confidence": 0.3}'
        agg_response.tokens_used = 40
        agg_response.cost_usd = 0.004

        mock_llm.chat = AsyncMock(side_effect=[response, agg_response])

        engine = ConsultationEngine(llm=mock_llm, settings=settings)
        result = await engine.consult(
            context="ctx", question="q",
            models_with_focus={"model-a": "focus"},
        )

        # Moet een opinion hebben met fallback waarden (0.5 = default bij ongeparseerde JSON)
        assert len(result.opinions) == 1
        assert result.opinions[0].confidence == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_consult_timeout(self, settings: Settings):
        """Test dat een trage model niet de hele consultatie blokkeert."""
        mock_llm = AsyncMock()

        async def slow_chat(*args, **kwargs):
            await asyncio.sleep(60)  # Langer dan timeout

        mock_llm.chat = slow_chat

        engine = ConsultationEngine(llm=mock_llm, settings=settings)

        with patch("cortexbot.brain.consultation._CONSULTATION_TIMEOUT", 0.1):
            result = await engine.consult(
                context="ctx", question="q",
                models_with_focus={"model-a": "focus"},
            )

        assert result.recommended_action == "abort"
