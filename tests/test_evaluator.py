"""Tests voor brain/evaluator.py."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from cortexbot.brain.evaluator import EvaluationResult, ResponseEvaluator
from cortexbot.models.types import LLMResponse


@pytest.fixture
def mock_llm() -> AsyncMock:
    llm = AsyncMock()
    llm.chat = AsyncMock()
    return llm


@pytest.fixture
def evaluator(mock_llm: AsyncMock) -> ResponseEvaluator:
    return ResponseEvaluator(mock_llm, "test-model")


async def test_capability_gap_detected(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Evaluator herkent een niet-helpend antwoord en retourneert gap info."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"is_helpful": false, "gap_type": "parse_failure", "reason": "Kan geen .docx bestanden lezen"}',
        tokens_used=80,
        cost_usd=0.001,
    )

    result = await evaluator.evaluate(
        task="Lees dit Word document en vat samen",
        response="Sorry, ik kan geen .docx bestanden verwerken.",
        iterations=1,
        errors=[],
    )

    assert not result.is_helpful
    assert result.gap_type == "parse_failure"
    assert "docx" in result.gap_reason.lower()
    assert result.tokens_used == 80
    assert result.cost_usd == 0.001


async def test_helpful_response_recognized(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Evaluator herkent een helpend antwoord."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"is_helpful": true}',
        tokens_used=50,
        cost_usd=0.0005,
    )

    result = await evaluator.evaluate(
        task="Wat is 2 + 2?",
        response="Dat is 4.",
        iterations=1,
        errors=[],
    )

    assert result.is_helpful
    assert result.gap_type == ""
    assert result.gap_reason == ""
    assert result.tokens_used == 50


async def test_json_parse_error_assumes_helpful(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Bij kapotte JSON van de LLM wordt is_helpful=True aangenomen."""
    mock_llm.chat.return_value = LLMResponse(
        content="dit is geen json {{{",
        tokens_used=30,
    )

    result = await evaluator.evaluate(
        task="Doe iets",
        response="Hier is je antwoord.",
        iterations=1,
        errors=[],
    )

    assert result.is_helpful


async def test_empty_response_skips_evaluation(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Lege response wordt overgeslagen (geen LLM call)."""
    result = await evaluator.evaluate(
        task="Doe iets",
        response="",
        iterations=1,
        errors=[],
    )

    assert result.is_helpful
    mock_llm.chat.assert_not_called()


async def test_whitespace_only_response_skips(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Alleen-whitespace response wordt overgeslagen."""
    result = await evaluator.evaluate(
        task="Doe iets",
        response="   \n  ",
        iterations=1,
        errors=[],
    )

    assert result.is_helpful
    mock_llm.chat.assert_not_called()


async def test_budget_check_skips_when_insufficient(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Bij onvoldoende budget wordt evaluatie overgeslagen."""
    result = await evaluator.evaluate(
        task="Doe iets",
        response="Hier is een normaal antwoord dat best lang is.",
        iterations=1,
        errors=[],
        budget_remaining=100,
        min_budget=500,
    )

    assert result.is_helpful
    mock_llm.chat.assert_not_called()


async def test_budget_zero_remaining_does_not_skip(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """budget_remaining=0 (geen budget tracking) skipt de check niet."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"is_helpful": true}',
        tokens_used=50,
    )

    result = await evaluator.evaluate(
        task="Doe iets",
        response="Hier is een normaal antwoord.",
        iterations=1,
        errors=[],
        budget_remaining=0,
        min_budget=500,
    )

    assert result.is_helpful
    mock_llm.chat.assert_called_once()


async def test_llm_exception_assumes_helpful(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Bij een LLM exception wordt is_helpful=True aangenomen."""
    mock_llm.chat.side_effect = RuntimeError("API timeout")

    result = await evaluator.evaluate(
        task="Doe iets",
        response="Hier is je antwoord.",
        iterations=1,
        errors=[],
    )

    assert result.is_helpful


async def test_empty_llm_response_assumes_helpful(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Leeg LLM antwoord wordt als helpful beschouwd."""
    mock_llm.chat.return_value = LLMResponse(
        content="",
        tokens_used=10,
        cost_usd=0.0001,
    )

    result = await evaluator.evaluate(
        task="Doe iets",
        response="Hier is een antwoord.",
        iterations=1,
        errors=[],
    )

    assert result.is_helpful
    assert result.tokens_used == 10


async def test_short_refusal_is_evaluated(evaluator: ResponseEvaluator, mock_llm: AsyncMock):
    """Korte weigeringen zoals 'Ik kan dit niet.' worden WEL geevalueerd."""
    mock_llm.chat.return_value = LLMResponse(
        content='{"is_helpful": false, "gap_type": "missing_capability", "reason": "Weigering zonder actie"}',
        tokens_used=60,
    )

    result = await evaluator.evaluate(
        task="Verwerk dit bestand",
        response="Ik kan dit niet.",
        iterations=1,
        errors=[],
    )

    assert not result.is_helpful
    assert result.gap_type == "missing_capability"
    mock_llm.chat.assert_called_once()
