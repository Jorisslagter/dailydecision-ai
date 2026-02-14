"""Tests voor models/types.py."""

from cortexbot.models.types import (
    BudgetState,
    ModelTier,
    PermissionLevel,
    RiskLevel,
    StrategyType,
    Task,
    Memory,
    ToolCall,
    LLMResponse,
)


def test_task_defaults():
    task = Task(description="test taak")
    assert task.description == "test taak"
    assert task.id  # Auto-generated
    assert task.intent == ""


def test_memory_defaults():
    mem = Memory(content="iets onthouden")
    assert mem.layer == "short_term"
    assert mem.importance == 0.5
    assert mem.access_count == 0


def test_budget_state():
    budget = BudgetState(daily_limit=1000, task_limit=500)
    assert budget.daily_remaining == 1000
    assert budget.task_remaining == 500
    assert budget.effective_remaining == 500  # min van beide
    assert budget.can_afford(500)
    assert not budget.can_afford(501)

    budget.consume(200)
    assert budget.daily_used == 200
    assert budget.task_used == 200
    assert budget.effective_remaining == 300


def test_budget_daily_is_limiting():
    budget = BudgetState(daily_limit=100, task_limit=500)
    assert budget.effective_remaining == 100


def test_enums():
    assert ModelTier.HEAVY.value == "heavy"
    assert RiskLevel.CRITICAL.value == "critical"
    assert StrategyType.ZERO_SHOT.value == "zero_shot"
    assert PermissionLevel.ADMIN.value == "admin"


def test_tool_call():
    tc = ToolCall(name="read_file", arguments={"path": "test.txt"}, id="tc1")
    assert tc.name == "read_file"
    assert tc.arguments["path"] == "test.txt"


def test_llm_response():
    resp = LLMResponse(content="antwoord", tokens_used=42)
    assert resp.content == "antwoord"
    assert resp.tool_calls == []
    assert resp.tokens_used == 42
