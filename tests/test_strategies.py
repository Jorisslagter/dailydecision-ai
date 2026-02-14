"""Tests voor brain/strategies.py."""

from cortexbot.brain.strategies import (
    Decompose,
    StrategySelector,
    TestFirst,
    ZeroShot,
)
from cortexbot.models.types import StrategyType, Task
from cortexbot.store.database import Database


def test_zero_shot_fitness():
    strategy = ZeroShot()
    task = Task(description="Willekeurige vraag")
    assert strategy.should_use(task) == 0.5


def test_test_first_high_fitness():
    strategy = TestFirst()
    task = Task(description="Fix de bug in de test suite")
    assert strategy.should_use(task) >= 0.6


def test_decompose_high_fitness():
    strategy = Decompose()
    task = Task(description="Analyseer dit complexe systeem met meerdere componenten")
    assert strategy.should_use(task) >= 0.6


def test_strategy_build_prompt():
    strategy = TestFirst()
    result = strategy.build_system_prompt("Base prompt")
    assert "Test-First" in result
    assert "Base prompt" in result


async def test_selector_picks_best(db: Database):
    selector = StrategySelector(db)
    task = Task(description="Fix de bug in de test")
    strategy = await selector.select(task)
    assert strategy.name == StrategyType.TEST_FIRST


async def test_ema_update(db: Database):
    selector = StrategySelector(db)
    await selector.update_score("zero_shot", True)

    rows = await db.query("strategies", where="name = ?", params=("zero_shot",))
    assert len(rows) == 1
    assert rows[0]["total_uses"] == 1
    assert rows[0]["total_successes"] == 1
