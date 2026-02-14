"""Tests voor brain/router.py."""

from cortexbot.brain.router import Router
from cortexbot.config import Settings
from cortexbot.models.types import ModelTier, Task
from cortexbot.store.database import Database


async def test_classify_tier_complex(settings: Settings, db: Database):
    router = Router(settings, db)
    task = Task(description="Analyseer de performance van dit systeem")
    assert router.classify_tier(task) == ModelTier.HEAVY


async def test_classify_tier_simple(settings: Settings, db: Database):
    router = Router(settings, db)
    task = Task(description="Hallo, wie ben je?")
    assert router.classify_tier(task) == ModelTier.LIGHT


async def test_classify_tier_medium(settings: Settings, db: Database):
    router = Router(settings, db)
    task = Task(description="Maak een functie die getallen sorteert")
    assert router.classify_tier(task) == ModelTier.MEDIUM


async def test_cascade_with_budget(settings: Settings, db: Database):
    router = Router(settings, db)
    # Verbruik bijna al het budget
    router.budget.consume(9_500)

    # Heavy kost ~10K, cascade naar iets goedkopers
    tier = router.cascade(ModelTier.HEAVY)
    assert tier in (ModelTier.MEDIUM, ModelTier.LIGHT)


async def test_route_returns_request(settings: Settings, db: Database):
    router = Router(settings, db)
    task = Task(description="Hallo")
    messages = [{"role": "user", "content": "Hallo"}]

    routed = router.route(task, messages)
    assert routed.model == settings.model_light
    assert routed.tier == ModelTier.LIGHT
    assert routed.messages == messages


async def test_record_usage(settings: Settings, db: Database):
    router = Router(settings, db)
    await router.record_usage(ModelTier.MEDIUM, 100)

    assert router.budget.daily_used == 100
    rows = await db.query("budget_log")
    assert len(rows) == 1
    assert rows[0]["tokens_used"] == 100
