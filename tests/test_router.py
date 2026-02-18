"""Tests voor brain/router.py -- 5-tier systeem."""

from cortexbot.brain.router import Router
from cortexbot.config import Settings
from cortexbot.models.types import ModelTier, Task
from cortexbot.store.database import Database


async def test_classify_tier_light(settings: Settings, db: Database):
    """Korte begroeting -> LIGHT."""
    router = Router(settings, db)
    task = Task(description="Hallo!")
    assert router.classify_tier(task) == ModelTier.LIGHT


async def test_classify_tier_medium(settings: Settings, db: Database):
    """Vraag met enige complexiteit maar geen heavy keywords -> MEDIUM (score 0-1)."""
    router = Router(settings, db)
    # multi-step (+1) en vraagteken (-1) = 0 -> MEDIUM
    task = Task(description="Kun je uitleggen wat het verschil is tussen TCP en UDP protocollen en wanneer je welk protocol gebruikt?")
    assert router.classify_tier(task) == ModelTier.MEDIUM


async def test_classify_tier_heavy(settings: Settings, db: Database):
    """Taak met heavy keyword + code -> HEAVY (score 2-4)."""
    router = Router(settings, db)
    # "schrijf" heavy (+1), code pattern "def " (+2) = 3 -> HEAVY
    task = Task(description="Schrijf een `def sort_list(items):` functie die bubble sort doet")
    tier = router.classify_tier(task)
    assert tier == ModelTier.HEAVY


async def test_classify_tier_expert(settings: Settings, db: Database):
    """Complexe taak met meerdere keywords en lengte -> EXPERT (score >= 5)."""
    router = Router(settings, db)
    # heavy_matches >= 2 (+3), len>200 (+1), multi-step (+1) = 5 -> EXPERT
    task = Task(description=(
        "Analyseer en refactor de volledige performance van dit systeem. "
        "Daarna implementeer je een nieuw caching systeem en optimaliseer de database queries. "
        "Vergelijk de oude en nieuwe implementatie en documenteer alle wijzigingen in een rapport. "
        "Test vervolgens alle edge cases en zorg dat er geen regressies zijn."
    ))
    tier = router.classify_tier(task)
    assert tier == ModelTier.EXPERT


async def test_classify_tier_apex(settings: Settings, db: Database):
    """APEX keywords met hoge complexiteit -> APEX (score >= 7 + apex_match)."""
    router = Router(settings, db)
    # apex "herontwerp" (+3), heavy >= 2: "analyseer","implementeer","architectuur","ontwerp" (+3),
    # multi-step (+1), len>200 (+1) = 8 -> APEX
    task = Task(description=(
        "Herontwerp de volledige architectuur van het systeem. "
        "Analyseer alle bestaande componenten en implementeer een nieuw ontwerp "
        "dat schaalbaarder is. Evalueer de security risico's en bouw een nieuw "
        "data model dat beter past bij de requirements. Documenteer alle keuzes."
    ))
    tier = router.classify_tier(task)
    assert tier == ModelTier.APEX


async def test_apex_requires_apex_keyword(settings: Settings, db: Database):
    """Hoge score zonder apex keyword mag niet tot APEX leiden."""
    router = Router(settings, db)
    # heavy_matches >= 2 (+3), len>200 (+1), multi-step (+1), code (+2) = 7
    # Maar GEEN apex keyword -> kan niet APEX worden, wordt EXPERT
    task = Task(description=(
        "Analyseer en refactor de volledige codebase met `def optimize():` functies. "
        "Debug alle performance issues en implementeer een compleet nieuw build systeem. "
        "Vergelijk de oude en nieuwe implementatie en documenteer alle wijzigingen. "
        "Test vervolgens alle edge cases en zorg dat er geen regressies zijn."
    ))
    tier = router.classify_tier(task)
    assert tier != ModelTier.APEX
    assert tier == ModelTier.EXPERT


async def test_tier_bias_cannot_reach_apex(settings: Settings, db: Database):
    """tier_bias alleen kan niet tot APEX leiden (vereist apex_match)."""
    router = Router(settings, db)
    # Simpel bericht met hoge bias
    task = Task(description="Maak een simpele functie")
    tier = router.classify_tier(task, tier_bias=10)
    assert tier != ModelTier.APEX


async def test_cascade_budget_blocks_apex(settings: Settings, db: Database):
    """Bij < 50% budget wordt APEX gedegradeerd naar EXPERT."""
    s = Settings(
        openrouter_api_key="test",
        db_path=settings.db_path,
        daily_budget_usd=10.0,
    )
    router = Router(s, db)
    # Verbruik 60% van het budget
    router.budget.daily_cost_used = 6.0
    tier = router.cascade(ModelTier.APEX)
    assert tier == ModelTier.EXPERT


async def test_cascade_low_budget_blocks_expert(settings: Settings, db: Database):
    """Bij < 20% budget wordt EXPERT/APEX gedegradeerd naar max HEAVY."""
    s = Settings(
        openrouter_api_key="test",
        db_path=settings.db_path,
        daily_budget_usd=10.0,
    )
    router = Router(s, db)
    # Verbruik 85% van het budget
    router.budget.daily_cost_used = 8.5
    tier = router.cascade(ModelTier.EXPERT)
    assert tier == ModelTier.HEAVY


async def test_cascade_with_budget(settings: Settings, db: Database):
    router = Router(settings, db)
    # Verbruik bijna al het budget
    router.budget.consume(9_500)

    # Heavy kost ~3K nu (cost factor 3), cascade naar iets goedkopers als nodig
    tier = router.cascade(ModelTier.HEAVY)
    assert tier in (ModelTier.HEAVY, ModelTier.MEDIUM, ModelTier.LIGHT)


async def test_route_returns_request(settings: Settings, db: Database):
    router = Router(settings, db)
    task = Task(description="Hallo")
    messages = [{"role": "user", "content": "Hallo"}]

    routed = router.route(task, messages)
    assert routed.model == settings.model_light
    assert routed.tier == ModelTier.LIGHT
    assert routed.messages == messages


async def test_route_min_tier(settings: Settings, db: Database):
    """min_tier forceert een minimale tier."""
    router = Router(settings, db)
    task = Task(description="Hallo")
    messages = [{"role": "user", "content": "Hallo"}]

    routed = router.route(task, messages, min_tier=ModelTier.HEAVY)
    assert routed.tier == ModelTier.HEAVY


async def test_record_usage(settings: Settings, db: Database):
    router = Router(settings, db)
    await router.record_usage(ModelTier.MEDIUM, 100)

    assert router.budget.daily_used == 100
    rows = await db.query("budget_log")
    assert len(rows) == 1
    assert rows[0]["tokens_used"] == 100


async def test_plan_model_light(settings: Settings, db: Database):
    """Simpel plan (<=3 stappen, geen risk) -> plan_light."""
    router = Router(settings, db)
    model = router.plan_model_for_complexity(step_count=2, has_high_risk=False)
    assert model == settings.model_plan_light


async def test_plan_model_medium(settings: Settings, db: Database):
    """Complex plan (>3 stappen) -> plan_medium."""
    router = Router(settings, db)
    model = router.plan_model_for_complexity(step_count=5, has_high_risk=False)
    assert model == settings.model_plan_medium


async def test_plan_model_heavy(settings: Settings, db: Database):
    """High-risk plan -> plan_heavy."""
    router = Router(settings, db)
    model = router.plan_model_for_complexity(step_count=2, has_high_risk=True)
    assert model == settings.model_plan_heavy


async def test_tier_models_mapping(settings: Settings, db: Database):
    """Alle 5 tiers hebben een model mapping."""
    router = Router(settings, db)
    for tier in ModelTier:
        assert tier in router._tier_models
