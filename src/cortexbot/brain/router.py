"""Model tier routing, cascade en budget tracking."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.types import BudgetState, ModelTier, RoutedRequest, Task
from cortexbot.store.database import Database

# Token cost schattingen per tier (per 1K tokens, relatief)
TIER_COST_FACTOR = {
    ModelTier.APEX: 50,
    ModelTier.EXPERT: 10,
    ModelTier.HEAVY: 3,
    ModelTier.MEDIUM: 2,
    ModelTier.LIGHT: 1,
}

# Ordered tier lijst (duurste eerst)
_TIER_ORDER = [ModelTier.APEX, ModelTier.EXPERT, ModelTier.HEAVY, ModelTier.MEDIUM, ModelTier.LIGHT]

# --- Scoring signals voor tier classificatie ---

# APEX keywords: architectuur-niveau taken die absolute topmodellen vereisen
_APEX_KEYWORDS = {
    "redesign", "herontwerp", "migreer", "migratie", "migration",
    "security audit", "threat model", "data model", "datamodel",
    "architectuur ontwerp", "architecture design", "system design",
}

# Sterke complexiteit: taken die redenering, planning of diep begrip vereisen
_HEAVY_KEYWORDS = {
    "analyseer", "refactor", "ontwerp", "architect", "debug", "optimize",
    "implementeer", "bouw", "maak", "schrijf", "fix", "los op",
    "vergelijk", "evalueer", "plan", "strategie",
    "analyse", "design", "implement", "complex", "build", "create",
    "architectuur", "architecture",
}

# Simpele interacties: begroetingen, korte vragen, status checks
_LIGHT_KEYWORDS = {
    "hallo", "hi", "hello", "hey", "yo", "thanks", "bedankt", "dank",
    "ja", "nee", "ok", "oke", "top", "mooi", "goed", "prima",
}

# Patronen die code of technische content indiceren
_CODE_PATTERN = re.compile(
    r"```|def |class |function |import |from .+ import|"
    r"\bif\b.*\bthen\b|\bfor\b.*\bin\b|=>|->|\.py\b|\.ts\b|\.js\b",
    re.IGNORECASE,
)

# Patronen die multi-step taken indiceren
_MULTI_STEP_PATTERN = re.compile(
    r"\ben\b.*\ben\b|\bdaarna\b|\bvervolgens\b|\beerst\b.*\bdan\b|"
    r"\d+\.\s|\bstap\b|\bstappen\b",
    re.IGNORECASE,
)

# High-risk acties die plan_heavy tier forceren
HIGH_RISK_ACTIONS = {
    "rm -rf", "drop table", "drop database", "delete migration",
    "api key", "secret", "credential", "database migratie",
    "production", "deploy", "rollback",
}


class Router:
    def __init__(self, settings: Settings, db: Database) -> None:
        self._settings = settings
        self._db = db
        self._tier_models = {
            ModelTier.APEX: settings.model_apex,
            ModelTier.EXPERT: settings.model_expert,
            ModelTier.HEAVY: settings.model_heavy,
            ModelTier.MEDIUM: settings.model_medium,
            ModelTier.LIGHT: settings.model_light,
        }
        self._budget = BudgetState(
            daily_limit=settings.daily_token_budget,
            task_limit=settings.max_tokens_per_task,
            daily_cost_limit=settings.daily_budget_usd,
            task_cost_limit=settings.max_cost_per_task,
        )
        self._budget_date: str = date.today().isoformat()

    @property
    def budget(self) -> BudgetState:
        return self._budget

    def reset_task_budget(self) -> None:
        self._budget.task_used = 0
        self._budget.task_cost_used = 0.0
        self._budget.task_limit = self._settings.max_tokens_per_task
        self._budget.task_cost_limit = self._settings.max_cost_per_task
        self._budget.suspended = False

    async def load_daily_usage(self) -> None:
        """Laad het dagelijks verbruik uit de database."""
        today = date.today().isoformat()
        self._budget_date = today
        rows = await self._db.query(
            "budget_log", where="date = ?", params=(today,)
        )
        self._budget.daily_used = sum(r["tokens_used"] for r in rows)
        self._budget.daily_cost_used = sum(r.get("cost_usd", 0.0) or 0.0 for r in rows)

    def classify_tier(self, task: Task, tier_bias: int = 0) -> ModelTier:
        """Bepaal het ideale tier via een scoring-systeem.

        Score: >= 7 -> APEX, >= 5 -> EXPERT, >= 2 -> HEAVY, >= 0 -> MEDIUM, < 0 -> LIGHT.
        Signalen: berichtlengte, keywords, code-patronen, multi-step, apex keywords.

        tier_bias: extra score offset (bijv. van hormonaal systeem).
        APEX kan niet bereikt worden door alleen tier_bias.
        """
        # Expliciete tier hint vanuit de taak context (bijv. dashboard inject)
        tier_hint = task.context.get("tier_hint", "").lower()
        if tier_hint == "light":
            return ModelTier.LIGHT
        elif tier_hint == "medium":
            return ModelTier.MEDIUM
        elif tier_hint == "heavy":
            return ModelTier.HEAVY

        # Gebruik originele gebruikersinvoer voor classificatie (skill templates zijn te lang/complex)
        desc = task.original_description or task.description
        desc_lower = desc.lower()

        # Bereken base score zonder tier_bias
        base_score = 0

        # Berichtlengte
        if len(desc) > 500:
            base_score += 2
        elif len(desc) > 200:
            base_score += 1
        elif len(desc) < 40:
            base_score -= 1

        # APEX keywords (+3, vereist voor APEX tier)
        apex_match = any(kw in desc_lower for kw in _APEX_KEYWORDS)
        if apex_match:
            base_score += 3

        # Complexe keywords
        heavy_matches = sum(1 for kw in _HEAVY_KEYWORDS if kw in desc_lower)
        if heavy_matches >= 2:
            base_score += 3
        elif heavy_matches == 1:
            base_score += 1

        # Simpele keywords (alleen als het bericht kort is)
        if len(desc) < 80 and any(kw == desc_lower.strip().rstrip("!?.") for kw in _LIGHT_KEYWORDS):
            base_score -= 2
        elif any(kw in desc_lower for kw in _LIGHT_KEYWORDS) and len(desc) < 60:
            base_score -= 1

        # Code of technische content
        if _CODE_PATTERN.search(desc):
            base_score += 2

        # Multi-step taken
        if _MULTI_STEP_PATTERN.search(desc):
            base_score += 1

        # Vraagteken zonder complexe woorden = waarschijnlijk simpele vraag
        if desc.count("?") == 1 and len(desc) < 100 and heavy_matches == 0:
            base_score -= 1

        # Totaal score met bias
        score = base_score + tier_bias

        # Tier mapping -- APEX vereist apex_match (tier_bias alleen kan niet tot APEX leiden)
        if score >= 7 and apex_match:
            tier = ModelTier.APEX
        elif score >= 5:
            tier = ModelTier.EXPERT
        elif score >= 2:
            tier = ModelTier.HEAVY
        elif score >= 0:
            tier = ModelTier.MEDIUM
        else:
            tier = ModelTier.LIGHT

        logger.debug("Tier classificatie: score={} (base={}, bias={}), tier={}, desc={}",
                      score, base_score, tier_bias, tier.value, desc[:60])
        return tier

    def cascade(self, ideal: ModelTier) -> ModelTier:
        """Cascade naar een goedkoper tier als budget krap is.

        Budget-aware degradation:
        - < 20% budget resterend: max HEAVY
        - < 50% budget resterend: max EXPERT (geen APEX)
        """
        if self._budget.suspended:
            return ideal

        budget_pct = self._budget.cost_budget_pct if self._budget.daily_cost_limit > 0 else (
            self._budget.effective_remaining / max(self._budget.task_limit, 1)
            if self._budget.task_limit > 0 else 1.0
        )

        degraded = False
        original = ideal

        if budget_pct < 0.2 and _TIER_ORDER.index(ideal) < _TIER_ORDER.index(ModelTier.HEAVY):
            ideal = ModelTier.HEAVY
            degraded = True
        elif budget_pct < 0.5 and ideal == ModelTier.APEX:
            ideal = ModelTier.EXPERT
            degraded = True

        if degraded:
            logger.info("Budget cascade: {} -> {} (budget {}% resterend)",
                        original.value, ideal.value, int(budget_pct * 100))

        start_idx = _TIER_ORDER.index(ideal)

        for tier in _TIER_ORDER[start_idx:]:
            estimated_cost = TIER_COST_FACTOR[tier] * 1000
            if self._budget.can_afford(estimated_cost):
                if tier != ideal:
                    logger.info("Budget cascade: {} -> {}", ideal.value, tier.value)
                return tier

        logger.warning("Budget uitgeput, fallback naar light")
        return ModelTier.LIGHT

    def plan_model_for_complexity(self, step_count: int, has_high_risk: bool) -> str:
        """Kies het juiste plan model op basis van complexiteit.

        - <= 3 stappen zonder high-risk: plan_light (Gemini Flash)
        - > 3 stappen of medium complexiteit: plan_medium (Sonnet)
        - High-risk stappen: plan_heavy (Opus)
        """
        if has_high_risk:
            model = self._settings.model_plan_heavy
            logger.debug("Plan model: heavy (high-risk stappen)")
        elif step_count > 3:
            model = self._settings.model_plan_medium or self._settings.model_plan or self._settings.model_expert
            logger.debug("Plan model: medium ({} stappen)", step_count)
        else:
            model = self._settings.model_plan_light
            logger.debug("Plan model: light ({} stappen, geen risk)", step_count)
        return model

    def route(
        self,
        task: Task,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        min_tier: ModelTier | None = None,
        tier_bias: int = 0,
    ) -> RoutedRequest:
        """Route een taak naar het juiste model met budget-aware cascade.

        min_tier: minimale tier floor (bijv. HEAVY voor agents met tool-use).
        tier_bias: extra score offset voor classify_tier.
        """
        ideal_tier = self.classify_tier(task, tier_bias=tier_bias)

        # Forceer minimale tier als opgegeven
        if min_tier is not None:
            if _TIER_ORDER.index(ideal_tier) > _TIER_ORDER.index(min_tier):
                ideal_tier = min_tier

        actual_tier = self.cascade(ideal_tier)
        model = self._tier_models[actual_tier]

        return RoutedRequest(
            messages=messages,
            model=model,
            tier=actual_tier,
            tools=tools or [],
        )

    def grant_daily_cost(self, extra_usd: float) -> None:
        """Verhoog het dagelijks cost budget eenmalig (niet persistent)."""
        self._budget.daily_cost_limit += extra_usd
        logger.info("Dagelijks cost budget eenmalig verhoogd met ${:.2f} -> ${:.2f}", extra_usd, self._budget.daily_cost_limit)

    def grant_daily_tokens(self, extra: int) -> None:
        """Verhoog het dagelijks token budget eenmalig (niet persistent)."""
        self._budget.daily_limit += extra
        logger.info("Dagelijks token budget eenmalig verhoogd met {} -> {}", extra, self._budget.daily_limit)

    def set_daily_cost_limit(self, new_limit: float) -> None:
        """Stel een nieuw dagelijks cost limiet in (in-memory)."""
        self._budget.daily_cost_limit = new_limit
        logger.info("Dagelijks cost budget ingesteld op ${:.2f}", new_limit)

    def set_daily_limit(self, new_limit: int) -> None:
        """Stel een nieuw dagelijks token limiet in (in-memory)."""
        self._budget.daily_limit = new_limit
        logger.info("Dagelijks token budget ingesteld op {}", new_limit)

    def suspend_task_budget(self) -> None:
        """Zet het volledige budget uit voor de huidige taak."""
        self._budget.suspended = True
        logger.info("Budget volledig uitgeschakeld voor deze taak")

    async def record_usage(self, tier: ModelTier, tokens: int, cost_usd: float = 0.0, model: str = "") -> None:
        """Registreer token + cost verbruik. Reset budget automatisch bij dagwisseling."""
        today = date.today().isoformat()
        if today != self._budget_date:
            logger.info("Dagwisseling gedetecteerd, budget wordt gereset")
            self._budget_date = today
            self._budget.daily_used = 0
            self._budget.daily_cost_used = 0.0
        self._budget.consume(tokens, cost_usd)
        await self._db.insert("budget_log", {
            "date": today,
            "tier": tier.value,
            "tokens_used": tokens,
            "cost_usd": cost_usd,
            "model": model,
        })
        logger.debug(
            "Tokens: {} ({}) ${:.4f} | dag: ${:.4f}/${:.2f} | taak: ${:.4f}/{:.2f}",
            tokens, tier.value, cost_usd,
            self._budget.daily_cost_used, self._budget.daily_cost_limit,
            self._budget.task_cost_used, self._budget.task_cost_limit,
        )
