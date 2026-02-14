"""Model tier routing, cascade en budget tracking."""

from __future__ import annotations

from datetime import date
from typing import Any

from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.types import BudgetState, ModelTier, RoutedRequest, Task
from cortexbot.store.database import Database

# Token cost schattingen per tier (per 1K tokens, relatief)
TIER_COST_FACTOR = {
    ModelTier.HEAVY: 10,
    ModelTier.MEDIUM: 3,
    ModelTier.LIGHT: 1,
}

# Keywords die complexiteit indiceren
_COMPLEX_KEYWORDS = {
    "analyseer", "refactor", "ontwerp", "architect", "debug", "optimize",
    "analyse", "design", "implement", "complex", "moeilijk",
}
_SIMPLE_KEYWORDS = {
    "hallo", "hi", "help", "wat", "wie", "hoe", "waarom", "status",
    "hello", "hey", "thanks", "bedankt",
}


class Router:
    def __init__(self, settings: Settings, db: Database) -> None:
        self._settings = settings
        self._db = db
        self._tier_models = {
            ModelTier.HEAVY: settings.model_heavy,
            ModelTier.MEDIUM: settings.model_medium,
            ModelTier.LIGHT: settings.model_light,
        }
        self._budget = BudgetState(
            daily_limit=settings.daily_token_budget,
            task_limit=settings.max_tokens_per_task,
        )

    @property
    def budget(self) -> BudgetState:
        return self._budget

    def reset_task_budget(self) -> None:
        self._budget.task_used = 0

    async def load_daily_usage(self) -> None:
        """Laad het dagelijks verbruik uit de database."""
        today = date.today().isoformat()
        rows = await self._db.query(
            "budget_log", where="date = ?", params=(today,)
        )
        self._budget.daily_used = sum(r["tokens_used"] for r in rows)

    def classify_tier(self, task: Task) -> ModelTier:
        """Bepaal het ideale tier op basis van task inhoud."""
        desc_lower = task.description.lower()

        if any(kw in desc_lower for kw in _COMPLEX_KEYWORDS):
            return ModelTier.HEAVY
        if any(kw in desc_lower for kw in _SIMPLE_KEYWORDS):
            return ModelTier.LIGHT
        return ModelTier.MEDIUM

    def cascade(self, ideal: ModelTier) -> ModelTier:
        """Cascade naar een goedkoper tier als budget krap is."""
        tiers = [ModelTier.HEAVY, ModelTier.MEDIUM, ModelTier.LIGHT]
        start_idx = tiers.index(ideal)

        for tier in tiers[start_idx:]:
            estimated_cost = TIER_COST_FACTOR[tier] * 1000  # Schat ~1K tokens
            if self._budget.can_afford(estimated_cost):
                if tier != ideal:
                    logger.info("Budget cascade: {} -> {}", ideal.value, tier.value)
                return tier

        logger.warning("Budget uitgeput, fallback naar light")
        return ModelTier.LIGHT

    def route(
        self,
        task: Task,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> RoutedRequest:
        """Route een taak naar het juiste model met budget-aware cascade."""
        ideal_tier = self.classify_tier(task)
        actual_tier = self.cascade(ideal_tier)
        model = self._tier_models[actual_tier]

        return RoutedRequest(
            messages=messages,
            model=model,
            tier=actual_tier,
            tools=tools or [],
        )

    async def record_usage(self, tier: ModelTier, tokens: int) -> None:
        """Registreer token verbruik."""
        self._budget.consume(tokens)
        await self._db.insert("budget_log", {
            "date": date.today().isoformat(),
            "tier": tier.value,
            "tokens_used": tokens,
        })
        logger.debug(
            "Tokens: {} ({}) | dag: {}/{} | taak: {}/{}",
            tokens, tier.value,
            self._budget.daily_used, self._budget.daily_limit,
            self._budget.task_used, self._budget.task_limit,
        )
