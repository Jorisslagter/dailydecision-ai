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
    ModelTier.HEAVY: 10,
    ModelTier.MEDIUM: 3,
    ModelTier.LIGHT: 1,
}

# --- Scoring signals voor tier classificatie ---

# Sterke complexiteit: taken die redenering, planning of diep begrip vereisen
_HEAVY_KEYWORDS = {
    "analyseer", "refactor", "ontwerp", "architect", "debug", "optimize",
    "implementeer", "bouw", "maak", "schrijf", "fix", "los op",
    "vergelijk", "evalueer", "plan", "strategie", "migreer",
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

        Score: >= 3 → HEAVY, 0..2 → MEDIUM, < 0 → LIGHT.
        Signalen: berichtlengte, keywords, code-patronen, multi-step, etc.

        tier_bias: extra score offset (bijv. van hormonaal systeem).
        """
        desc = task.description
        desc_lower = desc.lower()
        score = tier_bias

        # Berichtlengte
        if len(desc) > 500:
            score += 2
        elif len(desc) > 200:
            score += 1
        elif len(desc) < 40:
            score -= 1

        # Complexe keywords
        heavy_matches = sum(1 for kw in _HEAVY_KEYWORDS if kw in desc_lower)
        if heavy_matches >= 2:
            score += 3
        elif heavy_matches == 1:
            score += 1

        # Simpele keywords (alleen als het bericht kort is)
        if len(desc) < 80 and any(kw == desc_lower.strip().rstrip("!?.") for kw in _LIGHT_KEYWORDS):
            score -= 2
        elif any(kw in desc_lower for kw in _LIGHT_KEYWORDS) and len(desc) < 60:
            score -= 1

        # Code of technische content
        if _CODE_PATTERN.search(desc):
            score += 2

        # Multi-step taken
        if _MULTI_STEP_PATTERN.search(desc):
            score += 1

        # Vraagteken zonder complexe woorden = waarschijnlijk simpele vraag
        if desc.count("?") == 1 and len(desc) < 100 and heavy_matches == 0:
            score -= 1

        # Tier mapping
        if score >= 3:
            tier = ModelTier.HEAVY
        elif score >= 0:
            tier = ModelTier.MEDIUM
        else:
            tier = ModelTier.LIGHT

        logger.debug("Tier classificatie: score={}, tier={}, desc={}", score, tier.value, desc[:60])
        return tier

    def cascade(self, ideal: ModelTier) -> ModelTier:
        """Cascade naar een goedkoper tier als budget krap is."""
        if self._budget.suspended:
            return ideal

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
        min_tier: ModelTier | None = None,
        tier_bias: int = 0,
    ) -> RoutedRequest:
        """Route een taak naar het juiste model met budget-aware cascade.

        min_tier: minimale tier floor (bijv. MEDIUM voor agents met tool-use).
        tier_bias: extra score offset voor classify_tier.
        """
        ideal_tier = self.classify_tier(task, tier_bias=tier_bias)

        # Forceer minimale tier als opgegeven
        if min_tier is not None:
            tiers = [ModelTier.HEAVY, ModelTier.MEDIUM, ModelTier.LIGHT]
            if tiers.index(ideal_tier) > tiers.index(min_tier):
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

    async def record_usage(self, tier: ModelTier, tokens: int, cost_usd: float = 0.0) -> None:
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
        })
        logger.debug(
            "Tokens: {} ({}) ${:.4f} | dag: ${:.4f}/${:.2f} | taak: ${:.4f}/{:.2f}",
            tokens, tier.value, cost_usd,
            self._budget.daily_cost_used, self._budget.daily_cost_limit,
            self._budget.task_cost_used, self._budget.task_cost_limit,
        )
