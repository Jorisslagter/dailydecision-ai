"""Strategy registry met EMA-gewogen selectie."""

from __future__ import annotations

from abc import ABC, abstractmethod

from loguru import logger

from cortexbot.models.types import StrategyType, Task
from cortexbot.store.database import Database

EMA_ALPHA = 0.1  # Exponential Moving Average smoothing factor


class Strategy(ABC):
    """Base class voor execution strategies."""

    name: StrategyType
    description: str = ""

    @abstractmethod
    def build_system_prompt(self, base_prompt: str) -> str:
        """Pas het systeem prompt aan voor deze strategie."""

    @abstractmethod
    def should_use(self, task: Task) -> float:
        """Retourneer een score (0-1) voor hoe geschikt deze strategie is."""


class ZeroShot(Strategy):
    name = StrategyType.ZERO_SHOT
    description = "Direct antwoord zonder speciale aanpak"

    def build_system_prompt(self, base_prompt: str) -> str:
        return base_prompt

    def should_use(self, task: Task) -> float:
        # Default strategie, altijd redelijk geschikt
        return 0.5


class TestFirst(Strategy):
    name = StrategyType.TEST_FIRST
    description = "Schrijf eerst tests, dan implementatie"

    def build_system_prompt(self, base_prompt: str) -> str:
        return (
            base_prompt + "\n\n"
            "STRATEGIE: Test-First Development\n"
            "1. Analyseer de requirements\n"
            "2. Schrijf eerst tests die het gewenste gedrag vastleggen\n"
            "3. Implementeer de code om de tests te laten slagen\n"
            "4. Verifieer dat alle tests slagen"
        )

    def should_use(self, task: Task) -> float:
        desc = task.description.lower()
        # Discovery/search taken zijn geen test-first kandidaten
        if any(kw in desc for kw in ("doorzoek", "zoek in", "vind alle", "toon alle", "overzicht")):
            return 0.1
        if any(kw in desc for kw in ("test", "tdd", "bug", "fix", "fout")):
            return 0.8
        if any(kw in desc for kw in ("code", "functie", "function", "implement")):
            return 0.6
        return 0.2


class Decompose(Strategy):
    name = StrategyType.DECOMPOSE
    description = "Splits complexe taken op in subtaken"

    def build_system_prompt(self, base_prompt: str) -> str:
        return (
            base_prompt + "\n\n"
            "STRATEGIE: Decompositie\n"
            "1. Splits de taak op in kleinere, beheersbare stappen\n"
            "2. Werk elk stap sequentieel af\n"
            "3. Verifieer elke stap voordat je doorgaat\n"
            "4. Combineer de resultaten tot een samenhangend geheel"
        )

    _TASK_KEYWORDS = ("complex", "groot", "meerdere", "stappen", "analyseer")

    def should_use(self, task: Task) -> float:
        desc = task.description.lower()
        has_keywords = any(kw in desc for kw in self._TASK_KEYWORDS)
        if has_keywords:
            return 0.8
        # Korte berichten zonder taak-keywords zijn conversationeel
        if len(task.description) < 120:
            return 0.0
        if len(task.description) > 200:
            return 0.6
        return 0.2


# --- Registry ---

_STRATEGIES: dict[StrategyType, Strategy] = {
    StrategyType.ZERO_SHOT: ZeroShot(),
    StrategyType.TEST_FIRST: TestFirst(),
    StrategyType.DECOMPOSE: Decompose(),
}


class StrategySelector:
    """Selecteert de beste strategie op basis van task fitness en EMA scores."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._ema_scores: dict[str, float] = {}

    async def load_scores(self) -> None:
        """Laad EMA scores uit de database."""
        rows = await self._db.query("strategies")
        for row in rows:
            self._ema_scores[row["name"]] = row["ema_score"]

    async def select(self, task: Task, preference: str | None = None) -> Strategy:
        """Selecteer de beste strategie voor een taak.

        preference: optionele voorkeur (bijv. van hormonaal systeem).
            Geeft een bonus van 0.2 aan de genoemde strategie.
        """
        best_score = -1.0
        best_strategy = _STRATEGIES[StrategyType.ZERO_SHOT]

        for strategy in _STRATEGIES.values():
            fitness = strategy.should_use(task)
            ema = self._ema_scores.get(strategy.name.value, 0.5)
            # Combineer fitness (70%) met historische prestatie (30%)
            combined = 0.7 * fitness + 0.3 * ema

            # Hormonale voorkeur bonus (alleen als fitness > 0)
            if preference and strategy.name.value == preference and fitness > 0:
                combined += 0.2

            if combined > best_score:
                best_score = combined
                best_strategy = strategy

        logger.debug("Strategie geselecteerd: {} (score={:.2f})", best_strategy.name.value, best_score)
        return best_strategy

    async def update_score(self, strategy_name: str, success: bool) -> None:
        """Update de EMA score na een taak uitvoering."""
        current_ema = self._ema_scores.get(strategy_name, 0.5)
        outcome = 1.0 if success else 0.0
        new_ema = EMA_ALPHA * outcome + (1 - EMA_ALPHA) * current_ema
        self._ema_scores[strategy_name] = new_ema

        # Upsert in database
        existing = await self._db.fetch_one(
            "SELECT * FROM strategies WHERE name = ?", (strategy_name,)
        )
        if existing:
            await self._db.execute(
                "UPDATE strategies SET ema_score = ?, total_uses = total_uses + 1, "
                "total_successes = total_successes + ?, updated_at = datetime('now') "
                "WHERE name = ?",
                (new_ema, 1 if success else 0, strategy_name),
            )
        else:
            await self._db.insert("strategies", {
                "name": strategy_name,
                "weight": 1.0,
                "total_uses": 1,
                "total_successes": 1 if success else 0,
                "ema_score": new_ema,
            })

        logger.debug("Strategy EMA update: {} -> {:.3f}", strategy_name, new_ema)
