"""Tests voor session budget enforcement per agent profiel (Fase 3.1)."""

from __future__ import annotations

from cortexbot.models.agents import AgentProfile, TrustLevel
from cortexbot.models.types import BudgetState, PermissionLevel


class TestAgentProfileBudget:
    """Test dat AgentProfile max_cost_per_task correct werkt."""

    def test_default_max_cost_is_zero(self) -> None:
        profile = AgentProfile(name="test")
        assert profile.max_cost_per_task == 0.0

    def test_custom_max_cost(self) -> None:
        profile = AgentProfile(name="guest", max_cost_per_task=0.05)
        assert profile.max_cost_per_task == 0.05

    def test_custom_max_tokens(self) -> None:
        profile = AgentProfile(name="guest", max_tokens_per_task=5000)
        assert profile.max_tokens_per_task == 5000


class TestBudgetEnforcement:
    """Test dat agent profiel limieten correct worden toegepast op BudgetState."""

    def test_agent_token_limit_stricter_than_global(self) -> None:
        """Agent profiel met lagere token limiet overschrijft globale limiet."""
        budget = BudgetState(task_limit=100_000)
        agent = AgentProfile(name="guest", max_tokens_per_task=5000)

        # Simuleer wat process_task doet
        if agent.max_tokens_per_task > 0:
            effective = min(budget.task_limit, agent.max_tokens_per_task) if budget.task_limit > 0 else agent.max_tokens_per_task
            budget.task_limit = effective

        assert budget.task_limit == 5000

    def test_global_token_limit_stricter_than_agent(self) -> None:
        """Globale limiet blijft als die strikter is dan agent profiel."""
        budget = BudgetState(task_limit=3000)
        agent = AgentProfile(name="main", max_tokens_per_task=100_000)

        if agent.max_tokens_per_task > 0:
            effective = min(budget.task_limit, agent.max_tokens_per_task) if budget.task_limit > 0 else agent.max_tokens_per_task
            budget.task_limit = effective

        assert budget.task_limit == 3000

    def test_agent_cost_limit_applied(self) -> None:
        """Agent profiel cost limiet wordt correct toegepast."""
        budget = BudgetState(task_cost_limit=0.25)
        agent = AgentProfile(name="guest", max_cost_per_task=0.05)

        if agent.max_cost_per_task > 0:
            effective = min(budget.task_cost_limit, agent.max_cost_per_task) if budget.task_cost_limit > 0 else agent.max_cost_per_task
            budget.task_cost_limit = effective

        assert budget.task_cost_limit == 0.05

    def test_agent_cost_limit_when_global_is_zero(self) -> None:
        """Agent cost limiet werkt ook als globale limiet uitgeschakeld is (0)."""
        budget = BudgetState(task_cost_limit=0.0)
        agent = AgentProfile(name="guest", max_cost_per_task=0.10)

        if agent.max_cost_per_task > 0:
            effective = min(budget.task_cost_limit, agent.max_cost_per_task) if budget.task_cost_limit > 0 else agent.max_cost_per_task
            budget.task_cost_limit = effective

        assert budget.task_cost_limit == 0.10

    def test_zero_agent_cost_keeps_global(self) -> None:
        """Agent zonder cost limiet (0) laat globale limiet intact."""
        budget = BudgetState(task_cost_limit=0.25)
        agent = AgentProfile(name="main", max_cost_per_task=0.0)

        # max_cost_per_task == 0, dus geen override
        if agent.max_cost_per_task > 0:
            budget.task_cost_limit = agent.max_cost_per_task

        assert budget.task_cost_limit == 0.25

    def test_budget_can_afford_respects_agent_limit(self) -> None:
        """can_afford checkt tegen de agent-specifieke limiet."""
        budget = BudgetState(task_limit=5000)
        budget.consume(4900)
        assert budget.can_afford(200) is False
        assert budget.can_afford(50) is True

    def test_external_agent_gets_strict_limits(self) -> None:
        """EXTERNAL agent met lage limieten werkt correct."""
        budget = BudgetState(task_limit=100_000, task_cost_limit=0.25)
        agent = AgentProfile(
            name="guest",
            trust_level=TrustLevel.EXTERNAL,
            permission_level=PermissionLevel.READ,
            max_tokens_per_task=5000,
            max_cost_per_task=0.02,
            max_iterations=5,
        )

        # Apply agent limits
        if agent.max_tokens_per_task > 0:
            effective = min(budget.task_limit, agent.max_tokens_per_task) if budget.task_limit > 0 else agent.max_tokens_per_task
            budget.task_limit = effective
        if agent.max_cost_per_task > 0:
            effective = min(budget.task_cost_limit, agent.max_cost_per_task) if budget.task_cost_limit > 0 else agent.max_cost_per_task
            budget.task_cost_limit = effective

        assert budget.task_limit == 5000
        assert budget.task_cost_limit == 0.02
        assert budget.can_afford(5001) is False
        assert budget.can_afford(100) is True

        # Simuleer cost overschrijding
        budget.consume(100, 0.02)
        assert budget.cost_exhausted is True
        assert budget.can_afford(1) is False
