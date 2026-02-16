"""Tests voor Planner en plan mode."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from cortexbot.brain.consultation import ConsultationEngine
from cortexbot.brain.planner import Plan, PlanStep, Planner
from cortexbot.config import Settings


@pytest.fixture
def mock_llm() -> AsyncMock:
    return AsyncMock()


@pytest.fixture
def mock_consultation(settings: Settings) -> ConsultationEngine:
    return ConsultationEngine(llm=AsyncMock(), settings=settings)


@pytest.fixture
def planner(mock_llm: AsyncMock, mock_consultation: ConsultationEngine, settings: Settings) -> Planner:
    return Planner(llm=mock_llm, consultation=mock_consultation, settings=settings)


# --- should_plan ---


class TestShouldPlan:
    def test_disabled_returns_false(self, mock_llm, mock_consultation):
        settings = Settings(
            openrouter_api_key="test",
            plan_mode_enabled=False,
        )
        p = Planner(mock_llm, mock_consultation, settings)
        assert p.should_plan("refactor de hele codebase", "decompose") is False

    def test_decompose_strategy_always_plans(self, planner: Planner):
        assert planner.should_plan("kort", "decompose") is True

    def test_explicit_plan_prefix(self, planner: Planner):
        assert planner.should_plan("/plan maak een API", "zero_shot") is True

    def test_explicit_plan_alone(self, planner: Planner):
        assert planner.should_plan("/plan", "zero_shot") is True

    def test_complexity_keywords_with_length(self, planner: Planner):
        long_task = "analyseer " + "x" * 200
        assert planner.should_plan(long_task, "zero_shot") is True

    def test_keywords_alone_not_enough(self, planner: Planner):
        assert planner.should_plan("analyseer dit", "zero_shot") is False

    def test_very_long_task(self, planner: Planner):
        long_task = "doe iets " + "x" * 500
        assert planner.should_plan(long_task, "zero_shot") is True

    def test_short_simple_task(self, planner: Planner):
        assert planner.should_plan("hallo", "zero_shot") is False


class TestExplicitTrigger:
    def test_has_explicit_trigger_with_prefix(self):
        assert Planner.has_explicit_trigger("/plan bouw een API") is True

    def test_has_explicit_trigger_alone(self):
        assert Planner.has_explicit_trigger("/plan") is True

    def test_has_explicit_trigger_case_insensitive(self):
        assert Planner.has_explicit_trigger("/Plan Bouw iets") is True

    def test_no_trigger(self):
        assert Planner.has_explicit_trigger("bouw een API") is False

    def test_strip_plan_prefix(self):
        assert Planner.strip_plan_prefix("/plan bouw een API") == "bouw een API"

    def test_strip_plan_prefix_no_prefix(self):
        assert Planner.strip_plan_prefix("bouw een API") == "bouw een API"

    def test_strip_plan_prefix_whitespace(self):
        assert Planner.strip_plan_prefix("  /plan  bouw iets  ") == "bouw iets"


# --- Plan dataclass ---


class TestPlan:
    def test_to_text_basic(self):
        plan = Plan(
            task="Test taak",
            steps=[
                PlanStep(description="Stap 1", tools=["read_file"]),
                PlanStep(description="Stap 2"),
            ],
            risks=["Kan mislukken"],
        )
        text = plan.to_text()
        assert "Stap 1" in text
        assert "read_file" in text
        assert "Kan mislukken" in text

    def test_to_text_trim(self):
        plan = Plan(
            task="Test taak",
            steps=[PlanStep(description="x" * 500) for _ in range(5)],
        )
        text = plan.to_text(max_chars=100)
        assert len(text) <= 100

    def test_to_display_shows_risk_indicator(self):
        plan = Plan(
            task="Gevaarlijke taak",
            steps=[
                PlanStep(description="Lees config", tools=["read_file"], risk="low"),
                PlanStep(description="Verwijder data", tools=["shell_exec"], risk="high"),
                PlanStep(description="Schrijf resultaat", tools=["write_file"], risk="medium"),
            ],
            risks=["Data kan verloren gaan"],
            estimated_iterations=6,
        )
        display = plan.to_display()
        # Low risk wordt niet getoond
        assert "[low risico]" not in display
        # Medium en high wel
        assert "[high risico]" in display
        assert "[medium risico]" in display
        # Tools worden getoond
        assert "shell_exec" in display
        assert "read_file" in display
        # Samenvatting onderaan
        assert "Geschatte stappen: 6" in display
        assert "Data kan verloren gaan" in display

    def test_to_display_no_risks(self):
        plan = Plan(
            task="Simpele taak",
            steps=[PlanStep(description="Doe iets")],
            estimated_iterations=2,
        )
        display = plan.to_display()
        assert "Risico's: geen" in display
        assert "Geschatte stappen: 2" in display

    def test_to_display_no_iterations(self):
        plan = Plan(
            task="Taak",
            steps=[PlanStep(description="Stap 1")],
            estimated_iterations=0,
        )
        display = plan.to_display()
        assert "Geschatte stappen" not in display

    def test_to_rich_display_basic(self):
        plan = Plan(
            task="Verbeter de API",
            steps=[
                PlanStep(description="Pas auth aan", tools=["edit_file"], risk="medium"),
                PlanStep(description="Deploy naar prod", tools=["shell_exec"], risk="high"),
            ],
            risks=["Downtime mogelijk"],
            estimated_iterations=4,
        )
        rich = plan.to_rich_display()
        # Task in bold
        assert "[bold]" in rich
        assert "Verbeter de API" in rich
        # Risk tags
        assert "[yellow]" in rich  # medium
        assert "[red]" in rich  # high
        # Tools in dim
        assert "[dim]" in rich
        assert "edit_file" in rich
        # Footer
        assert "Geschatte stappen: 4" in rich
        assert "Downtime mogelijk" in rich

    def test_to_rich_display_escapes_markup(self):
        """Rich markup in user-provided tekst wordt ge-escaped."""
        plan = Plan(
            task="[bold]Gevaarlijk[/bold]",
            steps=[PlanStep(description="Stap met [red]tags[/red]")],
        )
        rich = plan.to_rich_display()
        # De user-provided tekst mag niet als Rich markup gerenderd worden
        assert "\\[bold]Gevaarlijk\\[/bold]" in rich or "\\[bold\\]" in rich
        assert "\\[red]tags\\[/red]" in rich or "\\[red\\]" in rich

    def test_to_rich_display_no_risks(self):
        plan = Plan(
            task="Simpel",
            steps=[PlanStep(description="Doe iets")],
        )
        rich = plan.to_rich_display()
        assert "Risico's: geen" in rich

    def test_to_markdown(self):
        plan = Plan(
            task="Bouw een API",
            steps=[
                PlanStep(description="Maak routes", tools=["write_file"], risk="low"),
                PlanStep(description="Deploy", tools=["shell_exec"], risk="high"),
            ],
            risks=["Downtime"],
            estimated_iterations=4,
        )
        md = plan.to_markdown(review_feedback="Goedgekeurd")
        assert md.startswith("# Plan: Bouw een API")
        assert "`write_file`" in md
        assert "hoog risico" in md
        assert "**Geschatte stappen:** 4" in md
        assert "**Review:** Goedgekeurd" in md


# --- generate_plan ---


class TestGeneratePlan:
    @pytest.mark.asyncio
    async def test_generate_valid_plan(self, planner: Planner, mock_llm: AsyncMock):
        response = AsyncMock()
        response.content = '''{
            "steps": [
                {"description": "Lees bestand", "tools": ["read_file"], "risk": "low"},
                {"description": "Schrijf output", "tools": ["write_file"], "risk": "medium"}
            ],
            "risks": ["Bestand bestaat mogelijk niet"],
            "estimated_iterations": 4
        }'''
        response.tokens_used = 200
        response.cost_usd = 0.02
        mock_llm.chat = AsyncMock(return_value=response)

        plan = await planner.generate_plan(
            task="Lees en verwerk data",
            strategy="decompose",
            available_tools=["read_file", "write_file"],
        )

        assert len(plan.steps) == 2
        assert plan.steps[0].description == "Lees bestand"
        assert plan.steps[0].tools == ["read_file"]
        assert plan.estimated_iterations == 4

    @pytest.mark.asyncio
    async def test_generate_fallback_on_bad_json(self, planner: Planner, mock_llm: AsyncMock):
        response = AsyncMock()
        response.content = "Dit is geen geldig JSON"
        response.tokens_used = 100
        response.cost_usd = 0.01
        mock_llm.chat = AsyncMock(return_value=response)

        plan = await planner.generate_plan("taak", "zero_shot", [])

        # Fallback: 2-staps plan met taak in de beschrijving
        assert len(plan.steps) == 2
        assert "taak" in plan.steps[0].description.lower()

    @pytest.mark.asyncio
    async def test_generate_plan_with_context(self, planner: Planner, mock_llm: AsyncMock):
        """Planner moet conversatiecontext meenemen in de prompt."""
        response = AsyncMock()
        response.content = '''{
            "steps": [
                {"description": "Zoek in geheugen", "tools": ["manage_memory"], "risk": "low"},
                {"description": "Voer actie uit", "tools": ["write_file"], "risk": "medium"}
            ],
            "risks": [],
            "estimated_iterations": 4
        }'''
        response.tokens_used = 200
        response.cost_usd = 0.02
        mock_llm.chat = AsyncMock(return_value=response)

        context = "Eerdere context: gebruiker werkt aan API project\nRecent besproken:\n- auth flow"
        plan = await planner.generate_plan(
            task="Voeg rate limiting toe",
            strategy="decompose",
            available_tools=["manage_memory", "write_file", "read_file"],
            context=context,
        )

        assert len(plan.steps) == 2
        # Verifieer dat context in de prompt is meegenomen
        call_args = mock_llm.chat.call_args
        messages = call_args.kwargs.get("messages") or call_args[0][0]
        user_msg = messages[1]["content"]  # messages[1] = user message
        assert "<context>" in user_msg
        assert "API project" in user_msg

    @pytest.mark.asyncio
    async def test_generate_retries_on_empty_response(self, planner: Planner, mock_llm: AsyncMock):
        """Bij lege response van model_heavy, retry met model_medium."""
        empty_response = AsyncMock()
        empty_response.content = ""
        empty_response.tokens_used = 0
        empty_response.cost_usd = 0.0

        valid_response = AsyncMock()
        valid_response.content = '{"steps": [{"description": "Stap 1", "tools": [], "risk": "low"}], "risks": [], "estimated_iterations": 2}'
        valid_response.tokens_used = 100
        valid_response.cost_usd = 0.01

        mock_llm.chat = AsyncMock(side_effect=[empty_response, valid_response])

        plan = await planner.generate_plan("test taak", "zero_shot", [])

        assert len(plan.steps) == 1
        assert plan.steps[0].description == "Stap 1"
        assert mock_llm.chat.call_count == 2


# --- improve_plan ---


class TestImprovePlan:
    @pytest.mark.asyncio
    async def test_improve_sends_feedback_in_prompt(self, planner: Planner, mock_llm: AsyncMock):
        """improve_plan stuurt origineel plan + feedback mee in de prompt."""
        response = AsyncMock()
        response.content = '''{
            "steps": [
                {"description": "Valideer input eerst", "tools": ["read_file"], "risk": "low"},
                {"description": "Schrijf output", "tools": ["write_file"], "risk": "medium"}
            ],
            "risks": [],
            "estimated_iterations": 4
        }'''
        response.tokens_used = 200
        response.cost_usd = 0.02
        mock_llm.chat = AsyncMock(return_value=response)

        original = Plan(
            task="Verwerk data",
            steps=[PlanStep(description="Schrijf output", tools=["write_file"], risk="medium")],
        )
        improved = await planner.improve_plan(
            original, "Voeg validatie stap toe voor schrijven",
            available_tools=["read_file", "write_file"],
        )

        assert len(improved.steps) == 2
        assert improved.steps[0].description == "Valideer input eerst"

        # Verifieer dat feedback en origineel plan in de prompt zitten
        call_args = mock_llm.chat.call_args
        messages = call_args.kwargs.get("messages") or call_args[0][0]
        user_msg = messages[1]["content"]
        assert "Verbeter dit plan" in user_msg
        assert "validatie" in user_msg.lower()

    @pytest.mark.asyncio
    async def test_improve_empty_feedback_returns_original(self, planner: Planner, mock_llm: AsyncMock):
        """Bij lege feedback wordt het originele plan ongewijzigd teruggegeven."""
        original = Plan(
            task="Test",
            steps=[PlanStep(description="Stap 1")],
        )
        result = await planner.improve_plan(original, "", available_tools=[])

        assert result is original
        mock_llm.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_improve_trims_long_feedback(self, planner: Planner, mock_llm: AsyncMock):
        """Feedback langer dan 800 chars wordt getrimd."""
        response = AsyncMock()
        response.content = '{"steps": [{"description": "Stap 1", "tools": [], "risk": "low"}], "risks": [], "estimated_iterations": 2}'
        response.tokens_used = 100
        response.cost_usd = 0.01
        mock_llm.chat = AsyncMock(return_value=response)

        original = Plan(task="Test", steps=[PlanStep(description="Stap 1")])
        long_feedback = "x" * 2000
        await planner.improve_plan(original, long_feedback, available_tools=[])

        call_args = mock_llm.chat.call_args
        messages = call_args.kwargs.get("messages") or call_args[0][0]
        user_msg = messages[1]["content"]
        # Feedback in de prompt mag niet langer zijn dan 800 chars
        feedback_section = user_msg.split("Feedback:\n")[1].split("\n\n")[0]
        assert len(feedback_section) <= 800


# --- review_plan ---


class TestReviewPlan:
    @pytest.mark.asyncio
    async def test_review_approved(self, settings: Settings):
        mock_llm = AsyncMock()

        # Opinion: approve
        opinion_response = AsyncMock()
        opinion_response.content = '{"analysis": "Plan is goed", "recommended_action": "retry", "confidence": 0.9, "suggestion": "Ga door"}'
        opinion_response.tokens_used = 100
        opinion_response.cost_usd = 0.01

        # Aggregatie: retry (= approved)
        agg_response = AsyncMock()
        agg_response.content = '{"recommended_action": "retry", "summary": "Plan goedgekeurd", "confidence": 0.9}'
        agg_response.tokens_used = 50
        agg_response.cost_usd = 0.005

        mock_llm.chat = AsyncMock(side_effect=[opinion_response, agg_response])

        consultation = ConsultationEngine(llm=mock_llm, settings=settings)
        planner = Planner(llm=mock_llm, consultation=consultation, settings=settings)

        plan = Plan(
            task="Test",
            steps=[PlanStep(description="Stap 1", risk="high")],
        )
        result = await planner.review_plan(plan)
        assert result.approved is True

    @pytest.mark.asyncio
    async def test_review_rejected(self, settings: Settings):
        mock_llm = AsyncMock()

        opinion_response = AsyncMock()
        opinion_response.content = '{"analysis": "Plan mist stappen", "recommended_action": "abort", "confidence": 0.8, "suggestion": "Voeg validatie toe"}'
        opinion_response.tokens_used = 100
        opinion_response.cost_usd = 0.01

        agg_response = AsyncMock()
        agg_response.content = '{"recommended_action": "abort", "summary": "Plan afgekeurd", "confidence": 0.8}'
        agg_response.tokens_used = 50
        agg_response.cost_usd = 0.005

        mock_llm.chat = AsyncMock(side_effect=[opinion_response, agg_response])

        consultation = ConsultationEngine(llm=mock_llm, settings=settings)
        planner = Planner(llm=mock_llm, consultation=consultation, settings=settings)

        plan = Plan(task="Test", steps=[PlanStep(description="Stap 1", risk="high")])
        result = await planner.review_plan(plan)
        assert result.approved is False

    @pytest.mark.asyncio
    async def test_review_no_reviewers(self, mock_llm: AsyncMock):
        settings = Settings(
            openrouter_api_key="test",
            plan_reviewer_models=[],
        )
        consultation = ConsultationEngine(llm=mock_llm, settings=settings)
        planner = Planner(llm=mock_llm, consultation=consultation, settings=settings)

        plan = Plan(task="Test", steps=[PlanStep(description="Stap 1")])
        result = await planner.review_plan(plan)
        assert result.approved is True
