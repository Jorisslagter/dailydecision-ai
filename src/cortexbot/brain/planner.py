"""Plan generatie en review voor complexe taken.

Genereert een gestructureerd plan voor complexe taken en laat dit
reviewen door meerdere externe LLMs via de ConsultationEngine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from loguru import logger

from cortexbot.brain.consultation import ConsultationEngine, _parse_json_response
from cortexbot.brain.llm import LLMClient
from cortexbot.config import Settings


# Keywords die complexiteit aangeven
_COMPLEXITY_KEYWORDS = {
    "analyseer", "refactor", "ontwerp", "architect", "migreer", "bouw",
    "implementeer", "herstructureer", "redesign", "optimize", "integreer",
    "analyse", "design", "implement", "migrate", "restructure", "build",
}

# Keywords die ambiguïteit aangeven -- open vragen zonder duidelijk doel
_AMBIGUITY_KEYWORDS = {
    "verbeteren", "verbetering", "kijken naar", "bekijken", "optimaliseren",
    "beter maken", "aanpakken", "opschonen", "opruimen", "improve",
    "look at", "check", "review", "clean up",
}

# Max grootte van plan dat in system prompt geïnjecteerd wordt
_MAX_PLAN_INJECT_CHARS = 2000


@dataclass
class PlanStep:
    description: str
    tools: list[str] = field(default_factory=list)
    risk: str = "low"


@dataclass
class Plan:
    task: str
    steps: list[PlanStep] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    estimated_iterations: int = 0
    exploration_summary: str = ""  # Samenvatting van verkenningsresultaten

    def to_text(self, max_chars: int = _MAX_PLAN_INJECT_CHARS) -> str:
        """Render plan als compacte tekst voor LLM-injectie, getrimd tot max_chars."""
        lines = [f"Plan voor: {self.task[:100]}"]
        # Exploration context meegeven zodat de agent niet opnieuw gaat verkennen
        if self.exploration_summary:
            lines.append(f"Verkenning: {self.exploration_summary}")
        for i, step in enumerate(self.steps, 1):
            tools_str = f" (tools: {', '.join(step.tools)})" if step.tools else ""
            lines.append(f"{i}. {step.description}{tools_str}")
        if self.risks:
            lines.append(f"Risico's: {', '.join(self.risks[:3])}")
        text = "\n".join(lines)
        return text[:max_chars]

    def to_display(self) -> str:
        """Render plan als leesbare tekst voor de gebruiker, met risico's en iteraties."""
        lines = [f"Plan voor: {self.task[:100]}", ""]
        for i, step in enumerate(self.steps, 1):
            parts = [f"{i}. {step.description}"]
            if step.tools:
                parts.append(f"(tools: {', '.join(step.tools)})")
            if step.risk in ("medium", "high"):
                parts.append(f"[{step.risk} risico]")
            lines.append(" ".join(parts))

        lines.append("")
        iter_str = f"Geschatte stappen: {self.estimated_iterations}" if self.estimated_iterations else ""
        risk_str = ", ".join(self.risks[:3]) if self.risks else "geen"
        summary_parts = [p for p in [iter_str, f"Risico's: {risk_str}"] if p]
        lines.append(" | ".join(summary_parts))
        return "\n".join(lines)

    def to_rich_display(self) -> str:
        """Render plan met Rich markup voor CLI-weergave (bordered panel).

        Escaped user-provided tekst om Rich markup-injectie te voorkomen.
        Gebruik to_display() voor connections zonder Rich support (Discord/API).
        """
        from rich.markup import escape

        lines = [f"[bold]{escape(self.task[:80])}[/bold]", ""]
        for i, step in enumerate(self.steps, 1):
            risk_tag = ""
            if step.risk == "high":
                risk_tag = " [red]\\[hoog risico][/red]"
            elif step.risk == "medium":
                risk_tag = " [yellow]\\[medium risico][/yellow]"
            tools_str = f" [dim]({', '.join(step.tools)})[/dim]" if step.tools else ""
            lines.append(f"  {i}. {escape(step.description)}{tools_str}{risk_tag}")
        lines.append("")

        # Footer
        parts: list[str] = []
        if self.estimated_iterations:
            parts.append(f"Geschatte stappen: {self.estimated_iterations}")
        risk_str = ", ".join(escape(r) for r in self.risks[:3]) if self.risks else "geen"
        parts.append(f"Risico's: {risk_str}")
        lines.append("[dim]" + " | ".join(parts) + "[/dim]")
        return "\n".join(lines)

    def to_markdown(self, review_feedback: str = "") -> str:
        """Render plan als markdown voor opslag in bestand."""
        lines = [f"# Plan: {self.task[:100]}", ""]
        for i, step in enumerate(self.steps, 1):
            risk_tag = ""
            if step.risk == "high":
                risk_tag = " ⚠️ **hoog risico**"
            elif step.risk == "medium":
                risk_tag = " ⚠ medium risico"
            tools_str = f" `{', '.join(step.tools)}`" if step.tools else ""
            lines.append(f"{i}. {step.description}{tools_str}{risk_tag}")
        lines.append("")
        if self.estimated_iterations:
            lines.append(f"**Geschatte stappen:** {self.estimated_iterations}")
        if self.risks:
            lines.append(f"**Risico's:** {', '.join(self.risks[:5])}")
        elif not self.risks:
            lines.append("**Risico's:** geen")
        if review_feedback:
            lines.append("")
            lines.append(f"**Review:** {review_feedback}")
        return "\n".join(lines)


@dataclass
class PlanReviewResult:
    approved: bool
    feedback: str = ""
    total_tokens: int = 0
    total_cost: float = 0.0


class Planner:
    """Genereert en reviewt plannen voor complexe taken."""

    def __init__(
        self,
        llm: LLMClient,
        consultation: ConsultationEngine,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._consultation = consultation
        self._settings = settings

    def should_plan(self, task_description: str, strategy: str) -> bool:
        """Bepaal of een taak een plan nodig heeft.

        Criteria (minstens 1 moet waar zijn):
        - Expliciete /plan prefix in de taak
        - DECOMPOSE strategie geselecteerd
        - Taak bevat complexiteits-keywords EN is langer dan 200 chars
        - Taak is langer dan 500 chars (ongeacht keywords)
        """
        if not self._settings.plan_mode_enabled:
            return False

        # Expliciete trigger
        if self.has_explicit_trigger(task_description):
            return True

        if strategy == "decompose":
            return True

        desc_lower = task_description.lower()
        has_keywords = any(kw in desc_lower for kw in _COMPLEXITY_KEYWORDS)

        if has_keywords and len(task_description) > 200:
            return True

        if len(task_description) > 500:
            return True

        return False

    @staticmethod
    def has_explicit_trigger(task_description: str) -> bool:
        """Check of de gebruiker expliciet om een plan vraagt."""
        stripped = task_description.strip().lower()
        return stripped.startswith("/plan ") or stripped == "/plan"

    @staticmethod
    def strip_plan_prefix(task_description: str) -> str:
        """Verwijder /plan prefix als die er is."""
        stripped = task_description.strip()
        if stripped.lower().startswith("/plan "):
            return stripped[6:].strip()
        if stripped.lower() == "/plan":
            return stripped
        return stripped

    async def generate_plan(
        self,
        task: str,
        strategy: str,
        available_tools: list[str],
        context: str = "",
        budget_pct: float = 1.0,
    ) -> Plan:
        """Genereer een plan voor de gegeven taak.

        Args:
            context: Optionele conversatiecontext (summary, herinneringen, recente berichten).
            budget_pct: Resterend budget als fractie (0.0-1.0). Bij krap budget
                        wordt het plan compacter gehouden.
        """
        return await self._generate(task, available_tools, context=context, budget_pct=budget_pct)

    async def improve_plan(
        self,
        plan: Plan,
        feedback: str,
        available_tools: list[str],
        context: str = "",
    ) -> Plan:
        """Verbeter een plan op basis van review feedback.

        Args:
            plan: Het originele plan dat verbeterd moet worden.
            feedback: Review feedback (max 800 chars, wordt getrimd).
            available_tools: Beschikbare tools.
            context: Optionele conversatiecontext.
        """
        # Validatie: feedback trimmen en sanitizen
        feedback = str(feedback)[:800].strip()
        if not feedback:
            logger.warning("improve_plan aangeroepen zonder feedback, return origineel plan")
            return plan

        return await self._generate(
            plan.task, available_tools, context=context,
            previous_plan=plan, feedback=feedback,
        )

    async def _generate(
        self,
        task: str,
        available_tools: list[str],
        context: str = "",
        previous_plan: Plan | None = None,
        feedback: str = "",
        budget_pct: float = 1.0,
    ) -> Plan:
        """Interne plan-generatie die zowel nieuw als verbeterd plan ondersteunt."""
        tools_str = ", ".join(available_tools[:20])  # Beperk voor prompt-lengte

        system_msg = (
            "Je bent een taakplanner. Je output is ALLEEN valide JSON, geen markdown, geen uitleg.\n"
            "Antwoord altijd met exact dit JSON-formaat:\n"
            '{"steps":[{"description":"...","tools":["tool_naam"],"risk":"low|medium|high"}],'
            '"risks":["..."],"estimated_iterations":3}'
        )

        if previous_plan and feedback:
            user_msg = (
                f"Verbeter dit plan op basis van de feedback.\n\n"
                f"Origineel plan:\n{previous_plan.to_text(max_chars=1500)}\n\n"
                f"Feedback:\n{feedback}\n\n"
                f"Taak: {task[:500]}\n\n"
            )
        else:
            user_msg = (
                f"GEBRUIKERSVERZOEK (voer dit LETTERLIJK uit):\n\"{task[:500]}\"\n\n"
                "Maak een plan dat PRECIES dit verzoek adresseert.\n\n"
            )

        if context:
            user_msg += f"<context>\n{context[:600]}\n</context>\n\n"

        # Budget-aware planning: bij krap budget, beperk het plan
        max_steps = 6
        budget_hint = ""
        if budget_pct < 0.3:
            max_steps = 3
            budget_hint = (
                "BUDGET BEPERKT: Er is weinig budget over. Maak een KORT plan (max 3 stappen). "
                "Geen verkennende stappen -- ga direct naar de kern. "
                "Gebruik waar mogelijk parallelle tool calls (meerdere tools per stap).\n"
            )
        elif budget_pct < 0.6:
            max_steps = 4
            budget_hint = (
                "BUDGET KRAP: Houd het plan compact (max 4 stappen). "
                "Combineer verkennende stappen en gebruik parallelle tool calls.\n"
            )

        # Ambiguiteitsdetectie: bij open/vage vragen, voeg ask_user als vroege stap toe
        ambiguity_hint = ""
        task_lower = task.lower()
        is_ambiguous = any(kw in task_lower for kw in _AMBIGUITY_KEYWORDS) and "?" not in task[-20:]
        if is_ambiguous and not (previous_plan and feedback):
            ambiguity_hint = (
                "OPEN VRAAG: De taak is vaag/breed. Voeg ask_user als stap 1 of 2 toe om "
                "de gebruiker te vragen welk aspect prioriteit heeft VOORDAT je gaat verkennen.\n"
            )

        user_msg += (
            f"Beschikbare tools: {tools_str}\n\n"
            f"{budget_hint}"
            f"{ambiguity_hint}"
            "Eisen:\n"
            f"- Minimaal 2, maximaal {max_steps} concrete stappen\n"
            "- Begin met verkennende stappen (read_file, grep_search, list_dir) als het probleem niet helder is\n"
            "- Elke stap beschrijft WAT er gedaan wordt (niet 'voer uit')\n"
            "- tools: alleen tools uit de lijst hierboven, of leeg\n"
            "- risk: 'medium' voor schrijf/externe acties, anders 'low'\n"
            "- Bij complexe taken: gebruik spawn_agent voor parallelle verkenning\n"
        )

        # Plan tier selectie: standaard plan_light, escaleer op complexiteit
        # Bij generatie weten we nog niet het aantal stappen, maar we kunnen
        # op task keywords al inschatten of het complex is
        from cortexbot.brain.router import HIGH_RISK_ACTIONS
        task_lower = task.lower()
        has_risk_hint = any(kw in task_lower for kw in HIGH_RISK_ACTIONS)
        is_complex = any(kw in task_lower for kw in _COMPLEXITY_KEYWORDS) and len(task) > 150

        if has_risk_hint:
            plan_model = self._settings.model_plan_heavy
        elif is_complex:
            plan_model = self._settings.model_plan_medium or self._settings.model_plan or self._settings.model_expert
        else:
            plan_model = self._settings.model_plan_light

        fallbacks = [plan_model, self._settings.model_heavy]
        # Deduplicate met behoud van volgorde
        seen: set[str] = set()
        models = [m for m in fallbacks if m not in seen and not seen.add(m)]  # type: ignore[func-returns-value]
        for model in models:
            try:
                response = await self._llm.chat(
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    model=model,
                    temperature=0.3,
                    max_tokens=1024,
                    caller="planner",
                )
            except Exception as e:
                logger.warning("Plan model {} fout: {}", model, e)
                continue
            if response.content and response.content.strip():
                logger.debug("Plan gegenereerd door model: {}", model)
                return self._parse_plan(task, response.content)
            logger.warning("Plan model {} gaf lege response, probeer volgende", model)

        return self._parse_plan(task, "")

    async def review_plan(self, plan: Plan) -> PlanReviewResult:
        """Laat het plan reviewen door externe modellen.

        Laag-risico plannen (geen high-risk stappen) worden automatisch
        goedgekeurd om onnodige kosten en vertraging te voorkomen.
        """
        has_high_risk = any(s.risk == "high" for s in plan.steps)

        # Skip review voor plannen zonder high-risk stappen
        if not has_high_risk:
            logger.info("Plan review overgeslagen: geen high-risk stappen")
            return PlanReviewResult(approved=True, feedback="Auto-goedgekeurd (geen high-risk stappen).")

        plan_text = plan.to_text(max_chars=2000)

        models = self._settings.plan_reviewer_models[:2]
        if not models:
            return PlanReviewResult(approved=True, feedback="Geen reviewers geconfigureerd.")

        models_with_focus = {}
        focus_labels = [
            "haalbaarheid en volledigheid -- mist het plan stappen of zijn er risico's?",
            "efficiëntie en volgorde -- kan het plan efficiënter uitgevoerd worden?",
        ]
        for i, m in enumerate(models):
            models_with_focus[m] = focus_labels[i % len(focus_labels)]

        question = (
            "Review dit plan. Is het goed genoeg om uit te voeren?\n\n"
            "BELANGRIJK:\n"
            "- Keur GOED tenzij er een concreet probleem is dat tot dataverlies of schade kan leiden\n"
            "- Vraag NIET om backup stappen, version control checks, of stakeholder validatie\n"
            "- Vraag NIET om extra veiligheidsstappen voor lokale bestandswijzigingen\n"
            "- Focus alleen op: ontbrekende kritieke stappen, verkeerde volgorde, of onmogelijke acties\n"
            "- Bij twijfel: approve"
        )

        result = await self._consultation.consult(
            context=plan_text,
            question=question,
            models_with_focus=models_with_focus,
        )

        # Consensus: approved als meerderheid niet "abort" adviseert
        approved = result.recommended_action != "abort"

        # Feedback met duidelijke provider labels (korte model-naam)
        feedback_parts = [result.consensus]
        for opinion in result.opinions:
            if opinion.suggestion:
                short_name = opinion.model.split("/")[-1] if "/" in opinion.model else opinion.model
                feedback_parts.append(f"[{short_name}]: {opinion.suggestion[:200]}")

        return PlanReviewResult(
            approved=approved,
            feedback="\n".join(feedback_parts)[:800],
            total_tokens=result.total_tokens,
            total_cost=result.total_cost,
        )

    @staticmethod
    def _parse_plan(task: str, response: str) -> Plan:
        """Parse plan uit LLM JSON response."""
        logger.debug("Plan LLM response: {}", response[:500])
        parsed = _parse_json_response(response)

        steps: list[PlanStep] = []
        for step_data in parsed.get("steps", []):
            if isinstance(step_data, dict):
                steps.append(PlanStep(
                    description=str(step_data.get("description", "")),
                    tools=step_data.get("tools", []),
                    risk=str(step_data.get("risk", "low")),
                ))

        if not steps:
            # Fallback: minimaal 2-staps plan op basis van de taak
            logger.warning("Plan generatie fallback: geen stappen geparsed voor taak '{}'", task[:80])
            steps = [
                PlanStep(description=f"Analyseer de taak: {task[:100]}", risk="low"),
                PlanStep(description="Voer de benodigde acties uit op basis van analyse", risk="medium"),
            ]

        return Plan(
            task=task[:200],
            steps=steps,
            risks=parsed.get("risks", []),
            estimated_iterations=parsed.get("estimated_iterations", len(steps) * 2),
        )


# ---------------------------------------------------------------------------
# StepTracker -- stap-niveau tracking voor de agent loop
# ---------------------------------------------------------------------------

_MAX_ERROR_LENGTH = 200
_MAX_ERRORS_PER_STEP = 10


@dataclass
class ActiveStep:
    description: str
    idx: int             # 0-based
    total: int
    errors: list[str] = field(default_factory=list)
    tool_calls: int = 0
    retries: int = 0
    status: str = "active"   # active | completed | failed | skipped


class StepTracker:
    """Bijhoudt welke stap actief is, fouten per stap, en biedt context aan healer en LLM."""

    def __init__(self, plan: Plan | None = None) -> None:
        self._mode = "plan" if plan else "tasks"
        self._history: list[ActiveStep] = []
        self._current: ActiveStep | None = None

        if plan:
            total = len(plan.steps)
            self._total = total
            if total > 0:
                self._current = ActiveStep(
                    description=plan.steps[0].description,
                    idx=0,
                    total=total,
                )
        else:
            self._total = 0   # groeit dynamisch via task callbacks

    # ── Plan-modus: aangeroepen vanuit _run_agent_loop ──

    def record_tool_call(self) -> None:
        if self._current:
            self._current.tool_calls += 1

    def record_error(self, error: str) -> None:
        if self._current:
            if len(self._current.errors) < _MAX_ERRORS_PER_STEP:
                self._current.errors.append(error[:_MAX_ERROR_LENGTH])
            self._current.status = "failed"

    def record_retry(self) -> None:
        if self._current:
            self._current.retries += 1

    def advance(self, skipped: bool = False) -> None:
        if self._current:
            if self._current.status == "active":
                self._current.status = "skipped" if skipped else "completed"
            self._history.append(self._current)
            next_idx = self._current.idx + 1
            if next_idx < self._total:
                self._current = ActiveStep(
                    description="",   # wordt gezet via set_current_description
                    idx=next_idx,
                    total=self._total,
                )
            else:
                self._current = None

    def set_current_description(self, description: str) -> None:
        """Zet de beschrijving van de huidige stap (uit plan.steps[idx])."""
        if self._current:
            self._current.description = description[:200]

    @property
    def current_idx(self) -> int:
        return self._current.idx if self._current else -1

    @property
    def is_complete(self) -> bool:
        return self._current is None and len(self._history) > 0

    # ── Task-modus: callback van TaskTracker ──

    def on_task_status_change(self, subject: str, status: str) -> None:
        if status == "in_progress":
            if self._current and self._current.status == "active":
                self._current.status = "completed"
                self._history.append(self._current)
            self._total += 1
            self._current = ActiveStep(
                description=subject[:200],
                idx=len(self._history),
                total=self._total,
            )
        elif status == "completed" and self._current:
            if self._current.description == subject[:200]:
                self._current.status = "completed"
                self._history.append(self._current)
                self._current = None

    # ── Output voor healer, LLM en logs ──

    @property
    def has_errors(self) -> bool:
        return any(s.errors for s in self._history) or (
            bool(self._current and self._current.errors)
        )

    def failure_context(self) -> str:
        """Geformatteerde stap-context voor de healer."""
        lines = []
        all_steps = self._history + ([self._current] if self._current else [])
        symbols = {"completed": "✓", "failed": "✗", "skipped": "~", "active": "►"}
        for s in all_steps:
            symbol = symbols.get(s.status, "?")
            line = f"  {symbol} Stap {s.idx + 1}/{s.total}: '{s.description}' [{s.status}]"
            for e in s.errors:
                line += f"\n      Fout: {e}"
            if s.retries:
                line += f"\n      Geprobeerd: {s.retries + 1}x"
            lines.append(line)
        return "\n".join(lines) if lines else ""

    def resume_from(self, idx: int, plan: "Plan") -> None:
        """Herstel StepTracker naar de juiste staat voor een healing retry.

        Markeert stappen 0..idx-1 als completed, zet de huidige stap op idx.
        """
        if idx < 0 or idx >= len(plan.steps):
            logger.warning(
                "StepTracker.resume_from: ongeldige idx={}, plan heeft {} stappen -- volledige herstart",
                idx, len(plan.steps),
            )
            return
        self._history.clear()
        for i in range(idx):
            self._history.append(ActiveStep(
                description=plan.steps[i].description,
                idx=i,
                total=self._total,
                status="completed",
            ))
        self._current = ActiveStep(
            description=plan.steps[idx].description,
            idx=idx,
            total=self._total,
            # status="active" is de standaard -- stap wordt opnieuw geprobeerd
        )

    def resume_prompt(self) -> str:
        """Injecteer na healing zodat Cortex weet waar hij verdergaat."""
        current = self._current
        if not current:
            return ""
        done = [s for s in self._history if s.status == "completed"]
        parts = [f"Je was bezig met stap {current.idx + 1}/{current.total}: '{current.description}'."]
        if done:
            done_desc = ", ".join(f"'{s.description}'" for s in done)
            parts.append(f"Al afgerond: {done_desc}.")
        if current.errors:
            parts.append(f"Dit mislukte de vorige keer: {current.errors[-1]}")
        parts.append("Ga direct verder vanaf deze stap.")
        return " ".join(parts)
