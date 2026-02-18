"""Multi-LLM consultatie engine voor stall recovery en plan review.

Stuurt dezelfde context naar meerdere modellen (via OpenRouter) met
model-specifieke focus-prompts. Aggregeert de resultaten via het
LIGHT model tot een consensus met aanbevolen actie.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from pydantic import BaseModel, ValidationError

from cortexbot.brain.llm import LLMClient
from cortexbot.config import Settings


# --- Output schema (Pydantic validatie) ---


class OpinionSchema(BaseModel):
    """Gevalideerde opinie van een enkel model."""

    model: str
    focus: str
    analysis: str
    recommended_action: str  # "retry" | "abort" | "modify"
    confidence: float  # 0.0 - 1.0
    suggestion: str  # Concreet advies


class ConsensusSchema(BaseModel):
    """Gevalideerde consensus over meerdere opinies."""

    recommended_action: str  # "retry" | "abort" | "modify"
    summary: str
    confidence: float


# --- Dataclasses (intern gebruik) ---


@dataclass
class Opinion:
    model: str
    focus: str
    analysis: str
    recommended_action: str
    confidence: float
    suggestion: str
    tokens_used: int = 0
    cost_usd: float = 0.0


@dataclass
class ConsultationResult:
    opinions: list[Opinion] = field(default_factory=list)
    consensus: str = ""
    recommended_action: str = "abort"
    confidence: float = 0.0
    total_tokens: int = 0
    total_cost: float = 0.0


# --- Consultatie Engine ---

# Max lengte voor context dat naar consultatie-modellen gaat
_MAX_CONTEXT_CHARS = 4000
_MAX_QUESTION_CHARS = 1000
_CONSULTATION_TIMEOUT = 30  # seconden per model call


class ConsultationEngine:
    """Parallel multi-LLM consultatie met focus-prompts en consensus aggregatie."""

    def __init__(self, llm: LLMClient, settings: Settings) -> None:
        self._llm = llm
        self._settings = settings

    async def consult(
        self,
        context: str,
        question: str,
        models_with_focus: dict[str, str],
    ) -> ConsultationResult:
        """Consulteer meerdere modellen parallel en aggregeer tot consensus.

        Args:
            context: De context (stall info, plan, etc.) -- wordt getrimd.
            question: De vraag aan de modellen.
            models_with_focus: Dict van model_id -> focus-prompt.

        Returns:
            ConsultationResult met opinies en consensus.
        """
        # Input sanitization: trim en strip
        context = _sanitize_input(context, _MAX_CONTEXT_CHARS)
        question = _sanitize_input(question, _MAX_QUESTION_CHARS)

        if not models_with_focus:
            return ConsultationResult()

        # Parallel calls met strikte timeout
        tasks = [
            self._get_opinion(model, focus, context, question)
            for model, focus in models_with_focus.items()
        ]

        try:
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=_CONSULTATION_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.warning("Consultatie timeout na {}s", _CONSULTATION_TIMEOUT)
            results = []

        # Filter succesvolle opinies
        opinions: list[Opinion] = []
        for r in results:
            if isinstance(r, Opinion):
                opinions.append(r)
            elif isinstance(r, Exception):
                logger.warning("Consultatie model fout: {}", r)

        if not opinions:
            return ConsultationResult(
                consensus="Geen modellen konden een advies geven.",
                recommended_action="abort",
            )

        total_tokens = sum(o.tokens_used for o in opinions)
        total_cost = sum(o.cost_usd for o in opinions)

        # Aggregeer via LIGHT model
        consensus_result = await self._aggregate(opinions)
        consensus_result.opinions = opinions
        consensus_result.total_tokens = total_tokens + (
            consensus_result.total_tokens  # tokens van aggregatie
        )
        consensus_result.total_cost = total_cost + consensus_result.total_cost

        return consensus_result

    async def _get_opinion(
        self,
        model: str,
        focus: str,
        context: str,
        question: str,
    ) -> Opinion:
        """Haal een opinie op van een enkel model."""
        prompt = (
            f"Je bent een AI consultant met focus op: {focus}\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"VRAAG:\n{question}\n\n"
            "Geef je analyse in het volgende JSON formaat (ALLEEN JSON, geen markdown):\n"
            "{\n"
            '  "analysis": "Korte analyse van het probleem",\n'
            '  "recommended_action": "retry|abort|modify",\n'
            '  "confidence": 0.0-1.0,\n'
            '  "suggestion": "Concreet advies wat te doen"\n'
            "}"
        )

        response = await self._llm.chat(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=0.3,
            max_tokens=512,
            caller="consultation",
        )

        # Parse JSON uit response
        parsed = _parse_json_response(response.content)
        try:
            validated = OpinionSchema(
                model=model,
                focus=focus,
                analysis=parsed.get("analysis", response.content[:200]),
                recommended_action=parsed.get("recommended_action", "abort"),
                confidence=min(1.0, max(0.0, float(parsed.get("confidence", 0.5)))),
                suggestion=parsed.get("suggestion", "Geen concreet advies."),
            )
        except (ValidationError, ValueError, TypeError):
            # Fallback: gebruik raw response
            return Opinion(
                model=model,
                focus=focus,
                analysis=response.content[:200],
                recommended_action="abort",
                confidence=0.3,
                suggestion="Geen gestructureerd advies beschikbaar.",
                tokens_used=response.tokens_used,
                cost_usd=response.cost_usd,
            )

        return Opinion(
            model=validated.model,
            focus=validated.focus,
            analysis=validated.analysis,
            recommended_action=validated.recommended_action,
            confidence=validated.confidence,
            suggestion=validated.suggestion,
            tokens_used=response.tokens_used,
            cost_usd=response.cost_usd,
        )

    async def _aggregate(self, opinions: list[Opinion]) -> ConsultationResult:
        """Aggregeer opinies tot consensus via LIGHT model."""
        summaries = "\n\n".join(
            f"[{o.model}] ({o.focus})\n"
            f"Actie: {o.recommended_action} (confidence: {o.confidence:.1f})\n"
            f"Analyse: {o.analysis}\n"
            f"Advies: {o.suggestion}"
            for o in opinions
        )

        prompt = (
            "Je bent een neutrale aggregator. Hieronder staan adviezen van meerdere AI modellen.\n\n"
            f"{summaries}\n\n"
            "Geef een consensus in JSON (ALLEEN JSON, geen markdown):\n"
            "{\n"
            '  "recommended_action": "retry|abort|modify",\n'
            '  "summary": "Korte samenvatting van het gezamenlijke advies (max 200 chars)",\n'
            '  "confidence": 0.0-1.0\n'
            "}"
        )

        try:
            response = await asyncio.wait_for(
                self._llm.chat(
                    messages=[{"role": "user", "content": prompt}],
                    model=self._settings.model_light,
                    temperature=0.1,
                    max_tokens=256,
                    caller="consultation",
                ),
                timeout=_CONSULTATION_TIMEOUT,
            )
        except (asyncio.TimeoutError, Exception) as e:
            logger.warning("Aggregatie mislukt: {}", e)
            # Fallback: meerderheidsstemming
            return _majority_vote(opinions)

        parsed = _parse_json_response(response.content)
        try:
            validated = ConsensusSchema(
                recommended_action=parsed.get("recommended_action", "abort"),
                summary=parsed.get("summary", "Geen consensus bereikt."),
                confidence=min(1.0, max(0.0, float(parsed.get("confidence", 0.5)))),
            )
        except (ValidationError, ValueError, TypeError):
            return _majority_vote(opinions)

        return ConsultationResult(
            consensus=validated.summary,
            recommended_action=validated.recommended_action,
            confidence=validated.confidence,
            total_tokens=response.tokens_used,
            total_cost=response.cost_usd,
        )


# --- Hulpfuncties ---


def _sanitize_input(text: str, max_chars: int) -> str:
    """Trim en strip input tekst voor veilige LLM consumptie."""
    # Verwijder null bytes en control characters (behalve newline/tab)
    cleaned = "".join(
        c for c in text if c in ("\n", "\t") or (ord(c) >= 32 and ord(c) != 127)
    )
    return cleaned[:max_chars].strip()


def _parse_json_response(text: str) -> dict[str, Any]:
    """Probeer JSON te extraheren uit LLM response (met markdown-stripping)."""
    # Strip markdown code blocks
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        # Verwijder eerste en laatste regel (```json en ```)
        lines = [line for line in lines[1:] if not line.strip().startswith("```")]
        stripped = "\n".join(lines)

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        # Probeer JSON te vinden in de tekst
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {}


def _majority_vote(opinions: list[Opinion]) -> ConsultationResult:
    """Fallback: bepaal consensus via meerderheidsstemming."""
    action_counts: dict[str, int] = {}
    for o in opinions:
        action_counts[o.recommended_action] = action_counts.get(o.recommended_action, 0) + 1

    majority_action = max(action_counts, key=action_counts.get) if action_counts else "abort"
    suggestions = [o.suggestion for o in opinions if o.suggestion]
    avg_confidence = sum(o.confidence for o in opinions) / len(opinions) if opinions else 0.0

    return ConsultationResult(
        consensus=f"Meerderheid ({action_counts.get(majority_action, 0)}/{len(opinions)}) adviseert: {majority_action}. "
        + (suggestions[0][:150] if suggestions else ""),
        recommended_action=majority_action,
        confidence=avg_confidence,
    )
