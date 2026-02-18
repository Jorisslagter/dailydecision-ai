"""Response Evaluator -- beoordeelt of een antwoord de gebruiker daadwerkelijk helpt."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from cortexbot.brain.llm import LLMClient

EVALUATION_PROMPT = """Beoordeel of het volgende antwoord de gebruiker daadwerkelijk heeft geholpen.

<task>{task}</task>
<response>{response}</response>
<context>
Iteraties: {iterations}
Errors tijdens uitvoering: {errors}
</context>

Regels:
- Een antwoord is NIET helpend als het zegt dat iets niet kan, niet ondersteund wordt, of geen actie onderneemt terwijl dat wel verwacht werd.
- Een antwoord IS helpend als het de vraag beantwoordt, een actie uitvoert, of nuttige informatie geeft.
- Bij twijfel: markeer als helpend (vermijd false positives).

Als het antwoord NIET helpend is, categoriseer het probleem:
- parse_failure: kon input niet verwerken (bijv. bestandsformaat niet ondersteund)
- missing_capability: mist een tool of vaardigheid om de taak uit te voeren
- insufficient_info: te weinig informatie om de taak te voltooien
- request_unclear: verzoek was onduidelijk of ambigu

Antwoord ALLEEN in dit JSON formaat:
{{"is_helpful": true}}
of
{{"is_helpful": false, "gap_type": "categorie", "reason": "korte uitleg (max 1 zin)"}}"""


@dataclass
class EvaluationResult:
    """Resultaat van een response evaluatie."""

    is_helpful: bool = True
    gap_type: str = ""
    gap_reason: str = ""
    tokens_used: int = 0
    cost_usd: float = 0.0


class ResponseEvaluator:
    """Beoordeelt of een LLM response de gebruiker daadwerkelijk heeft geholpen."""

    def __init__(self, llm: LLMClient, model: str) -> None:
        self._llm = llm
        self._model = model

    async def evaluate(
        self,
        task: str,
        response: str,
        iterations: int,
        errors: list[str],
        budget_remaining: int = 0,
        min_budget: int = 500,
    ) -> EvaluationResult:
        """Evalueer of de response helpend is.

        Skipt evaluatie bij lege responses of onvoldoende budget.
        Bij fouten wordt is_helpful=True aangenomen (voorkomen false positives).
        """
        # Skip bij lege response
        if not response or not response.strip():
            return EvaluationResult(is_helpful=True)

        # Budget check: niet evalueren als er te weinig tokens over zijn
        if min_budget > 0 and 0 < budget_remaining < min_budget:
            logger.debug("Evaluator: overgeslagen (budget {} < min {})", budget_remaining, min_budget)
            return EvaluationResult(is_helpful=True)

        prompt = EVALUATION_PROMPT.format(
            task=task[:500],
            response=response[:1000],
            iterations=iterations,
            errors=", ".join(errors) if errors else "geen",
        )

        try:
            llm_response = await self._llm.chat(
                [{"role": "user", "content": prompt}],
                model=self._model,
                temperature=0.2,
                max_tokens=150,
                caller="evaluator",
            )

            raw = llm_response.content.strip()
            if not raw:
                logger.debug("Evaluator: leeg antwoord van LLM, assume helpful")
                return EvaluationResult(
                    is_helpful=True,
                    tokens_used=llm_response.tokens_used,
                    cost_usd=llm_response.cost_usd,
                )

            data = json.loads(raw)
            is_helpful = data.get("is_helpful", True)

            return EvaluationResult(
                is_helpful=is_helpful,
                gap_type=data.get("gap_type", "") if not is_helpful else "",
                gap_reason=data.get("reason", "") if not is_helpful else "",
                tokens_used=llm_response.tokens_used,
                cost_usd=llm_response.cost_usd,
            )

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Evaluator parse fout: {} -- assume helpful", e)
            return EvaluationResult(is_helpful=True)
        except Exception as e:
            logger.error("Evaluator fout: {} -- assume helpful", e)
            return EvaluationResult(is_helpful=True)
