"""ConditionEvaluator -- evalueer CBS flow conditions."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from cortexbot.brain.cbs.models import FlowCondition
from cortexbot.brain.cbs.state import FlowInstance

if TYPE_CHECKING:
    from cortexbot.brain.llm import LLMClient


TRUST_RANK = {"owner": 0, "trusted": 1, "external": 2}

# Regex om {extract:prompt} te parsen
_EXTRACT_RE = re.compile(r"\{extract:(.+?)\}", re.DOTALL)


class ConditionEvaluator:
    """Evalueer flow conditions programmatisch of via LLM."""

    def __init__(self, llm: LLMClient | None = None, light_model: str = "") -> None:
        self._llm = llm
        self._light_model = light_model

    async def evaluate(
        self,
        condition: FlowCondition,
        instance: FlowInstance,
        *,
        user_message: str = "",
        llm_response: str = "",
        tool_calls: list[tuple[str, dict]] | None = None,
        context: dict[str, Any] | None = None,
        hormonal_state: Any | None = None,
    ) -> bool:
        """Evalueer een conditie. Retourneert True als de conditie geldt."""
        ctype = condition.type

        if ctype == "tool_called":
            return self._eval_tool_called(condition, tool_calls or [])

        if ctype == "message_pattern":
            return self._eval_pattern(condition.pattern, user_message)

        if ctype == "response_contains":
            return self._eval_pattern(condition.pattern, llm_response)

        if ctype == "variable_set":
            val = instance.variables.get(condition.field, "")
            return bool(val)

        if ctype == "variable_equals":
            val = instance.variables.get(condition.field)
            return val == condition.value

        if ctype == "turns_in_step":
            target = int(condition.value) if condition.value is not None else 0
            return instance.step_turns >= target

        if ctype == "context":
            return self._eval_context(condition, context or {})

        if ctype == "trust_level":
            trust = (context or {}).get("trust_level", "external")
            return trust == condition.value

        if ctype == "hormonal":
            return self._eval_hormonal(condition, hormonal_state)

        if ctype == "composite":
            return await self._eval_composite(
                condition, instance,
                user_message=user_message, llm_response=llm_response,
                tool_calls=tool_calls, context=context,
                hormonal_state=hormonal_state,
            )

        if ctype == "llm_eval":
            return await self._eval_llm(
                condition.question, user_message, llm_response
            )

        if ctype == "fallback":
            step_id = instance.current_step_id
            count = instance.fallback_counts.get(step_id, 0)
            max_rep = condition.max_repeats or 999
            return count < max_rep

        logger.debug("Onbekend condition type: {}", ctype)
        return False

    def _eval_tool_called(
        self, condition: FlowCondition, tool_calls: list[tuple[str, dict]]
    ) -> bool:
        return any(name == condition.tool for name, _ in tool_calls)

    def _eval_pattern(self, pattern: str, text: str) -> bool:
        if not pattern or not text:
            return False
        try:
            return bool(re.search(pattern, text, re.IGNORECASE))
        except re.error:
            return False

    def _eval_context(self, condition: FlowCondition, context: dict[str, Any]) -> bool:
        if condition.operator == "exists":
            return condition.field in context and bool(context[condition.field])
        if condition.operator == "equals":
            return context.get(condition.field) == condition.value
        # Default: veld bestaat
        return condition.field in context

    def _eval_hormonal(self, condition: FlowCondition, state: Any) -> bool:
        if not state or not condition.field:
            return False
        level = getattr(state, condition.field, None)
        if level is None:
            return False
        target = float(condition.value) if condition.value is not None else 0.5
        op = condition.operator or "gt"
        if op == "gt":
            return level > target
        if op == "lt":
            return level < target
        if op == "equals":
            return abs(level - target) < 0.05
        return False

    async def _eval_composite(
        self,
        condition: FlowCondition,
        instance: FlowInstance,
        **kwargs: Any,
    ) -> bool:
        results = [
            await self.evaluate(sub, instance, **kwargs)
            for sub in condition.conditions
        ]
        if condition.logic == "or":
            return any(results)
        return all(results)

    async def _eval_llm(
        self, question: str, user_message: str, llm_response: str
    ) -> bool:
        """Evalueer een conditie via LLM (duur -- alleen als laatste resort)."""
        if not self._llm or not question:
            return False

        prompt = (
            "Beantwoord de volgende vraag met ALLEEN 'ja' of 'nee'.\n\n"
            f"Context:\n"
            f"<user_message>{user_message}</user_message>\n"
            f"<assistant_response>{llm_response}</assistant_response>\n\n"
            f"Vraag: {question}\n\nAntwoord:"
        )
        try:
            response = await self._llm.chat(
                [{"role": "user", "content": prompt}],
                self._light_model,
                [],
                caller="cbs",
            )
            answer = response.content.strip().lower()
            return answer.startswith("ja")
        except Exception as e:
            logger.warning("CBS llm_eval mislukt: {}", e)
            return False

    async def extract_value(
        self, extract_prompt: str, user_message: str, llm_response: str
    ) -> str:
        """Extraheer een waarde via LLM uit de {extract:prompt} syntax."""
        if not self._llm or not extract_prompt:
            return ""

        prompt = (
            f"{extract_prompt}\n\n"
            "Context:\n"
            f"<user_message>{user_message}</user_message>\n"
            f"<assistant_response>{llm_response}</assistant_response>\n\n"
            "Antwoord met ALLEEN de gevraagde waarde, niets anders."
        )
        try:
            response = await self._llm.chat(
                [{"role": "user", "content": prompt}],
                self._light_model,
                [],
                caller="cbs",
            )
            return response.content.strip()
        except Exception as e:
            logger.warning("CBS extract mislukt: {}", e)
            return ""


def parse_extract_prompts(set_dict: dict[str, str]) -> dict[str, str]:
    """Parse {extract:prompt} uit een set-dict. Retourneert {variabele: prompt}."""
    extracts: dict[str, str] = {}
    for var_name, value in set_dict.items():
        if not isinstance(value, str):
            continue
        match = _EXTRACT_RE.search(value)
        if match:
            extracts[var_name] = match.group(1)
    return extracts
