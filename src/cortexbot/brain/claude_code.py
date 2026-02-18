"""Claude Agent SDK client voor gratis reasoning via Claude Code abonnement.

Vervangt OpenRouter voor pure reasoning calls (geen tools, geen streaming)
naar Anthropic modellen. Vereist een actief Claude Pro/Max abonnement en
de `claude-agent-sdk` package.
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from cortexbot.models.types import LLMResponse

# Geschatte tokens per karakter (conservatief voor Anthropic tokenizer)
_CHARS_PER_TOKEN = 3.5


def _estimate_tokens(text: str) -> int:
    """Schat token count op basis van karakters."""
    return max(1, int(len(text) / _CHARS_PER_TOKEN))


class ClaudeCodeClient:
    """Thin wrapper rond de Claude Agent SDK voor pure reasoning calls.

    Gebruikt query() met max_turns=1 en geen tools, zodat de SDK alleen
    een tekst-antwoord genereert zonder agent-loop of file operaties.
    """

    def __init__(self, allowed_models: list[str] | None = None) -> None:
        self._allowed_models = set(allowed_models or [])
        self._available: bool | None = None  # lazy check

    def _check_available(self) -> bool:
        """Lazy check of claude-agent-sdk geinstalleerd is."""
        if self._available is not None:
            return self._available
        try:
            import claude_agent_sdk  # noqa: F401

            self._available = True
        except ImportError:
            self._available = False
            logger.info("claude-agent-sdk niet geinstalleerd, SDK routing uitgeschakeld")
        return self._available

    def can_handle(self, model: str) -> bool:
        """Check of dit model via de SDK kan lopen."""
        if not self._check_available():
            return False
        return model in self._allowed_models

    @staticmethod
    def _model_id(openrouter_model: str) -> str:
        """Converteer OpenRouter model naam naar Claude SDK model ID.

        OpenRouter: "anthropic/claude-opus-4-6" -> SDK: "claude-opus-4-6"
        """
        if "/" in openrouter_model:
            return openrouter_model.split("/", 1)[1]
        return openrouter_model

    @staticmethod
    def _messages_to_prompt(messages: list[dict[str, Any]]) -> tuple[str | None, str]:
        """Converteer OpenAI-stijl messages naar (system_prompt, user_prompt).

        Scheidt system messages (worden system_prompt) van de rest
        (wordt een gestructureerde prompt string).
        """
        system_parts: list[str] = []
        conversation_parts: list[str] = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            # Content kan een lijst zijn (vision messages etc.)
            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block["text"])
                content = "\n".join(text_parts)

            if not content:
                continue

            if role == "system":
                system_parts.append(content)
            elif role == "user":
                conversation_parts.append(f"User: {content}")
            elif role == "assistant":
                conversation_parts.append(f"Assistant: {content}")

        system_prompt = "\n\n".join(system_parts) if system_parts else None
        user_prompt = "\n\n".join(conversation_parts) if conversation_parts else ""

        return system_prompt, user_prompt

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Pure reasoning call via Claude Agent SDK.

        Raises bij fouten zodat de caller kan fallbacken naar OpenRouter.
        """
        sdk_model = self._model_id(model)
        system_prompt, user_prompt = self._messages_to_prompt(messages)

        if not user_prompt:
            raise ValueError("Geen user content in messages voor SDK call")

        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeAgentOptions,
            ResultMessage,
            TextBlock,
            query,
        )

        options = ClaudeAgentOptions(
            model=sdk_model,
            system_prompt=system_prompt,
            max_turns=1,
            allowed_tools=[],  # Geen tools = pure reasoning
        )

        logger.debug(
            "Claude SDK request: model={}, prompt_len={}, system_len={}",
            sdk_model,
            len(user_prompt),
            len(system_prompt) if system_prompt else 0,
        )

        # Verzamel response
        content_parts: list[str] = []
        total_cost: float = 0.0
        result_tokens: int = 0

        async for message in query(prompt=user_prompt, options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        content_parts.append(block.text)
            elif isinstance(message, ResultMessage):
                total_cost = message.total_cost_usd or 0.0
                if message.usage:
                    result_tokens = message.usage.get("total_tokens", 0)

        content = "".join(content_parts)

        # Schat tokens als de SDK geen count geeft
        if result_tokens == 0:
            input_text = (system_prompt or "") + user_prompt
            result_tokens = _estimate_tokens(input_text) + _estimate_tokens(content)

        logger.debug(
            "Claude SDK response: model={}, content_len={}, tokens_est={}, cost={}",
            sdk_model,
            len(content),
            result_tokens,
            total_cost,
        )

        return LLMResponse(
            content=content,
            tool_calls=[],
            model=sdk_model,
            tokens_used=result_tokens,
            cost_usd=total_cost,
            finish_reason="stop",
        )
