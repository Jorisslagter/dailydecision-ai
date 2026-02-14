"""Async httpx client voor OpenAI-compatible chat completions."""

from __future__ import annotations

import json
from typing import Any

import httpx
from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.types import LLMResponse, ToolCall


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._settings.openrouter_base_url,
                headers={
                    "Authorization": f"Bearer {self._settings.openrouter_api_key.get_secret_value()}",
                    "Content-Type": "application/json",
                },
                timeout=120.0,
            )
        return self._client

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        client = await self._get_client()

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        logger.debug("LLM request: model={}, messages={}", model, len(messages))

        response = await client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()

        return self._parse_response(data)

    def _parse_response(self, data: dict[str, Any]) -> LLMResponse:
        choice = data["choices"][0]
        message = choice["message"]

        tool_calls: list[ToolCall] = []
        if raw_calls := message.get("tool_calls"):
            for tc in raw_calls:
                func = tc["function"]
                try:
                    args = json.loads(func["arguments"]) if func["arguments"] else {}
                except json.JSONDecodeError:
                    args = {"raw": func["arguments"]}
                tool_calls.append(ToolCall(
                    name=func["name"],
                    arguments=args,
                    id=tc.get("id", ""),
                ))

        usage = data.get("usage", {})
        tokens = usage.get("total_tokens", 0)

        return LLMResponse(
            content=message.get("content") or "",
            tool_calls=tool_calls,
            model=data.get("model", ""),
            tokens_used=tokens,
            finish_reason=choice.get("finish_reason", ""),
        )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
