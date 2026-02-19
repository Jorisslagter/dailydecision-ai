"""Async httpx client voor OpenAI-compatible chat completions met streaming."""

from __future__ import annotations

import asyncio
import json
import random
from typing import Any, Callable

import httpx
from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.types import LLMResponse, ToolCall

# Retry configuratie
_MAX_RETRIES = 3
_BASE_DELAY = 2.0  # seconden
_MAX_DELAY = 60.0
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Streaming read timeout (per chunk)
_STREAM_READ_TIMEOUT = 60.0  # seconden zonder data = stalled

# Regex voor JSON prefix van respond_to_user message argument
import re
_RESPOND_PREFIX_RE = re.compile(r'"message"\s*:\s*"')


def _stream_respond_arg(
    full_args: str,
    state: dict[str, Any],
    on_token: Callable[[str], None],
) -> None:
    """Stream het message-argument van respond_to_user tool live naar on_token.

    Parst de JSON-prefix weg en streamt alleen de tekstinhoud.
    Houdt de laatste 2 chars achter om het JSON-afsluiting "}  niet mee te streamen.
    State dict houdt bij waar we zijn: phase='prefix' of 'streaming', streamed=int.
    """
    if state["phase"] == "prefix":
        match = _RESPOND_PREFIX_RE.search(full_args)
        if not match:
            return
        state["phase"] = "streaming"
        state["streamed"] = 0

    # Alles na de JSON prefix is de message waarde (+ trailing "} aan het eind)
    match = _RESPOND_PREFIX_RE.search(full_args)
    if not match:
        return
    raw_value = full_args[match.end():]

    # Houd laatste 2 chars achter (potentieel JSON "} afsluiting)
    safe_end = max(0, len(raw_value) - 2)
    new_chars = raw_value[state["streamed"]:safe_end]
    if new_chars:
        on_token(new_chars)
        state["streamed"] = safe_end


def _extract_api_error(status_code: int, body: str | bytes) -> str:
    """Extraheer leesbare foutmelding uit API response body.

    Verbergt interne URLs en parsefragmenten, geeft een compacte samenvatting.
    """
    try:
        if isinstance(body, bytes):
            body = body.decode("utf-8", errors="replace")
        data = json.loads(body)
        msg = data.get("error", {}).get("message", "")
        if msg:
            # Bewaar interne statuscode voor context (bijv. 400 van KubeAI achter Vultr proxy)
            inner = re.search(r'HTTP/[\d.]+ (\d{3}[^"]*?) returned for', msg)
            inner_status = inner.group(1).strip() if inner else None
            # Strip proxy-details inclusief interne URL
            msg = re.sub(r'HTTP/[\d.]+ \d+[^"]*returned for "[^"]*"\.?\s*', "", msg).strip()
            msg = msg.rstrip(":").strip()
            if inner_status:
                msg = f"{msg} (backend: {inner_status})"
            return f"HTTP {status_code}: {msg[:180]}"
    except Exception:
        pass
    return f"HTTP {status_code}"


_VULTR_PREFIX = "vultr/"

# Vultr-modellen met tool calling support (de rest ondersteunt alleen TextGeneration)
_VULTR_TOOL_CAPABLE = {"kimi-k2-instruct", "gpt-oss-120b"}


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: httpx.AsyncClient | None = None
        self._vultr_client: httpx.AsyncClient | None = None
        self._claude_code: "ClaudeCodeClient | None" = None

        # Initialiseer Claude Agent SDK client als enabled
        if settings.claude_code_enabled:
            from cortexbot.brain.claude_code import ClaudeCodeClient

            self._claude_code = ClaudeCodeClient(
                allowed_models=settings.claude_code_models,
            )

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

    async def _get_vultr_client(self) -> httpx.AsyncClient:
        if self._vultr_client is None:
            self._vultr_client = httpx.AsyncClient(
                base_url=self._settings.vultr_inference_base_url,
                headers={
                    "Authorization": f"Bearer {self._settings.vultr_inference_api_key.get_secret_value()}",
                    "Content-Type": "application/json",
                },
                timeout=120.0,
            )
        return self._vultr_client

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        on_token: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        caller: str | None = None,
    ) -> LLMResponse:
        """Chat completion met optionele streaming.

        Als on_token is meegegeven, wordt streaming gebruikt en wordt on_token
        aangeroepen voor elke tekst-chunk. Tool calls worden gebufferd en pas
        na afloop als geheel geretourneerd.

        cancel_check: optionele callback die True retourneert als de stream
        gestopt moet worden. Partial response wordt dan geretourneerd.
        """
        # Claude Agent SDK facade: pure reasoning calls naar Anthropic modellen
        if (
            self._claude_code
            and not tools
            and on_token is None
            and caller
            and caller in self._settings.claude_code_callers
            and self._claude_code.can_handle(model)
        ):
            try:
                return await self._claude_code.chat(
                    messages, model, temperature, max_tokens
                )
            except Exception as e:
                logger.warning("Claude SDK fallback naar OpenRouter: {}", e)
                # Fall through naar OpenRouter

        # Vultr Inference: modellen met prefix "vultr/"
        is_vultr = model.startswith(_VULTR_PREFIX)
        if is_vultr:
            model = model[len(_VULTR_PREFIX):]  # Strip prefix voor API call
            client = await self._get_vultr_client()
            # Strip tools voor Vultr-modellen zonder tool calling support
            if tools and model not in _VULTR_TOOL_CAPABLE:
                logger.debug("Vultr model {} ondersteunt geen tools, tools gestript", model)
                tools = None
        else:
            client = await self._get_client()

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": on_token is not None,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        logger.debug("LLM request: model={}, messages={}, stream={}", model, len(messages), payload["stream"])

        if on_token is not None:
            return await self._stream_chat(client, payload, on_token, cancel_check=cancel_check)
        else:
            return await self._batch_chat(client, payload)

    async def _batch_chat(
        self, client: httpx.AsyncClient, payload: dict[str, Any]
    ) -> LLMResponse:
        """Niet-streaming chat completion met retry bij transient errors."""
        last_error: Exception | None = None

        for attempt in range(_MAX_RETRIES + 1):
            try:
                response = await client.post("/chat/completions", json=payload)

                if response.status_code in _RETRYABLE_STATUS_CODES and attempt < _MAX_RETRIES:
                    delay = self._retry_delay(attempt, response)
                    logger.warning(
                        "LLM API {} (poging {}/{}), retry in {:.1f}s",
                        response.status_code, attempt + 1, _MAX_RETRIES + 1, delay,
                    )
                    await asyncio.sleep(delay)
                    continue

                if response.status_code >= 400:
                    logger.error("LLM API fout: {}", _extract_api_error(response.status_code, response.text))
                response.raise_for_status()

                data = response.json()
                if "choices" not in data:
                    logger.error("LLM response bevat geen 'choices': {}", json.dumps(data)[:1000])
                    raise ValueError(f"Onverwacht response-formaat van {payload.get('model')}: keys={list(data.keys())}")
                return self._parse_response(data)

            except httpx.HTTPStatusError:
                raise  # Niet-retryable status codes zijn al afgehandeld
            except httpx.TransportError as e:
                last_error = e
                if attempt < _MAX_RETRIES:
                    delay = self._retry_delay(attempt)
                    logger.warning(
                        "LLM transport error (poging {}/{}): {}, retry in {:.1f}s",
                        attempt + 1, _MAX_RETRIES + 1, str(e) or type(e).__name__, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

        raise last_error or RuntimeError("LLM request mislukt na retries")

    async def _stream_chat(
        self,
        client: httpx.AsyncClient,
        payload: dict[str, Any],
        on_token: Callable[[str], None],
        cancel_check: Callable[[], bool] | None = None,
    ) -> LLMResponse:
        """Streaming chat completion met read timeout en retry bij transient errors."""
        last_error: Exception | None = None

        for attempt in range(_MAX_RETRIES + 1):
            try:
                return await self._do_stream_chat(client, payload, on_token, cancel_check=cancel_check)
            except (httpx.TransportError, asyncio.TimeoutError) as e:
                last_error = e
                if attempt < _MAX_RETRIES:
                    delay = self._retry_delay(attempt)
                    logger.warning(
                        "LLM stream error (poging {}/{}): {}, retry in {:.1f}s",
                        attempt + 1, _MAX_RETRIES + 1, e, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

        raise last_error or RuntimeError("LLM stream mislukt na retries")

    async def _do_stream_chat(
        self,
        client: httpx.AsyncClient,
        payload: dict[str, Any],
        on_token: Callable[[str], None],
        cancel_check: Callable[[], bool] | None = None,
    ) -> LLMResponse:
        """Interne streaming implementatie met read timeout per chunk."""
        content_parts: list[str] = []
        tool_call_buffers: dict[int, dict[str, str]] = {}  # index -> {id, name, arguments}
        finish_reason = ""
        model = ""
        tokens_used = 0
        cost_usd = 0.0
        _respond_state: dict[str, Any] = {"phase": "prefix", "streamed": 0}  # voor respond_to_user streaming

        async with client.stream("POST", "/chat/completions", json=payload) as response:
            if response.status_code in _RETRYABLE_STATUS_CODES:
                body = await response.aread()
                logger.warning("LLM stream API {}: {}", response.status_code, body[:500])
                raise httpx.TransportError(f"Retryable status {response.status_code}")
            if response.status_code >= 400:
                body = await response.aread()
                logger.error("LLM API fout: {}", _extract_api_error(response.status_code, body))
                response.raise_for_status()

            async for line in self._aiter_lines_with_timeout(response):
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if not model:
                    model = chunk.get("model", "")

                # Usage komt soms in de laatste chunk
                if usage := chunk.get("usage"):
                    tokens_used = usage.get("total_tokens", 0)
                    cost_usd = usage.get("cost", 0.0) or 0.0

                choices = chunk.get("choices", [])
                if not choices:
                    continue

                delta = choices[0].get("delta", {})
                fr = choices[0].get("finish_reason")
                if fr:
                    finish_reason = fr

                # Tekst content streamen
                if text := delta.get("content"):
                    content_parts.append(text)
                    on_token(text)

                # Cancel check: stop stream, return partial response
                if cancel_check and cancel_check():
                    logger.debug("Stream cancelled via cancel_check")
                    break

                # Tool calls bufferen (komen als deltas)
                if tc_deltas := delta.get("tool_calls"):
                    for tc_delta in tc_deltas:
                        idx = tc_delta.get("index", 0)
                        if idx not in tool_call_buffers:
                            tool_call_buffers[idx] = {"id": "", "name": "", "arguments": ""}
                        buf = tool_call_buffers[idx]
                        if tc_id := tc_delta.get("id"):
                            buf["id"] = tc_id
                        if func := tc_delta.get("function"):
                            if name := func.get("name"):
                                buf["name"] = name
                            if args := func.get("arguments"):
                                buf["arguments"] += args

                                # Stream respond_to_user message live
                                if buf["name"] == "respond_to_user":
                                    _stream_respond_arg(buf["arguments"], _respond_state, on_token)

        # Parse gebufferde tool calls
        tool_calls: list[ToolCall] = []
        for idx in sorted(tool_call_buffers.keys()):
            buf = tool_call_buffers[idx]
            try:
                args = json.loads(buf["arguments"]) if buf["arguments"] else {}
            except json.JSONDecodeError:
                args = {"raw": buf["arguments"]}
            tool_calls.append(ToolCall(name=buf["name"], arguments=args, id=buf["id"]))

        return LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            model=model,
            tokens_used=tokens_used,
            cost_usd=cost_usd,
            finish_reason=finish_reason,
        )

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
        cost = usage.get("cost", 0.0) or 0.0

        return LLMResponse(
            content=message.get("content") or "",
            tool_calls=tool_calls,
            model=data.get("model", ""),
            tokens_used=tokens,
            cost_usd=cost,
            finish_reason=choice.get("finish_reason", ""),
        )

    @staticmethod
    async def _aiter_lines_with_timeout(response: httpx.Response):
        """Yield lines van streaming response met timeout per chunk."""
        line_iter = response.aiter_lines().__aiter__()
        while True:
            try:
                line = await asyncio.wait_for(line_iter.__anext__(), timeout=_STREAM_READ_TIMEOUT)
                yield line
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                logger.warning("LLM stream read timeout ({}s zonder data)", _STREAM_READ_TIMEOUT)
                raise

    @staticmethod
    def _retry_delay(attempt: int, response: httpx.Response | None = None) -> float:
        """Bereken retry delay met exponential backoff + jitter.

        Respecteert Retry-After header als aanwezig.
        """
        if response is not None:
            retry_after = response.headers.get("retry-after")
            if retry_after:
                try:
                    return min(float(retry_after), _MAX_DELAY)
                except ValueError:
                    pass

        delay = min(_BASE_DELAY * (2 ** attempt), _MAX_DELAY)
        jitter = random.uniform(0, delay * 0.5)
        return delay + jitter

    async def embed(self, text: str, model: str | None = None) -> list[float] | None:
        """Genereer een embedding vector voor tekst via het /embeddings endpoint.

        Retourneert None bij fouten (timeout, API down) zodat de caller
        graceful kan degraden (insight opslaan zonder embedding).
        """
        # Beperk input tot ~8000 chars om kosten en errors te voorkomen
        text = text[:8000].strip()
        if not text:
            return None

        model = model or self._settings.model_embedding
        client = await self._get_client()

        try:
            response = await client.post(
                "/embeddings",
                json={"model": model, "input": text},
                timeout=15.0,
            )
            response.raise_for_status()
            data = response.json()
            return data["data"][0]["embedding"]
        except Exception as e:
            logger.warning("Embedding call mislukt: {}", e)
            return None

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
