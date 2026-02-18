"""Tests voor Claude Agent SDK integratie."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cortexbot.brain.claude_code import ClaudeCodeClient, _estimate_tokens


# --- _estimate_tokens ---


def test_estimate_tokens_short():
    assert _estimate_tokens("hello") >= 1


def test_estimate_tokens_proportional():
    short = _estimate_tokens("hi")
    long = _estimate_tokens("a" * 1000)
    assert long > short


# --- _messages_to_prompt ---


def test_messages_to_prompt_basic():
    client = ClaudeCodeClient()
    messages = [
        {"role": "system", "content": "Je bent een helper."},
        {"role": "user", "content": "Hallo"},
    ]
    system, prompt = client._messages_to_prompt(messages)
    assert system == "Je bent een helper."
    assert "User: Hallo" in prompt


def test_messages_to_prompt_multi_turn():
    client = ClaudeCodeClient()
    messages = [
        {"role": "user", "content": "Vraag 1"},
        {"role": "assistant", "content": "Antwoord 1"},
        {"role": "user", "content": "Vraag 2"},
    ]
    system, prompt = client._messages_to_prompt(messages)
    assert system is None
    assert "User: Vraag 1" in prompt
    assert "Assistant: Antwoord 1" in prompt
    assert "User: Vraag 2" in prompt


def test_messages_to_prompt_list_content():
    """Content kan een lijst met blocks zijn (vision messages)."""
    client = ClaudeCodeClient()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Beschrijf dit"},
                {"type": "image_url", "image_url": {"url": "data:..."}},
            ],
        },
    ]
    system, prompt = client._messages_to_prompt(messages)
    assert "User: Beschrijf dit" in prompt


def test_messages_to_prompt_empty_content_skipped():
    client = ClaudeCodeClient()
    messages = [
        {"role": "user", "content": ""},
        {"role": "user", "content": "Echte vraag"},
    ]
    _, prompt = client._messages_to_prompt(messages)
    assert "Echte vraag" in prompt


def test_messages_to_prompt_multiple_system():
    client = ClaudeCodeClient()
    messages = [
        {"role": "system", "content": "Regel 1"},
        {"role": "system", "content": "Regel 2"},
        {"role": "user", "content": "Hoi"},
    ]
    system, _ = client._messages_to_prompt(messages)
    assert "Regel 1" in system
    assert "Regel 2" in system


# --- _model_id ---


def test_model_id_strips_provider():
    assert ClaudeCodeClient._model_id("anthropic/claude-opus-4-6") == "claude-opus-4-6"


def test_model_id_passthrough():
    assert ClaudeCodeClient._model_id("claude-sonnet-4-5") == "claude-sonnet-4-5"


# --- can_handle ---


def test_can_handle_allowed_model():
    client = ClaudeCodeClient(allowed_models=["anthropic/claude-opus-4-6"])
    with patch.object(client, "_check_available", return_value=True):
        assert client.can_handle("anthropic/claude-opus-4-6") is True


def test_can_handle_disallowed_model():
    client = ClaudeCodeClient(allowed_models=["anthropic/claude-opus-4-6"])
    with patch.object(client, "_check_available", return_value=True):
        assert client.can_handle("google/gemini-2.5-flash") is False


def test_can_handle_sdk_not_installed():
    client = ClaudeCodeClient(allowed_models=["anthropic/claude-opus-4-6"])
    with patch.object(client, "_check_available", return_value=False):
        assert client.can_handle("anthropic/claude-opus-4-6") is False


# --- chat ---


class _FakeTextBlock:
    def __init__(self, text: str):
        self.text = text


class _FakeAssistantMessage:
    def __init__(self, content: list):
        self.content = content


class _FakeResultMessage:
    def __init__(self, total_cost_usd: float, usage: dict):
        self.total_cost_usd = total_cost_usd
        self.usage = usage


class _FakeClaudeAgentOptions:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def _create_mock_sdk(assistant_msg, result_msg):
    """Maak een mock claude_agent_sdk module die we in sys.modules injecteren."""
    mock_module = MagicMock()
    mock_module.TextBlock = _FakeTextBlock
    mock_module.AssistantMessage = _FakeAssistantMessage
    mock_module.ResultMessage = _FakeResultMessage
    mock_module.ClaudeAgentOptions = _FakeClaudeAgentOptions

    async def mock_query(prompt, options=None):
        yield assistant_msg
        yield result_msg

    mock_module.query = mock_query
    return mock_module


@pytest.mark.asyncio
async def test_chat_extracts_text():
    """Test dat chat() TextBlock content correct extraheert."""
    import sys

    client = ClaudeCodeClient(allowed_models=["anthropic/claude-opus-4-6"])

    assistant = _FakeAssistantMessage([_FakeTextBlock("Dit is het antwoord.")])
    result = _FakeResultMessage(0.0, {"total_tokens": 150})
    mock_sdk = _create_mock_sdk(assistant, result)

    with patch.dict(sys.modules, {"claude_agent_sdk": mock_sdk}):
        response = await client.chat(
            messages=[{"role": "user", "content": "Test"}],
            model="anthropic/claude-opus-4-6",
        )

    assert response.content == "Dit is het antwoord."
    assert response.tokens_used == 150
    assert response.finish_reason == "stop"
    assert response.tool_calls == []


@pytest.mark.asyncio
async def test_chat_estimates_tokens_when_sdk_returns_zero():
    """Als SDK geen token count geeft, schatten we zelf."""
    import sys

    client = ClaudeCodeClient(allowed_models=["anthropic/claude-opus-4-6"])

    assistant = _FakeAssistantMessage([_FakeTextBlock("Kort antwoord")])
    result = _FakeResultMessage(0.0, {})  # Geen total_tokens
    mock_sdk = _create_mock_sdk(assistant, result)

    with patch.dict(sys.modules, {"claude_agent_sdk": mock_sdk}):
        response = await client.chat(
            messages=[{"role": "user", "content": "Test vraag"}],
            model="anthropic/claude-opus-4-6",
        )

    assert response.tokens_used > 0


@pytest.mark.asyncio
async def test_chat_raises_on_empty_prompt():
    """Chat met lege messages moet een ValueError geven."""
    client = ClaudeCodeClient(allowed_models=["anthropic/claude-opus-4-6"])

    with pytest.raises(ValueError, match="Geen user content"):
        await client.chat(
            messages=[{"role": "system", "content": "Alleen system"}],
            model="anthropic/claude-opus-4-6",
        )


# --- LLMClient facade routing ---


@pytest.mark.asyncio
async def test_llm_client_routes_to_sdk(monkeypatch):
    """LLMClient stuurt pure reasoning calls naar SDK als enabled."""
    from cortexbot.brain.llm import LLMClient
    from cortexbot.config import Settings

    settings = Settings(
        claude_code_enabled=True,
        claude_code_models=["anthropic/claude-opus-4-6"],
    )

    # Mock de ClaudeCodeClient
    mock_sdk_response = MagicMock()
    mock_sdk_response.content = "SDK antwoord"
    mock_sdk_response.tool_calls = []
    mock_sdk_response.model = "claude-opus-4-6"
    mock_sdk_response.tokens_used = 100
    mock_sdk_response.cost_usd = 0.0
    mock_sdk_response.finish_reason = "stop"

    llm = LLMClient(settings)
    llm._claude_code = MagicMock()
    llm._claude_code.can_handle.return_value = True
    llm._claude_code.chat = AsyncMock(return_value=mock_sdk_response)

    result = await llm.chat(
        messages=[{"role": "user", "content": "Test"}],
        model="anthropic/claude-opus-4-6",
        tools=None,
        on_token=None,
        caller="planner",
    )

    assert result == mock_sdk_response
    llm._claude_code.chat.assert_called_once()


@pytest.mark.asyncio
async def test_llm_client_skips_sdk_without_caller():
    """Zonder caller parameter moet de SDK NIET gebruikt worden."""
    from cortexbot.brain.llm import LLMClient
    from cortexbot.config import Settings

    settings = Settings(
        claude_code_enabled=True,
        claude_code_models=["anthropic/claude-opus-4-6"],
    )

    llm = LLMClient(settings)
    llm._claude_code = MagicMock()
    llm._claude_code.can_handle.return_value = True

    mock_response = MagicMock()
    with patch.object(llm, "_batch_chat", new_callable=AsyncMock, return_value=mock_response):
        result = await llm.chat(
            messages=[{"role": "user", "content": "Test"}],
            model="anthropic/claude-opus-4-6",
        )

    assert result == mock_response
    llm._claude_code.chat.assert_not_called()


@pytest.mark.asyncio
async def test_llm_client_skips_sdk_for_unknown_caller():
    """Een caller die niet in de allowlist staat wordt niet via SDK geroutet."""
    from cortexbot.brain.llm import LLMClient
    from cortexbot.config import Settings

    settings = Settings(
        claude_code_enabled=True,
        claude_code_models=["anthropic/claude-opus-4-6"],
        claude_code_callers=["planner"],  # Alleen planner
    )

    llm = LLMClient(settings)
    llm._claude_code = MagicMock()
    llm._claude_code.can_handle.return_value = True

    mock_response = MagicMock()
    with patch.object(llm, "_batch_chat", new_callable=AsyncMock, return_value=mock_response):
        result = await llm.chat(
            messages=[{"role": "user", "content": "Test"}],
            model="anthropic/claude-opus-4-6",
            caller="cortex",  # Niet in allowlist
        )

    assert result == mock_response
    llm._claude_code.chat.assert_not_called()


@pytest.mark.asyncio
async def test_llm_client_skips_sdk_for_tool_calls():
    """LLMClient moet NIET naar SDK routeren als er tools zijn."""
    from cortexbot.brain.llm import LLMClient
    from cortexbot.config import Settings

    settings = Settings(
        claude_code_enabled=True,
        claude_code_models=["anthropic/claude-opus-4-6"],
    )

    llm = LLMClient(settings)
    llm._claude_code = MagicMock()
    llm._claude_code.can_handle.return_value = True

    # Mock de OpenRouter path
    mock_response = MagicMock()
    mock_response.content = "OpenRouter antwoord"

    with patch.object(llm, "_batch_chat", new_callable=AsyncMock, return_value=mock_response):
        result = await llm.chat(
            messages=[{"role": "user", "content": "Test"}],
            model="anthropic/claude-opus-4-6",
            tools=[{"type": "function", "function": {"name": "test"}}],
        )

    assert result == mock_response
    llm._claude_code.chat.assert_not_called()


@pytest.mark.asyncio
async def test_llm_client_skips_sdk_for_streaming():
    """LLMClient moet NIET naar SDK routeren bij streaming (on_token)."""
    from cortexbot.brain.llm import LLMClient
    from cortexbot.config import Settings

    settings = Settings(
        claude_code_enabled=True,
        claude_code_models=["anthropic/claude-opus-4-6"],
    )

    llm = LLMClient(settings)
    llm._claude_code = MagicMock()
    llm._claude_code.can_handle.return_value = True

    mock_response = MagicMock()

    with patch.object(llm, "_stream_chat", new_callable=AsyncMock, return_value=mock_response):
        result = await llm.chat(
            messages=[{"role": "user", "content": "Test"}],
            model="anthropic/claude-opus-4-6",
            on_token=lambda t: None,
        )

    assert result == mock_response
    llm._claude_code.chat.assert_not_called()


@pytest.mark.asyncio
async def test_llm_client_fallback_on_sdk_error():
    """Bij SDK fout moet LLMClient terugvallen op OpenRouter."""
    from cortexbot.brain.llm import LLMClient
    from cortexbot.config import Settings

    settings = Settings(
        claude_code_enabled=True,
        claude_code_models=["anthropic/claude-opus-4-6"],
    )

    llm = LLMClient(settings)
    llm._claude_code = MagicMock()
    llm._claude_code.can_handle.return_value = True
    llm._claude_code.chat = AsyncMock(side_effect=RuntimeError("SDK crash"))

    mock_response = MagicMock()
    mock_response.content = "OpenRouter fallback"

    with patch.object(llm, "_batch_chat", new_callable=AsyncMock, return_value=mock_response):
        result = await llm.chat(
            messages=[{"role": "user", "content": "Test"}],
            model="anthropic/claude-opus-4-6",
            caller="planner",
        )

    assert result == mock_response
