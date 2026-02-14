"""Tests voor brain/llm.py met pytest-httpx mock."""

import json

from cortexbot.brain.llm import LLMClient
from cortexbot.config import Settings


async def test_chat_simple_response(httpx_mock, settings: Settings):
    httpx_mock.add_response(json={
        "choices": [{
            "message": {"content": "Hallo!", "role": "assistant"},
            "finish_reason": "stop",
        }],
        "usage": {"total_tokens": 25},
        "model": "test-model",
    })

    client = LLMClient(settings)
    response = await client.chat(
        messages=[{"role": "user", "content": "Hi"}],
        model="test-model",
    )

    assert response.content == "Hallo!"
    assert response.tokens_used == 25
    assert response.tool_calls == []
    await client.close()


async def test_chat_with_tool_calls(httpx_mock, settings: Settings):
    httpx_mock.add_response(json={
        "choices": [{
            "message": {
                "content": "",
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "test.txt"}),
                    },
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"total_tokens": 50},
        "model": "test-model",
    })

    client = LLMClient(settings)
    response = await client.chat(
        messages=[{"role": "user", "content": "Lees test.txt"}],
        model="test-model",
        tools=[{"type": "function", "function": {"name": "read_file"}}],
    )

    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "read_file"
    assert response.tool_calls[0].arguments == {"path": "test.txt"}
    await client.close()
