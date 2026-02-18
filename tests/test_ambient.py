"""Tests voor fetch_ambient_context tool."""

import httpx
import pytest
from pytest_httpx import HTTPXMock

from cortexbot.tools.ambient import FetchAmbientContext, _format_context


@pytest.fixture
def tool():
    return FetchAmbientContext()


# Werkelijk formaat van CortexAmbient daemon
SAMPLE_ACTIVITY = {
    "activeApp": "VS Code",
    "cpuUsage": 12.5,
    "memoryUsage": 16023552,
    "runningApps": ["VS Code", "Firefox", "Slack", "Terminal"],
    "playingMusic": "Bonobo - Kerala",
    "timestamp": "2026-02-17T07:30:00Z",
}


async def test_happy_path(tool: FetchAmbientContext, httpx_mock: HTTPXMock):
    httpx_mock.add_response(json=SAMPLE_ACTIVITY)
    result = await tool.execute()
    assert "VS Code" in result
    assert "Bonobo" in result
    assert "CPU: 12%" in result
    assert "MB" in result


async def test_daemon_offline(tool: FetchAmbientContext, httpx_mock: HTTPXMock):
    httpx_mock.add_exception(httpx.ConnectError("Connection refused"))
    result = await tool.execute()
    assert "offline" in result.lower()


async def test_timeout(tool: FetchAmbientContext, httpx_mock: HTTPXMock):
    httpx_mock.add_exception(httpx.ReadTimeout("timeout"))
    result = await tool.execute()
    assert "timeout" in result.lower()


async def test_http_error(tool: FetchAmbientContext, httpx_mock: HTTPXMock):
    httpx_mock.add_response(status_code=500)
    result = await tool.execute()
    assert "500" in result


async def test_invalid_json(tool: FetchAmbientContext, httpx_mock: HTTPXMock):
    httpx_mock.add_response(text="not json", headers={"content-type": "text/plain"})
    result = await tool.execute()
    assert "ongeldige json" in result.lower() or "onverwacht" in result.lower()


async def test_empty_data(tool: FetchAmbientContext, httpx_mock: HTTPXMock):
    httpx_mock.add_response(json={})
    result = await tool.execute()
    assert "Geen ambient data" in result


def test_format_activeapp_string():
    data = {"activeApp": "Safari"}
    result = _format_context(data)
    assert result == "Actieve app: Safari"


def test_format_activeapp_dict():
    data = {"activeApp": {"name": "Safari", "title": "Google"}}
    result = _format_context(data)
    assert "Safari" in result
    assert "Google" in result


def test_format_playing_music_string():
    data = {"playingMusic": "Bonobo - Kerala"}
    result = _format_context(data)
    assert "Bonobo - Kerala" in result


def test_format_music_not_playing():
    data = {"activeApp": "Finder", "music": {"playing": False}}
    result = _format_context(data)
    assert "Muziek" not in result


def test_format_memory_bytes():
    data = {"memoryUsage": 16_777_216}
    result = _format_context(data)
    assert "16 MB" in result


def test_schema(tool: FetchAmbientContext):
    schema = tool.to_schema()
    assert schema["function"]["name"] == "fetch_ambient_context"
    assert schema["function"]["parameters"]["properties"] == {}
