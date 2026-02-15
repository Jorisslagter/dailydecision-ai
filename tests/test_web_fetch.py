"""Tests voor WebFetch met SPA fallback."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from cortexbot.tools.web import WebFetch, _SPA_MIN_CONTENT_LENGTH


# Patch _validate_url voor tests met fictieve hostnames
_no_validate = patch("cortexbot.tools.web._validate_url", return_value=None)


# --- Helpers ---


def _make_registry(navigate_result: str = "ok", snapshot_result: str = "Rendered content") -> MagicMock:
    """Maak een mock ToolRegistry met Playwright tools."""
    navigate_tool = AsyncMock()
    navigate_tool.execute = AsyncMock(return_value=navigate_result)
    snapshot_tool = AsyncMock()
    snapshot_tool.execute = AsyncMock(return_value=snapshot_result)

    registry = MagicMock()
    def _get(name: str) -> Any:
        if name == "mcp_playwright_browser_navigate":
            return navigate_tool
        if name == "mcp_playwright_browser_snapshot":
            return snapshot_tool
        return None
    registry.get = _get
    return registry


def _make_registry_without_playwright() -> MagicMock:
    """Mock registry zonder Playwright tools."""
    registry = MagicMock()
    registry.get = MagicMock(return_value=None)
    return registry


# --- SPA detectie ---


def test_is_likely_spa_with_react_root():
    tool = WebFetch()
    html = '<html><body><div id="root"></div><script src="/static/js/main.js"></script></body></html>'
    assert tool._is_likely_spa(html, "") is True


def test_is_likely_spa_with_vue_app():
    tool = WebFetch()
    html = '<html><body><div id="app"></div><script type="module" src="/src/main.ts"></script></body></html>'
    assert tool._is_likely_spa(html, "") is True


def test_is_likely_spa_with_next():
    tool = WebFetch()
    html = '<html><body><div id="__next"></div><script src="/_next/static/chunks/main.js"></script></body></html>'
    assert tool._is_likely_spa(html, "") is True


def test_not_spa_when_enough_content():
    tool = WebFetch()
    html = '<html><body><div id="root"></div></body></html>'
    long_text = "x" * _SPA_MIN_CONTENT_LENGTH
    assert tool._is_likely_spa(html, long_text) is False


def test_not_spa_without_markers():
    """Korte pagina zonder SPA-markers is geen SPA (bijv. 404 pagina)."""
    tool = WebFetch()
    html = "<html><body><h1>Not Found</h1></body></html>"
    assert tool._is_likely_spa(html, "Not Found") is False


# --- Playwright fallback ---


async def test_fetch_via_playwright_success():
    registry = _make_registry(snapshot_result="Browser rendered content here")
    tool = WebFetch(tool_registry=registry)
    result = await tool._fetch_via_playwright("https://example.com")
    assert result == "Browser rendered content here"


async def test_fetch_via_playwright_no_registry():
    tool = WebFetch()
    result = await tool._fetch_via_playwright("https://example.com")
    assert result is None


async def test_fetch_via_playwright_no_tools():
    registry = _make_registry_without_playwright()
    tool = WebFetch(tool_registry=registry)
    result = await tool._fetch_via_playwright("https://example.com")
    assert result is None


async def test_fetch_via_playwright_error_returns_none():
    registry = _make_registry()
    # Laat navigate falen
    navigate = registry.get("mcp_playwright_browser_navigate")
    navigate.execute = AsyncMock(side_effect=RuntimeError("connection refused"))

    tool = WebFetch(tool_registry=registry)
    result = await tool._fetch_via_playwright("https://example.com")
    assert result is None


async def test_fetch_via_playwright_empty_snapshot_returns_none():
    registry = _make_registry(snapshot_result="   ")
    tool = WebFetch(tool_registry=registry)
    result = await tool._fetch_via_playwright("https://example.com")
    assert result is None


# --- Volledige execute flow ---


@_no_validate
async def test_execute_normal_html(_, httpx_mock):
    """Normale pagina met voldoende content: geen Playwright nodig."""
    httpx_mock.add_response(
        url="https://example.com",
        html="<html><body><p>" + "Inhoud " * 50 + "</p></body></html>",
    )
    tool = WebFetch()
    result = await tool.execute(url="https://example.com")
    assert "Inhoud" in result
    assert "JavaScript" not in result


@_no_validate
async def test_execute_spa_with_playwright(_, httpx_mock):
    """SPA pagina: httpx geeft lege body, Playwright geeft content."""
    httpx_mock.add_response(
        url="https://spa.example.com",
        html='<html><body><div id="root"></div><script src="/app.js"></script></body></html>',
    )
    registry = _make_registry(snapshot_result="Dynamisch gerenderde SPA inhoud")
    tool = WebFetch(tool_registry=registry)
    result = await tool.execute(url="https://spa.example.com")
    assert result == "Dynamisch gerenderde SPA inhoud"


@_no_validate
async def test_execute_spa_without_playwright(_, httpx_mock):
    """SPA pagina zonder Playwright: melding dat JavaScript nodig is."""
    httpx_mock.add_response(
        url="https://spa.example.com",
        html='<html><body><div id="root"></div><script src="/app.js"></script></body></html>',
    )
    tool = WebFetch()  # Geen registry
    result = await tool.execute(url="https://spa.example.com")
    assert "JavaScript" in result or "lege pagina" in result


@_no_validate
async def test_execute_spa_playwright_fails_graceful(_, httpx_mock):
    """SPA pagina waar Playwright faalt: originele tekst + hint."""
    spa_html = (
        '<html><body><div id="root"></div>'
        "<p>Loading...</p>"
        '<script src="/app.js"></script></body></html>'
    )
    httpx_mock.add_response(url="https://spa.example.com", html=spa_html)

    registry = _make_registry()
    navigate = registry.get("mcp_playwright_browser_navigate")
    navigate.execute = AsyncMock(side_effect=RuntimeError("fail"))

    tool = WebFetch(tool_registry=registry)
    result = await tool.execute(url="https://spa.example.com")
    assert "Loading" in result
    assert "JavaScript" in result


@_no_validate
async def test_execute_non_html_no_spa_check(_, httpx_mock):
    """Niet-HTML content: geen SPA check."""
    httpx_mock.add_response(
        url="https://api.example.com/data",
        text='{"key": "value"}',
        headers={"content-type": "application/json"},
    )
    tool = WebFetch()
    result = await tool.execute(url="https://api.example.com/data")
    assert '"key"' in result


async def test_execute_url_validation():
    """Ongeldige URL's worden geblokkeerd."""
    tool = WebFetch()
    result = await tool.execute(url="file:///etc/passwd")
    assert "Error" in result


async def test_execute_empty_url():
    tool = WebFetch()
    result = await tool.execute(url="")
    assert "Error" in result
