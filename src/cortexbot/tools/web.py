"""Web tools: web_search, web_fetch -- internet toegang voor de LLM."""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlparse

import asyncio

import httpx
from ddgs import DDGS
from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

# Maximale response grootte (500KB default)
_DEFAULT_MAX_SIZE_KB = 500

# SPA-markers: als de body kort is EN deze patronen bevat, is het waarschijnlijk een SPA
_SPA_MARKERS_RE = re.compile(
    r'<div\s+id=["\'](?:root|app|__next|__nuxt)["\']'
    r"|<script\s+(?:src|type=[\"']module[\"'])"
    r"|<noscript>.*?enable\s+javascript"
    r"|<script>.*?(?:React|Vue|Angular|Svelte)",
    re.IGNORECASE | re.DOTALL,
)

# Playwright fallback timeout (seconden)
_PLAYWRIGHT_TIMEOUT = 30.0

# Minimale content lengte voordat SPA-detectie triggert
_SPA_MIN_CONTENT_LENGTH = 200

# Tags die volledig gestript worden (inclusief inhoud)
# \b voorkomt dat "head" ook "header" matcht
_STRIP_TAGS_RE = re.compile(
    r"<\s*(?:script|style|noscript|iframe|object|embed|svg|head)\b[^>]*>.*?</\s*(?:script|style|noscript|iframe|object|embed|svg|head)\s*>",
    re.DOTALL | re.IGNORECASE,
)

# HTML comments
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# Alle overige HTML tags
_TAG_RE = re.compile(r"<[^>]+>")

# Meerdere witregels naar max 2
_MULTILINE_RE = re.compile(r"\n{3,}")

# Blocked URL schemes
_BLOCKED_SCHEMES = {"file", "ftp", "data", "javascript", "vbscript"}


def _is_private_ip(hostname: str) -> bool:
    """Check of een hostname naar een privaat IP adres resolvet."""
    try:
        # Resolve hostname naar IP
        addr_info = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
        for family, _, _, _, sockaddr in addr_info:
            ip = ipaddress.ip_address(sockaddr[0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return True
        return False
    except (socket.gaierror, ValueError, OSError):
        return True  # Bij twijfel: blokkeren


def _validate_url(url: str) -> str | None:
    """Valideer een URL. Retourneert foutmelding of None als geldig."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return "Ongeldige URL"

    if not parsed.scheme:
        return "URL heeft geen scheme (gebruik https://)"
    if parsed.scheme.lower() in _BLOCKED_SCHEMES:
        return f"Geblokkeerd URL scheme: {parsed.scheme}"
    if parsed.scheme.lower() not in ("http", "https"):
        return f"Alleen http/https URLs zijn toegestaan, niet {parsed.scheme}"
    if not parsed.hostname:
        return "URL heeft geen hostname"

    # Blokkeer IP adressen direct in URL (behalve localhost voor dev)
    hostname = parsed.hostname
    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return f"Privaat/lokaal IP adres geblokkeerd: {hostname}"
    except ValueError:
        pass  # Geen IP, is een hostname -- ok

    # Check op private IP via DNS
    if _is_private_ip(hostname):
        return f"Hostname '{hostname}' resolvet naar een privaat IP adres"

    return None


def _html_to_text(html: str) -> str:
    """Converteer HTML naar leesbare tekst."""
    text = _STRIP_TAGS_RE.sub("", html)
    text = _COMMENT_RE.sub("", text)
    text = _TAG_RE.sub("", text)
    # HTML entities
    text = text.replace("&amp;", "&")
    text = text.replace("&lt;", "<")
    text = text.replace("&gt;", ">")
    text = text.replace("&quot;", '"')
    text = text.replace("&#39;", "'")
    text = text.replace("&nbsp;", " ")
    # Opruimen
    text = _MULTILINE_RE.sub("\n\n", text)
    return text.strip()


class WebSearch(Tool):
    name = "web_search"
    description = (
        "Zoek op het internet. Retourneert een lijst met titels, URLs en snippets. "
        "Gebruik dit om actuele informatie op te zoeken."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, api_url: str = "", api_key: str = "") -> None:
        self._api_url = api_url.rstrip("/") if api_url else ""
        self._api_key = api_key

    async def _search_duckduckgo(self, query: str, max_results: int) -> str:
        """Zoek via DuckDuckGo (geen API key nodig)."""
        try:
            results = await asyncio.to_thread(DDGS().text, query, max_results=max_results)
        except Exception as e:
            return f"Error bij DuckDuckGo zoeken: {e}"

        if not results:
            return f"Geen resultaten gevonden voor '{query}'"

        lines = []
        for i, r in enumerate(results[:max_results], 1):
            title = r.get("title", "Geen titel")
            url = r.get("href", "")
            snippet = r.get("body", "")[:200]
            lines.append(f"{i}. {title}\n   {url}\n   {snippet}")

        return "\n\n".join(lines)

    async def _search_searxng(self, query: str, max_results: int) -> str:
        """Zoek via SearXNG instance."""
        params: dict[str, Any] = {
            "q": query,
            "format": "json",
            "number_of_results": max_results,
        }
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(
                    f"{self._api_url}/search",
                    params=params,
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException:
            return "Error: search API timeout (15s)"
        except httpx.HTTPStatusError as e:
            return f"Error: search API gaf status {e.response.status_code}"
        except Exception as e:
            return f"Error bij zoeken: {e}"

        results = data.get("results", [])
        if not results:
            return f"Geen resultaten gevonden voor '{query}'"

        lines = []
        for i, r in enumerate(results[:max_results], 1):
            title = r.get("title", "Geen titel")
            url = r.get("url", "")
            snippet = r.get("content", "")[:200]
            lines.append(f"{i}. {title}\n   {url}\n   {snippet}")

        return "\n\n".join(lines)

    async def execute(
        self,
        query: str = "",
        max_results: int = 5,
        **kwargs: Any,
    ) -> str:
        if not query:
            return "Error: query is vereist"

        max_results = min(max_results, 20)

        # Gebruik SearXNG als geconfigureerd, anders DuckDuckGo
        if self._api_url:
            logger.debug("web_search via SearXNG: {}", query)
            return await self._search_searxng(query, max_results)

        logger.debug("web_search via DuckDuckGo: {}", query)
        return await self._search_duckduckgo(query, max_results)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "De zoekterm",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum aantal resultaten (default 5, max 20)",
                },
            },
            "required": ["query"],
        }


class WebFetch(Tool):
    name = "web_fetch"
    description = (
        "Haal de inhoud van een URL op als tekst. "
        "HTML wordt automatisch omgezet naar leesbare tekst. "
        "JavaScript-gerenderde pagina's (SPA's) worden automatisch "
        "via een browser opgehaald als Playwright beschikbaar is. "
        "Blokkeert private IPs en gevaarlijke URL schemes."
    )
    required_permission = PermissionLevel.READ

    def __init__(
        self,
        max_size_kb: int = _DEFAULT_MAX_SIZE_KB,
        tool_registry: Any = None,
    ) -> None:
        self._max_size = max_size_kb * 1024
        self._tool_registry = tool_registry

    def set_tool_registry(self, registry: Any) -> None:
        """Inject de ToolRegistry zodat Playwright MCP tools beschikbaar zijn."""
        self._tool_registry = registry

    def _is_likely_spa(self, raw_html: str, stripped_text: str) -> bool:
        """Detecteer of een pagina waarschijnlijk een SPA is.

        Combineert lengte-check met SPA-marker detectie om false positives
        te minimaliseren (bijv. kleine maar legitieme pagina's, API errors).
        """
        if len(stripped_text) >= _SPA_MIN_CONTENT_LENGTH:
            return False
        return bool(_SPA_MARKERS_RE.search(raw_html))

    async def _fetch_via_playwright(self, url: str) -> str | None:
        """Probeer de pagina via Playwright MCP te renderen.

        Retourneert de snapshot tekst, of None als Playwright niet beschikbaar is
        of de fetch faalt.
        """
        if not self._tool_registry:
            return None

        navigate = self._tool_registry.get("mcp_playwright_browser_navigate")
        snapshot = self._tool_registry.get("mcp_playwright_browser_snapshot")
        if not navigate or not snapshot:
            return None

        try:
            await asyncio.wait_for(
                navigate.execute(url=url),
                timeout=_PLAYWRIGHT_TIMEOUT,
            )
            result = await asyncio.wait_for(
                snapshot.execute(),
                timeout=_PLAYWRIGHT_TIMEOUT,
            )
            if result and isinstance(result, str) and len(result.strip()) > 0:
                return result
            return None
        except asyncio.TimeoutError:
            logger.warning("Playwright timeout bij ophalen {}", url)
            return None
        except Exception as e:
            logger.warning("Playwright fallback gefaald voor {}: {}", url, e)
            return None

    async def execute(
        self,
        url: str = "",
        **kwargs: Any,
    ) -> str:
        if not url:
            return "Error: url is vereist"

        # Valideer URL
        if error := _validate_url(url):
            return f"Error: {error}"

        try:
            async with httpx.AsyncClient(
                timeout=15.0,
                follow_redirects=True,
                max_redirects=5,
            ) as client:
                response = await client.get(
                    url,
                    headers={"User-Agent": "CortexBot/1.0 (compatible)"},
                )
                response.raise_for_status()
        except httpx.TimeoutException:
            return "Error: timeout bij ophalen URL (15s)"
        except httpx.TooManyRedirects:
            return "Error: te veel redirects"
        except httpx.HTTPStatusError as e:
            return f"Error: HTTP {e.response.status_code}"
        except Exception as e:
            return f"Error bij ophalen URL: {e}"

        # Check grootte
        content_bytes = response.content
        if len(content_bytes) > self._max_size:
            return f"Error: response te groot ({len(content_bytes) // 1024}KB, max {self._max_size // 1024}KB)"

        content_type = response.headers.get("content-type", "")
        try:
            raw_text = response.text
        except Exception:
            return "Error: kon response niet decoderen"

        # HTML naar tekst
        if "text/html" in content_type:
            text = _html_to_text(raw_text)

            # SPA-detectie: als de gestripte tekst kort is EN SPA-markers bevat
            if self._is_likely_spa(raw_text, text):
                logger.debug("SPA gedetecteerd voor {}, probeer Playwright fallback", url)
                playwright_result = await self._fetch_via_playwright(url)
                if playwright_result:
                    text = playwright_result
                elif not text.strip():
                    return "(lege pagina -- mogelijk JavaScript vereist, Playwright MCP niet beschikbaar)"
                else:
                    text += "\n\n(let op: pagina vereist mogelijk JavaScript voor volledige content)"
        else:
            text = raw_text

        # Begrens output
        if len(text) > 50_000:
            text = text[:50_000] + "\n... (afgekapt na 50K tekens)"

        if not text.strip():
            return "(lege pagina)"

        return text

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "De URL om op te halen (alleen http/https)",
                },
            },
            "required": ["url"],
        }
