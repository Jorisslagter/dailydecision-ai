#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["fastmcp>=2.0", "httpx>=0.28"]
# ///
"""MCP server die CortexBot's dashboard API wrappt voor gebruik in Claude Code.

Start via: uv run .claude/cortexbot_mcp.py
Of via .mcp.json zodat Claude Code hem automatisch opstart.

Environment variables:
  CORTEXBOT_API_URL    - Basis URL (default: http://127.0.0.1:8420)
  CORTEXBOT_API_TOKEN  - API token (leeg als geen auth geconfigureerd)
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastmcp import FastMCP

_BASE_URL = os.environ.get("CORTEXBOT_API_URL", "http://127.0.0.1:8420").rstrip("/")
_TOKEN = os.environ.get("CORTEXBOT_API_TOKEN", "")

mcp = FastMCP("CortexBot Manager")


def _headers() -> dict[str, str]:
    h: dict[str, str] = {}
    if _TOKEN:
        h["Authorization"] = f"Bearer {_TOKEN}"
    return h


async def _get(path: str, params: dict | None = None) -> Any:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.get(f"{_BASE_URL}{path}", headers=_headers(), params=params or {})
        r.raise_for_status()
        return r.json()


async def _post(path: str, body: dict | None = None) -> Any:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(f"{_BASE_URL}{path}", headers=_headers(), json=body or {})
        r.raise_for_status()
        return r.json()


# --- Tools ---


@mcp.tool()
async def cortexbot_status() -> str:
    """Haal de huidige status van CortexBot op: hormonen, cycles, errors, geheugen."""
    data = await _get("/api/status")
    lines = []

    # Hormonal live
    h = data.get("hormonal_live") or {}
    if h:
        lines.append(f"Stemming: {h.get('mood', '?')} | "
                     f"Dopamine {h.get('dopamine', 0):.2f} | "
                     f"Serotonine {h.get('serotonine', 0):.2f} | "
                     f"Cortisol {h.get('cortisol', 0):.2f}")

    # Cycles
    c = data.get("cycles") or {}
    lines.append(f"Cycles vandaag: {c.get('today', 0)} | "
                 f"Geslaagd: {c.get('success_rate_today', 0):.0%} | "
                 f"Gemiddeld: {c.get('avg_duration_ms', 0):.0f}ms")

    # Errors
    e = data.get("errors") or {}
    lines.append(f"Errors (24u): {e.get('last_24h', 0)}")

    # Memories
    m = data.get("memories") or {}
    lines.append(f"Herinneringen: {m.get('total', 0)} totaal "
                 f"({m.get('short_term', 0)} kort, {m.get('long_term', 0)} lang)")

    return "\n".join(lines) if lines else str(data)


@mcp.tool()
async def cortexbot_purposes() -> str:
    """Lijst alle purposes (autonome doelen) met hun huidige status en uitvoeringsgeschiedenis."""
    data = await _get("/api/purposes")
    last_pulse = data.get("last_pulse_at", "nooit")
    pulse_count = data.get("pulse_count", 0)
    purposes = data.get("purposes", [])

    lines = [f"Laatste pulse: {last_pulse} (#{pulse_count})", ""]
    for p in purposes:
        status_icon = "V" if p.get("would_trigger") else "-"
        running = " [LOOPT]" if p.get("is_running") else ""
        block = f" ({p['block_reason']})" if p.get("block_reason") else ""
        lines.append(
            f"[{status_icon}] {p['id']} ({p['status']}) | "
            f"runs vandaag: {p['runs_today']}/{p['max_daily']} | "
            f"laatste: {p.get('last_run', '-')}{running}{block}"
        )
    return "\n".join(lines)


@mcp.tool()
async def cortexbot_reset_purpose(purpose_id: str) -> str:
    """Reset de dagelijkse runteller van een purpose naar 0 (geen LLM nodig).

    Gebruik dit om een purpose die zijn dagelijks limiet heeft bereikt opnieuw
    te laten triggeren. Veel efficienter dan via cortexbot_inject.

    Args:
        purpose_id: Het ID van de purpose (zie cortexbot_purposes voor de lijst).
    """
    result = await _post(f"/api/purposes/{purpose_id}/reset")
    return f"Purpose '{purpose_id}' gereset: {result.get('status', result)}"


@mcp.tool()
async def cortexbot_trigger_purpose(purpose_id: str) -> str:
    """Force-trigger een purpose direct, ongeacht conditions of cooldown.

    Args:
        purpose_id: Het ID van de purpose (zie cortexbot_purposes voor de lijst).
    """
    result = await _post(f"/api/purposes/{purpose_id}/trigger")
    return f"Purpose '{purpose_id}' getriggerd: {result.get('status', result)}"


@mcp.tool()
async def cortexbot_inject(message: str, source: str = "claude-code", tier: str = "") -> str:
    """Stuur een bericht direct naar CortexBot als OWNER.

    Args:
        message: Het bericht dat verwerkt moet worden.
        source:  Afzender label (default: claude-code).
        tier:    Optionele model tier hint: "light" | "medium" | "heavy".
                 Gebruik "light" voor eenvoudige admin-taken om tokens te besparen.
    """
    body: dict = {"content": message, "source": source}
    if tier in ("light", "medium", "heavy"):
        body["tier"] = tier
    result = await _post("/api/inject", body)
    return f"Injected | correlation_id: {result.get('correlation_id', '?')}"


@mcp.tool()
async def cortexbot_logs(lines: int = 50) -> str:
    """Haal de laatste regels uit het CortexBot logbestand op.

    Args:
        lines: Aantal regels (max 500, default 50).
    """
    data = await _get("/api/logs", {"lines": str(min(lines, 500))})
    log_lines = data.get("lines", [])
    if not log_lines:
        return "Geen logregels beschikbaar."
    return "\n".join(log_lines)


@mcp.tool()
async def cortexbot_errors(limit: int = 20) -> str:
    """Haal de meest recente errors op uit het foutlogboek.

    Args:
        limit: Aantal errors (max 100, default 20).
    """
    errors = await _get("/api/errors", {"limit": str(min(limit, 100))})
    if not errors:
        return "Geen errors gevonden."
    lines = []
    for e in errors:
        lines.append(f"[{e.get('timestamp', '?')}] {e.get('module', '?')}: {e.get('message', e)}")
    return "\n".join(lines)


@mcp.tool()
async def cortexbot_sessions(limit: int = 10) -> str:
    """Lijst recente CortexBot sessies met hun laatste activiteit.

    Args:
        limit: Aantal sessies (max 50, default 10).
    """
    sessions = await _get("/api/sessions", {"limit": str(min(limit, 50))})
    if not sessions:
        return "Geen sessies gevonden."
    lines = []
    for s in sessions:
        lines.append(
            f"{s.get('id', '?')[:12]}... | "
            f"source: {s.get('source', '?')} | "
            f"agent: {s.get('agent_name', '?')} | "
            f"actief: {s.get('last_active', '?')}"
        )
    return "\n".join(lines)


@mcp.tool()
async def cortexbot_restart() -> str:
    """Herstart de CortexBot server (behoudt state)."""
    result = await _post("/api/restart")
    return f"Herstart signaal verzonden: {result.get('status', result)}"


if __name__ == "__main__":
    mcp.run()
