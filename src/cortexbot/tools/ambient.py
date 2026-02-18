"""Ambient context tool: leest omgevingsdata van CortexAmbient daemon."""

from __future__ import annotations

from typing import Any

import httpx
from loguru import logger

from cortexbot.config import settings
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool


class FetchAmbientContext(Tool):
    name = "fetch_ambient_context"
    description = (
        "Haal de huidige ambient context op: actieve app, CPU/geheugen, "
        "draaiende apps en muziek. Nuttig om te weten wat de gebruiker nu doet."
    )
    required_permission = PermissionLevel.READ

    async def execute(self, **kwargs: Any) -> str:
        url = f"{settings.ambient_url.rstrip('/')}/activity"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url)
                resp.raise_for_status()
        except httpx.ConnectError:
            logger.debug("CortexAmbient niet bereikbaar op {}", url)
            return "Ambient service offline — CortexAmbient daemon draait niet."
        except httpx.TimeoutException:
            logger.debug("CortexAmbient timeout op {}", url)
            return "Ambient service timeout — geen response binnen 5 seconden."
        except httpx.HTTPStatusError as e:
            return f"Ambient service error: HTTP {e.response.status_code}"
        except httpx.HTTPError as e:
            return f"Ambient service error: {e}"

        try:
            data = resp.json()
        except (ValueError, TypeError):
            return "Ambient service gaf ongeldige JSON terug."

        if not isinstance(data, dict):
            return "Ambient service gaf onverwacht dataformaat terug."

        return _format_context(data)

    def parameters_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}


def _format_context(data: dict[str, Any]) -> str:
    """Formatteer ambient JSON naar leesbare context voor de LLM."""
    lines: list[str] = []

    if app := data.get("activeApp"):
        if isinstance(app, dict):
            name = app.get("name", "onbekend")
            title = app.get("title", "")
            line = f"Actieve app: {name}"
            if title:
                line += f" — {title}"
        else:
            line = f"Actieve app: {app}"
        lines.append(line)

    # Ondersteun zowel "music" (object) als "playingMusic" (string)
    if music := data.get("music"):
        if isinstance(music, dict) and music.get("playing"):
            artist = music.get("artist", "onbekend")
            track = music.get("title", "onbekend")
            lines.append(f"Muziek: {artist} — {track}")
    elif playing := data.get("playingMusic"):
        lines.append(f"Muziek: {playing}")

    if (cpu := data.get("cpuUsage") or data.get("cpu")) is not None:
        lines.append(f"CPU: {cpu:.0f}%" if isinstance(cpu, float) else f"CPU: {cpu}%")
    if (memory := data.get("memoryUsage") or data.get("memory")) is not None:
        if isinstance(memory, int) and memory > 1_000_000:
            lines.append(f"Geheugen: {memory / 1_048_576:.0f} MB")
        else:
            lines.append(f"Geheugen: {memory}%")

    if apps := data.get("runningApps"):
        if isinstance(apps, list) and apps:
            lines.append(f"Draaiende apps: {', '.join(str(a) for a in apps[:15])}")

    return "\n".join(lines) if lines else "Geen ambient data beschikbaar."
