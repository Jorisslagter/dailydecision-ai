"""OpenRouter tool: roep elk OpenRouter model aan voor tekst of image generation."""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import random
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

_MAX_RETRIES = 3
_BASE_DELAY = 2.0
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Ondersteunde afbeeldingsformaten
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg"}


def _file_to_data_url(path: Path) -> str | None:
    """Converteer een afbeeldingsbestand naar een data URL (base64)."""
    if not path.exists() or not path.is_file():
        return None
    ext = path.suffix.lower()
    if ext not in _IMAGE_EXTENSIONS:
        return None
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{data}"


class OpenRouterListModels(Tool):
    name = "openrouter_list_models"
    description = (
        "Lijst beschikbare modellen op OpenRouter. "
        "Filter op capability (chat, image, vision, code) of zoek op naam. "
        "Toont model ID, naam, prijs en capabilities."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.openrouter_base_url
        self._api_key = settings.openrouter_api_key.get_secret_value()
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=30.0,
            )
        return self._client

    async def execute(
        self,
        search: str = "",
        capability: str = "",
        max_results: int = 20,
        **kwargs: Any,
    ) -> str:
        client = await self._get_client()
        try:
            response = await client.get("/models")
            if response.status_code >= 400:
                return f"Error: OpenRouter API {response.status_code}: {response.text[:200]}"
            data = response.json()
        except httpx.TransportError as e:
            return f"Error: verbinding mislukt: {e}"

        models = data.get("data", [])
        if not models:
            return "Geen modellen gevonden"

        # Filter op capability
        if capability:
            cap_lower = capability.lower()
            filtered = []
            for m in models:
                arch = m.get("architecture", {})
                modality = arch.get("modality", "")
                desc = (m.get("description") or "").lower()
                name = (m.get("name") or "").lower()

                if cap_lower == "image" and "image" in modality.split("->")[-1]:
                    filtered.append(m)
                elif cap_lower == "vision" and "image" in modality.split("->")[0]:
                    filtered.append(m)
                elif cap_lower in desc or cap_lower in name:
                    filtered.append(m)
            models = filtered

        # Filter op zoekterm
        if search:
            search_lower = search.lower()
            models = [
                m for m in models
                if search_lower in (m.get("id") or "").lower()
                or search_lower in (m.get("name") or "").lower()
            ]

        if not models:
            return f"Geen modellen gevonden voor filter: search='{search}', capability='{capability}'"

        # Sorteer op populariteit (top_provider.is_moderated) en beperk resultaten
        max_results = min(max_results, 50)
        models = models[:max_results]

        lines = []
        for m in models:
            mid = m.get("id", "?")
            name = m.get("name", "?")
            arch = m.get("architecture", {})
            modality = arch.get("modality", "text->text")
            pricing = m.get("pricing", {})
            prompt_price = float(pricing.get("prompt", "0") or "0") * 1_000_000
            completion_price = float(pricing.get("completion", "0") or "0") * 1_000_000
            ctx = m.get("context_length", 0)

            price_str = f"${prompt_price:.2f}/${completion_price:.2f} per 1M tokens"
            ctx_str = f"{ctx // 1000}K" if ctx >= 1000 else str(ctx)

            lines.append(f"- {mid} | {name} | {modality} | {ctx_str} ctx | {price_str}")

        header = f"{len(models)} modellen gevonden"
        if search:
            header += f" (zoek: '{search}')"
        if capability:
            header += f" (capability: '{capability}')"

        return header + "\n" + "\n".join(lines)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "search": {
                    "type": "string",
                    "description": "Zoek op model ID of naam (bijv. 'gemini', 'claude', 'gpt')",
                },
                "capability": {
                    "type": "string",
                    "enum": ["image", "vision", "code", ""],
                    "description": (
                        "Filter op capability: 'image' (beeldgeneratie output), "
                        "'vision' (afbeeldingen als input), 'code' (code-modellen)"
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum aantal resultaten (default: 20, max: 50)",
                },
            },
        }


class OpenRouterCall(Tool):
    name = "openrouter_call"
    description = (
        "Roep een specifiek OpenRouter model aan. "
        "Ondersteunt chat (tekst + optioneel afbeeldingen) en image generation. "
        "Geef images mee als lijst van bestandspaden voor vision-modellen. "
        "Gebruik mode='image' voor beeldgeneratie-modellen."
    )
    required_permission = PermissionLevel.EXECUTE

    def __init__(self, settings: Settings, workspace: Path) -> None:
        self._base_url = settings.openrouter_base_url
        self._api_key = settings.openrouter_api_key.get_secret_value()
        self._workspace = workspace
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=120.0,
            )
        return self._client

    async def execute(
        self,
        model: str = "",
        prompt: str = "",
        mode: str = "chat",
        images: list[str] | str | None = None,
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> str:
        if not model:
            return "Error: model is vereist (bijv. 'google/gemini-2.0-flash-001', 'openai/gpt-4o')"
        if not prompt:
            return "Error: prompt is vereist"

        # Normaliseer images parameter
        image_paths: list[str] = []
        if isinstance(images, str):
            image_paths = [p.strip() for p in images.split(",") if p.strip()]
        elif isinstance(images, list):
            image_paths = [str(p).strip() for p in images if str(p).strip()]

        if mode == "image":
            return await self._generate_image(model, prompt, image_paths)
        return await self._chat(model, prompt, system_prompt, temperature, max_tokens, image_paths)

    def _build_user_content(self, prompt: str, image_paths: list[str]) -> str | list[dict[str, Any]]:
        """Bouw user content op: simpele string of multimodal content array."""
        if not image_paths:
            return prompt

        content: list[dict[str, Any]] = []

        # Voeg afbeeldingen toe
        loaded = 0
        for img_path in image_paths:
            path = Path(img_path)
            if not path.is_absolute():
                path = self._workspace / path
            data_url = _file_to_data_url(path)
            if data_url:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": data_url},
                })
                loaded += 1
            else:
                logger.warning("Afbeelding overgeslagen (niet gevonden of ongeldig): {}", img_path)

        if loaded == 0:
            logger.warning("Geen geldige afbeeldingen geladen, valt terug op tekst-only")
            return prompt

        # Tekst-prompt als laatste
        content.append({"type": "text", "text": prompt})
        return content

    async def _chat(
        self, model: str, prompt: str, system_prompt: str,
        temperature: float, max_tokens: int, image_paths: list[str],
    ) -> str:
        client = await self._get_client()
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_content = self._build_user_content(prompt, image_paths)
        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        for attempt in range(_MAX_RETRIES + 1):
            try:
                response = await client.post("/chat/completions", json=payload)
                if response.status_code in _RETRYABLE_STATUS_CODES and attempt < _MAX_RETRIES:
                    delay = _BASE_DELAY * (2 ** attempt) + random.uniform(0, 1)
                    logger.warning("OpenRouter {} (poging {}/{}), retry in {:.1f}s",
                                   response.status_code, attempt + 1, _MAX_RETRIES + 1, delay)
                    await asyncio.sleep(delay)
                    continue
                if response.status_code >= 400:
                    return f"Error: OpenRouter API {response.status_code}: {response.text[:300]}"
                data = response.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                usage = data.get("usage", {})
                tokens = usage.get("total_tokens", 0)
                cost = usage.get("cost", 0.0) or 0.0
                img_note = f", {len(image_paths)} afbeelding(en) meegegeven" if image_paths else ""
                meta = f"\n[model: {data.get('model', model)}, tokens: {tokens}, cost: ${cost:.4f}{img_note}]"
                return (content or "(geen output)") + meta
            except httpx.TransportError as e:
                if attempt < _MAX_RETRIES:
                    await asyncio.sleep(_BASE_DELAY * (2 ** attempt))
                    continue
                return f"Error: verbinding mislukt: {e}"

        return "Error: max retries bereikt"

    async def _generate_image(self, model: str, prompt: str, image_paths: list[str]) -> str:
        """Image generation via chat completions met modalities parameter."""
        client = await self._get_client()

        user_content = self._build_user_content(prompt, image_paths)
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": 4096,
            # Verplicht voor image generation op OpenRouter
            "modalities": ["image", "text"],
        }

        for attempt in range(_MAX_RETRIES + 1):
            try:
                response = await client.post("/chat/completions", json=payload)
                if response.status_code in _RETRYABLE_STATUS_CODES and attempt < _MAX_RETRIES:
                    delay = _BASE_DELAY * (2 ** attempt) + random.uniform(0, 1)
                    await asyncio.sleep(delay)
                    continue
                if response.status_code >= 400:
                    return f"Error: OpenRouter API {response.status_code}: {response.text[:300]}"

                data = response.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message", {})
                content = message.get("content", "")

                output_dir = self._workspace / "data" / "generated"
                saved: list[str] = []
                text_parts: list[str] = []

                # Afbeeldingen komen terug in message.images[] (OpenRouter formaat)
                images_data = message.get("images", [])
                for img in images_data:
                    url = ""
                    if isinstance(img, dict):
                        url = img.get("image_url", {}).get("url", "") or img.get("url", "")
                    if url and url.startswith("data:image"):
                        b64_data = url.split(",", 1)[1] if "," in url else ""
                        if b64_data:
                            output_dir.mkdir(parents=True, exist_ok=True)
                            img_bytes = base64.b64decode(b64_data)
                            filename = f"img_{asyncio.get_event_loop().time():.0f}_{len(saved)}.png"
                            path = output_dir / filename
                            path.write_bytes(img_bytes)
                            saved.append(str(path))
                            logger.info("Afbeelding opgeslagen: {} ({} bytes)", path, len(img_bytes))

                # Content kan ook een list zijn met mixed text/image blocks
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "image_url":
                            url = block.get("image_url", {}).get("url", "")
                            if url.startswith("data:image"):
                                b64_data = url.split(",", 1)[1] if "," in url else ""
                                if b64_data:
                                    output_dir.mkdir(parents=True, exist_ok=True)
                                    img_bytes = base64.b64decode(b64_data)
                                    filename = f"img_{asyncio.get_event_loop().time():.0f}_{len(saved)}.png"
                                    path = output_dir / filename
                                    path.write_bytes(img_bytes)
                                    saved.append(str(path))
                        elif isinstance(block, dict) and block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                elif isinstance(content, str) and content:
                    text_parts.append(content)

                usage = data.get("usage", {})
                tokens = usage.get("total_tokens", 0)
                cost = usage.get("cost", 0.0) or 0.0
                meta = f"[model: {data.get('model', model)}, tokens: {tokens}, cost: ${cost:.4f}]"

                if saved:
                    parts = ["Afbeelding gegenereerd:"] + saved
                    if text_parts:
                        parts.append("\n".join(text_parts))
                    parts.append(meta)
                    return "\n".join(parts)

                # Geen afbeelding in response -- geef tekst terug
                text = "\n".join(text_parts) if text_parts else "(geen output)"
                return f"{text}\n{meta}\n(Let op: geen afbeelding in response. Controleer of het model image generation ondersteunt.)"

            except httpx.TransportError as e:
                if attempt < _MAX_RETRIES:
                    await asyncio.sleep(_BASE_DELAY * (2 ** attempt))
                    continue
                return f"Error: verbinding mislukt: {e}"

        return "Error: max retries bereikt"

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": (
                        "OpenRouter model ID (bijv. 'google/gemini-2.0-flash-001', "
                        "'openai/dall-e-3', 'anthropic/claude-sonnet-4')"
                    ),
                },
                "prompt": {
                    "type": "string",
                    "description": "De prompt/opdracht voor het model",
                },
                "mode": {
                    "type": "string",
                    "enum": ["chat", "image"],
                    "description": "Modus: 'chat' voor tekst/vision (default), 'image' voor beeldgeneratie",
                },
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Lijst van bestandspaden naar afbeeldingen om mee te sturen "
                        "(voor vision-modellen). Relatief aan projectroot of absoluut."
                    ),
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optionele system prompt (alleen voor chat mode)",
                },
                "temperature": {
                    "type": "number",
                    "description": "Temperature (0.0-2.0, default: 0.7)",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Max tokens in het antwoord (default: 4096)",
                },
            },
            "required": ["model", "prompt"],
        }
