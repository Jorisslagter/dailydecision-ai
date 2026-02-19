"""Vultr Cloud API tools voor VPS/infra beheer."""

from __future__ import annotations

from typing import Any

import httpx
from loguru import logger

from cortexbot.config import Settings
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

_VULTR_API_BASE = "https://api.vultr.com/v2"
_TIMEOUT = 30.0


class VultrClient:
    """Gedeelde Vultr API client."""

    def __init__(self, api_key: str) -> None:
        self._client = httpx.AsyncClient(
            base_url=_VULTR_API_BASE,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=_TIMEOUT,
        )

    async def get(self, path: str, params: dict | None = None) -> dict:
        resp = await self._client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()

    async def post(self, path: str, json: dict) -> dict:
        resp = await self._client.post(path, json=json)
        resp.raise_for_status()
        return resp.json()

    async def close(self) -> None:
        await self._client.aclose()


def _fmt_instance(inst: dict) -> str:
    iid = inst.get("id", "?")
    label = inst.get("label") or inst.get("hostname", "?")
    status = inst.get("status", "?")
    power = inst.get("power_status", "?")
    region = inst.get("region", "?")
    plan = inst.get("plan", "?")
    ip = inst.get("main_ip", "?")
    vcpu = inst.get("vcpu_count", "?")
    ram = inst.get("ram", "?")
    disk = inst.get("disk", "?")
    return f"{label} [{iid}] | {status}/{power} | {region} | {plan} | {ip} | {vcpu}vCPU {ram}MB RAM {disk}GB"


class VultrListInstances(Tool):
    name = "vultr_list_instances"
    description = (
        "Toon alle Vultr VPS/cloud instances. "
        "Geeft status, regio, plan, IP-adres en resource info per server."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, settings: Settings) -> None:
        self._client = VultrClient(settings.vultr_api_key.get_secret_value())

    async def execute(self, **kwargs: Any) -> str:
        try:
            data = await self._client.get("/instances", params={"per_page": 100})
        except httpx.HTTPStatusError as e:
            return f"Error: Vultr API {e.response.status_code}: {e.response.text[:200]}"
        except httpx.TransportError as e:
            return f"Error: verbinding mislukt: {e}"

        instances = data.get("instances", [])
        if not instances:
            return "Geen Vultr instances gevonden."

        lines = [f"{len(instances)} instance(s):"]
        for inst in instances:
            lines.append("  " + _fmt_instance(inst))
        return "\n".join(lines)

    def parameters_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}


class VultrGetInstance(Tool):
    name = "vultr_get_instance"
    description = (
        "Haal details op van een specifieke Vultr VPS. "
        "Geeft uitgebreide info inclusief OS, netwerk, kosten en datums."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, settings: Settings) -> None:
        self._client = VultrClient(settings.vultr_api_key.get_secret_value())

    async def execute(self, instance_id: str = "", **kwargs: Any) -> str:
        if not instance_id:
            return "Error: instance_id is vereist"
        try:
            data = await self._client.get(f"/instances/{instance_id}")
        except httpx.HTTPStatusError as e:
            return f"Error: Vultr API {e.response.status_code}: {e.response.text[:200]}"
        except httpx.TransportError as e:
            return f"Error: verbinding mislukt: {e}"

        inst = data.get("instance", {})
        lines = [
            _fmt_instance(inst),
            f"OS: {inst.get('os', '?')} (ID: {inst.get('os_id', '?')})",
            f"IPv6: {inst.get('v6_main_ip', 'geen')}",
            f"Tags: {', '.join(inst.get('tags', [])) or 'geen'}",
            f"Aangemaakt: {inst.get('date_created', '?')}",
            f"Kosten/uur: ${inst.get('hour_price', 0):.4f} | Kosten/maand: ${inst.get('monthly_charge', 0):.2f}",
        ]
        return "\n".join(lines)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "instance_id": {
                    "type": "string",
                    "description": "Vultr instance ID (UUID)",
                },
            },
            "required": ["instance_id"],
        }


class VultrManageInstance(Tool):
    name = "vultr_manage_instance"
    description = (
        "Beheer een Vultr VPS: start, stop, reboot of verwijder een server. "
        "Vereist bevestiging voor destructieve acties (halt/destroy)."
    )
    required_permission = PermissionLevel.EXECUTE

    def __init__(self, settings: Settings) -> None:
        self._client = VultrClient(settings.vultr_api_key.get_secret_value())

    async def execute(
        self,
        instance_id: str = "",
        action: str = "",
        confirm: bool = False,
        **kwargs: Any,
    ) -> str:
        if not instance_id:
            return "Error: instance_id is vereist"
        if not action:
            return "Error: action is vereist (start/stop/reboot/destroy)"

        action = action.lower()
        destructive = action in ("destroy", "halt")

        if destructive and not confirm:
            return (
                f"Bevestiging vereist voor '{action}'. "
                "Roep opnieuw aan met confirm=true als je zeker weet dat je dit wil."
            )

        try:
            if action == "destroy":
                resp = await self._client._client.delete(f"/instances/{instance_id}")
                resp.raise_for_status()
                return f"Instance {instance_id} verwijderd."
            else:
                endpoint = f"/instances/{instance_id}/{action}"
                data = await self._client.post(endpoint, json={})
                return f"Actie '{action}' uitgevoerd op {instance_id}. Response: {data}"
        except httpx.HTTPStatusError as e:
            return f"Error: Vultr API {e.response.status_code}: {e.response.text[:300]}"
        except httpx.TransportError as e:
            return f"Error: verbinding mislukt: {e}"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "instance_id": {
                    "type": "string",
                    "description": "Vultr instance ID (UUID)",
                },
                "action": {
                    "type": "string",
                    "enum": ["start", "stop", "reboot", "destroy"],
                    "description": "Actie: start/stop/reboot/destroy",
                },
                "confirm": {
                    "type": "boolean",
                    "description": "Bevestiging voor destructieve acties (halt/destroy)",
                },
            },
            "required": ["instance_id", "action"],
        }


class VultrListInferenceModels(Tool):
    name = "vultr_list_inference_models"
    description = (
        "Toon beschikbare modellen op Vultr Serverless Inference. "
        "Gebruik het model ID met prefix 'vultr/' om via Vultr te infereren."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.vultr_inference_api_key.get_secret_value()
        self._base_url = settings.vultr_inference_base_url

    async def execute(self, **kwargs: Any) -> str:
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=_TIMEOUT,
            ) as client:
                resp = await client.get("/models")
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as e:
            return f"Error: Vultr Inference API {e.response.status_code}: {e.response.text[:200]}"
        except httpx.TransportError as e:
            return f"Error: verbinding mislukt: {e}"

        models = data.get("data", data if isinstance(data, list) else [])
        if not models:
            return "Geen modellen gevonden."

        lines = [f"{len(models)} model(s) beschikbaar (gebruik prefix 'vultr/' in model ID):"]
        for m in models:
            mid = m.get("id", "?") if isinstance(m, dict) else str(m)
            name = m.get("name", "") if isinstance(m, dict) else ""
            lines.append(f"  vultr/{mid}" + (f" ({name})" if name else ""))
        return "\n".join(lines)

    def parameters_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}
