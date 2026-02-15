"""ManagePurposes tool -- beheer purpose YAML bestanden."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Awaitable

import yaml
from loguru import logger

from cortexbot.brain.hypothalamus import Purpose, PurposeStatus
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

_ID_RE = re.compile(r"^[a-z][a-z0-9-]{1,39}$")

_VALID_CONDITION_TYPES = {"time_window", "day_of_week", "interval", "file_exists"}
_VALID_NOTIFY_ON = {"always", "success", "failure"}


class ManagePurposes(Tool):
    name = "manage_purposes"
    description = (
        "Beheer purposes (proactieve taken) voor CortexBot. "
        "Acties: list (toon alle purposes met status), "
        "create (maak nieuw purpose YAML), "
        "update (wijzig bestaand purpose), "
        "pause (pauzeer een purpose), "
        "resume (hervat een purpose), "
        "delete (verwijder een purpose). "
        "Purposes worden opgeslagen als YAML in data/purposes/."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(
        self,
        purposes_dir: Path,
        on_changed: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._purposes_dir = Path(purposes_dir)
        self._on_changed = on_changed

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "list": self._list,
            "create": self._create,
            "update": self._update,
            "pause": self._pause,
            "resume": self._resume,
            "delete": self._delete,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return await actions[action](**kwargs)

    # --- Acties ---

    async def _list(self, **_: Any) -> str:
        self._purposes_dir.mkdir(parents=True, exist_ok=True)
        purposes = self._load_all()
        if not purposes:
            return "Geen purposes gevonden in data/purposes/."

        lines = []
        for p in sorted(purposes, key=lambda x: x.priority):
            lines.append(
                f"- {p.id}: {p.name} (status={p.status.value}, "
                f"priority={p.priority}, max_daily={p.max_daily_runs})"
            )
        return "\n".join(lines)

    async def _create(self, **kwargs: Any) -> str:
        purpose_id = kwargs.get("id", "")
        if not purpose_id:
            return "Parameter 'id' is vereist."
        if err := self._validate_id(purpose_id):
            return err

        yaml_path = self._purposes_dir / f"{purpose_id}.yaml"
        if yaml_path.exists():
            return f"Purpose '{purpose_id}' bestaat al. Gebruik action='update' om te wijzigen."

        # Bouw purpose data
        data = self._build_purpose_data(purpose_id, kwargs)
        if isinstance(data, str):
            return data  # Foutmelding

        # Valideer via Pydantic
        if err := self._validate_purpose(data):
            return err

        # Schrijf atomair
        self._atomic_write(yaml_path, data)
        await self._notify_changed()
        return f"Purpose '{purpose_id}' aangemaakt."

    async def _update(self, **kwargs: Any) -> str:
        purpose_id = kwargs.get("id", "")
        if not purpose_id:
            return "Parameter 'id' is vereist."

        yaml_path = self._purposes_dir / f"{purpose_id}.yaml"
        if not yaml_path.exists():
            return f"Purpose '{purpose_id}' niet gevonden."

        # Laad bestaande data
        existing = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not existing or not isinstance(existing, dict):
            return f"Ongeldig YAML bestand voor '{purpose_id}'."

        # Merge updates
        updatable = [
            "name", "description", "prompt_template", "conditions",
            "priority", "max_daily_runs", "max_tokens_per_run",
            "cooldown_minutes", "notify", "status",
        ]
        for key in updatable:
            if key in kwargs and kwargs[key] is not None:
                existing[key] = kwargs[key]

        # Valideer via Pydantic
        if err := self._validate_purpose(existing):
            return err

        self._atomic_write(yaml_path, existing)
        await self._notify_changed()
        return f"Purpose '{purpose_id}' bijgewerkt."

    async def _pause(self, id: str = "", **_: Any) -> str:
        if not id:
            return "Parameter 'id' is vereist."
        return await self._set_status(id, PurposeStatus.PAUSED)

    async def _resume(self, id: str = "", **_: Any) -> str:
        if not id:
            return "Parameter 'id' is vereist."
        return await self._set_status(id, PurposeStatus.ACTIVE)

    async def _delete(self, id: str = "", **_: Any) -> str:
        if not id:
            return "Parameter 'id' is vereist."
        yaml_path = self._purposes_dir / f"{id}.yaml"
        if not yaml_path.exists():
            return f"Purpose '{id}' niet gevonden."
        yaml_path.unlink()
        await self._notify_changed()
        return f"Purpose '{id}' verwijderd."

    async def _set_status(self, purpose_id: str, status: PurposeStatus) -> str:
        yaml_path = self._purposes_dir / f"{purpose_id}.yaml"
        if not yaml_path.exists():
            return f"Purpose '{purpose_id}' niet gevonden."

        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not data or not isinstance(data, dict):
            return f"Ongeldig YAML bestand voor '{purpose_id}'."

        data["status"] = status.value
        self._atomic_write(yaml_path, data)
        await self._notify_changed()
        return f"Purpose '{purpose_id}' status gewijzigd naar '{status.value}'."

    # --- Helpers ---

    def _load_all(self) -> list[Purpose]:
        """Laad alle geldige purposes van disk."""
        result = []
        for yaml_path in sorted(self._purposes_dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
                if data and isinstance(data, dict):
                    result.append(Purpose(**data))
            except Exception as e:
                logger.warning("Overslaan van {}: {}", yaml_path.name, e)
        return result

    @staticmethod
    def _validate_id(purpose_id: str) -> str | None:
        if not _ID_RE.match(purpose_id):
            return (
                f"Ongeldige ID '{purpose_id}'. "
                "Vereist: lowercase, start met letter, 2-40 tekens, "
                "alleen letters, cijfers en hyphens."
            )
        return None

    @staticmethod
    def _build_purpose_data(purpose_id: str, kwargs: dict[str, Any]) -> dict | str:
        """Bouw een purpose dict vanuit kwargs. Returnt str bij fout."""
        name = kwargs.get("name", "")
        prompt_template = kwargs.get("prompt_template", "")
        if not name:
            return "Parameter 'name' is vereist."
        if not prompt_template:
            return "Parameter 'prompt_template' is vereist."

        data: dict[str, Any] = {
            "id": purpose_id,
            "name": name,
            "prompt_template": prompt_template,
        }
        optional = [
            "description", "conditions", "priority", "max_daily_runs",
            "max_tokens_per_run", "cooldown_minutes", "notify",
        ]
        for key in optional:
            if key in kwargs and kwargs[key] is not None:
                data[key] = kwargs[key]
        return data

    @staticmethod
    def _validate_purpose(data: dict) -> str | None:
        """Valideer purpose data via Pydantic model."""
        try:
            Purpose(**data)
        except Exception as e:
            return f"Validatiefout: {e}"
        return None

    def _atomic_write(self, path: Path, data: dict) -> None:
        """Schrijf YAML atomair via temp file + rename."""
        self._purposes_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=self._purposes_dir, suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yaml.dump(
                    data, f,
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False,
                )
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    async def _notify_changed(self) -> None:
        """Notificeer Hypothalamus dat purposes zijn gewijzigd."""
        if self._on_changed:
            try:
                await self._on_changed()
            except Exception as e:
                logger.error("Fout bij reload na purpose wijziging: {}", e)

    # --- Schema ---

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "update", "pause", "resume", "delete"],
                    "description": "De actie om uit te voeren.",
                },
                "id": {
                    "type": "string",
                    "description": "ID van de purpose (vereist voor create/update/pause/resume/delete).",
                },
                "name": {
                    "type": "string",
                    "description": "Naam van de purpose (vereist voor create).",
                },
                "description": {
                    "type": "string",
                    "description": "Beschrijving van de purpose.",
                },
                "prompt_template": {
                    "type": "string",
                    "description": "De prompt die wordt uitgevoerd (max 2000 tekens, vereist voor create).",
                },
                "conditions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": list(_VALID_CONDITION_TYPES),
                            },
                            "value": {"type": "string"},
                        },
                    },
                    "description": "Wanneer de purpose moet draaien.",
                },
                "priority": {
                    "type": "integer",
                    "description": "Prioriteit (lager = belangrijker, default 5).",
                },
                "max_daily_runs": {
                    "type": "integer",
                    "description": "Maximaal aantal runs per dag.",
                },
                "max_tokens_per_run": {
                    "type": "integer",
                    "description": "Maximum tokens per uitvoering.",
                },
                "cooldown_minutes": {
                    "type": "integer",
                    "description": "Minimale minuten tussen runs.",
                },
                "notify": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string"},
                            "on": {
                                "type": "string",
                                "enum": list(_VALID_NOTIFY_ON),
                            },
                        },
                    },
                    "description": "Notify targets na uitvoering.",
                },
            },
            "required": ["action"],
        }
