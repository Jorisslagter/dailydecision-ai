"""ManageSkills tool -- beheer skill YAML bestanden."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Awaitable, Callable

import yaml
from loguru import logger

from cortexbot.models.skills import Skill
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

_ID_RE = re.compile(r"^[a-z][a-z0-9-]{1,39}$")


class ManageSkills(Tool):
    name = "manage_skills"
    description = (
        "Beheer en gebruik skills (herbruikbare prompt templates). "
        "Acties: list (toon alle skills), "
        "create (maak nieuwe skill YAML), "
        "update (wijzig bestaande skill), "
        "delete (verwijder een skill), "
        "execute (voer een skill uit met input, retourneert gerenderde prompt). "
        "Skills worden opgeslagen als YAML in data/skills/."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(
        self,
        skills_dir: Path,
        on_changed: Callable[[], Any] | None = None,
    ) -> None:
        self._skills_dir = Path(skills_dir)
        self._on_changed = on_changed

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "list": self._list,
            "create": self._create,
            "update": self._update,
            "delete": self._delete,
            "execute": self._execute,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return await actions[action](**kwargs)

    async def _list(self, **_: Any) -> str:
        self._skills_dir.mkdir(parents=True, exist_ok=True)
        skills = self._load_all()
        if not skills:
            return "Geen skills gevonden in data/skills/."
        lines = []
        for s in skills:
            trigger_info = s.trigger.command or s.trigger.pattern or "(geen trigger)"
            lines.append(f"- {s.id}: {s.name} (trigger={trigger_info})")
        return "\n".join(lines)

    async def _create(self, **kwargs: Any) -> str:
        skill_id = kwargs.get("id", "")
        if not skill_id:
            return "Parameter 'id' is vereist."
        if not _ID_RE.match(skill_id):
            return (
                f"Ongeldige ID '{skill_id}'. "
                "Vereist: lowercase, start met letter, 2-40 tekens, "
                "alleen letters, cijfers en hyphens."
            )

        yaml_path = self._skills_dir / f"{skill_id}.yaml"
        if yaml_path.exists():
            return f"Skill '{skill_id}' bestaat al. Gebruik action='update' om te wijzigen."

        name = kwargs.get("name", "")
        prompt_template = kwargs.get("prompt_template", "")
        if not name:
            return "Parameter 'name' is vereist."
        if not prompt_template:
            return "Parameter 'prompt_template' is vereist."

        data: dict[str, Any] = {
            "id": skill_id,
            "name": name,
            "prompt_template": prompt_template,
        }
        if kwargs.get("description"):
            data["description"] = kwargs["description"]
        if kwargs.get("trigger"):
            data["trigger"] = kwargs["trigger"]
        if kwargs.get("variables"):
            data["variables"] = kwargs["variables"]
        if kwargs.get("permission"):
            data["permission"] = kwargs["permission"]

        # Valideer door te parsen
        try:
            Skill.from_dict(data)
        except Exception as e:
            return f"Validatiefout: {e}"

        self._atomic_write(yaml_path, data)
        await self._notify_changed()
        return f"Skill '{skill_id}' aangemaakt."

    async def _update(self, **kwargs: Any) -> str:
        skill_id = kwargs.get("id", "")
        if not skill_id:
            return "Parameter 'id' is vereist."

        yaml_path = self._skills_dir / f"{skill_id}.yaml"
        if not yaml_path.exists():
            return f"Skill '{skill_id}' niet gevonden."

        existing = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not existing or not isinstance(existing, dict):
            return f"Ongeldig YAML bestand voor '{skill_id}'."

        updatable = ["name", "description", "prompt_template", "trigger", "variables", "permission"]
        for key in updatable:
            if key in kwargs and kwargs[key] is not None:
                existing[key] = kwargs[key]

        try:
            Skill.from_dict(existing)
        except Exception as e:
            return f"Validatiefout: {e}"

        self._atomic_write(yaml_path, existing)
        await self._notify_changed()
        return f"Skill '{skill_id}' bijgewerkt."

    async def _delete(self, id: str = "", **_: Any) -> str:
        if not id:
            return "Parameter 'id' is vereist."
        yaml_path = self._skills_dir / f"{id}.yaml"
        if not yaml_path.exists():
            return f"Skill '{id}' niet gevonden."
        yaml_path.unlink()
        await self._notify_changed()
        return f"Skill '{id}' verwijderd."

    async def _execute(self, id: str = "", input: str = "", **_: Any) -> str:
        """Voer een skill uit: render de template met de meegegeven input."""
        if not id:
            return "Parameter 'id' is vereist."
        skill = self._load_skill(id)
        if not skill:
            return f"Skill '{id}' niet gevonden."

        # Render de template met de input als user_input
        variables: dict[str, str] = {"user_input": input}
        for var in skill.variables:
            if var.name not in variables:
                variables[var.name] = var.default

        rendered = skill.prompt_template
        for name, value in variables.items():
            rendered = rendered.replace(f"{{{name}}}", value)

        return rendered

    def _load_skill(self, skill_id: str) -> Skill | None:
        """Laad een enkele skill op ID."""
        yaml_path = self._skills_dir / f"{skill_id}.yaml"
        if not yaml_path.exists():
            return None
        try:
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if data and isinstance(data, dict):
                return Skill.from_dict(data)
        except Exception as e:
            logger.warning("Kan skill {} niet laden: {}", skill_id, e)
        return None

    def _load_all(self) -> list[Skill]:
        result = []
        for yaml_path in sorted(self._skills_dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
                if data and isinstance(data, dict):
                    result.append(Skill.from_dict(data))
            except Exception as e:
                logger.warning("Overslaan van {}: {}", yaml_path.name, e)
        return result

    def _atomic_write(self, path: Path, data: dict) -> None:
        self._skills_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=self._skills_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    async def _notify_changed(self) -> None:
        if self._on_changed:
            try:
                result = self._on_changed()
                if hasattr(result, "__await__"):
                    await result
            except Exception as e:
                logger.error("Fout bij reload na skill wijziging: {}", e)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "update", "delete", "execute"],
                    "description": "De actie om uit te voeren.",
                },
                "id": {
                    "type": "string",
                    "description": "ID van de skill (vereist voor create/update/delete/execute).",
                },
                "input": {
                    "type": "string",
                    "description": "Invoertekst voor de skill (gebruikt bij action='execute', wordt {user_input} in de template).",
                },
                "name": {
                    "type": "string",
                    "description": "Naam van de skill (vereist voor create).",
                },
                "description": {
                    "type": "string",
                    "description": "Beschrijving van de skill.",
                },
                "prompt_template": {
                    "type": "string",
                    "description": "De prompt template (vereist voor create). Gebruik {user_input} voor gebruikersinvoer.",
                },
                "trigger": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Commando prefix (bijv. '/commit')"},
                        "pattern": {"type": "string", "description": "Regex patroon voor matching"},
                    },
                    "description": "Wanneer deze skill geactiveerd wordt.",
                },
                "variables": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "default": {"type": "string"},
                            "description": {"type": "string"},
                        },
                    },
                    "description": "Template variabelen.",
                },
                "permission": {
                    "type": "string",
                    "enum": ["read", "write", "execute"],
                    "description": "Minimale permissie voor deze skill.",
                },
            },
            "required": ["action"],
        }
