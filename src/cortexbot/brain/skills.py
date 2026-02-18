"""SkillRegistry -- laad en match skills vanuit YAML bestanden."""

from __future__ import annotations

from pathlib import Path

import yaml
from loguru import logger

from cortexbot.models.skills import Skill


class SkillRegistry:
    """Beheert herbruikbare prompt templates (skills)."""

    def __init__(self, skills_dir: Path, known_tool_names: set[str] | None = None) -> None:
        self._skills_dir = Path(skills_dir)
        self._skills: dict[str, Skill] = {}
        self._known_tools = known_tool_names or set()

    def load(self) -> int:
        """Laad alle skills uit de skills directory. Retourneert aantal geladen skills."""
        self._skills.clear()
        self._skills_dir.mkdir(parents=True, exist_ok=True)

        for yaml_path in sorted(self._skills_dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
                if not data or not isinstance(data, dict):
                    continue
                skill = Skill.from_dict(data)
                if skill.id:
                    if skill.direct_tool and self._known_tools and skill.direct_tool not in self._known_tools:
                        logger.warning(
                            "Skill '{}' verwijst naar onbekende tool '{}' -- direct_tool wordt genegeerd",
                            skill.id, skill.direct_tool,
                        )
                        skill.direct_tool = ""
                    self._skills[skill.id] = skill
            except Exception as e:
                logger.warning("Skill {} overgeslagen: {}", yaml_path.name, e)

        logger.info("{} skills geladen uit {}", len(self._skills), self._skills_dir)
        return len(self._skills)

    def match(self, user_input: str, trust_level: str = "owner") -> Skill | None:
        """Zoek de eerste skill die matcht op de gebruikersinvoer.

        Filtert op min_trust_level: owner > trusted > external.
        Een skill met min_trust_level="trusted" is beschikbaar voor owner en trusted.
        """
        trust_rank = {"owner": 0, "trusted": 1, "external": 2}
        caller_rank = trust_rank.get(trust_level, 2)

        for skill in self._skills.values():
            skill_rank = trust_rank.get(skill.min_trust_level, 0)
            if caller_rank > skill_rank:
                continue  # Caller heeft te weinig rechten
            if skill.trigger.matches(user_input):
                return skill
        return None

    def render(self, skill: Skill, user_input: str) -> str:
        """Vul de skill template in met variabelen uit de gebruikersinvoer."""
        # Verwijder het commando-prefix uit de input als dat er is
        remaining = user_input.strip()
        if skill.trigger.command and remaining.lower().startswith(skill.trigger.command.lower()):
            remaining = remaining[len(skill.trigger.command):].strip()

        # Bouw variabelen dict op
        variables: dict[str, str] = {"user_input": remaining}
        for var in skill.variables:
            if var.name not in variables:
                variables[var.name] = var.default

        # Vul template in (simpele {var} substitutie)
        template = skill.prompt_template
        for name, value in variables.items():
            template = template.replace(f"{{{name}}}", value)

        return template

    def list_skills(self) -> list[Skill]:
        """Retourneer alle geladen skills."""
        return list(self._skills.values())

    def get(self, skill_id: str) -> Skill | None:
        """Haal een skill op op ID."""
        return self._skills.get(skill_id)
