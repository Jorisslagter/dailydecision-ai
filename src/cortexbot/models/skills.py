"""Skill datamodel voor herbruikbare prompt templates."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SkillTrigger:
    """Wanneer een skill geactiveerd wordt."""
    command: str = ""    # bijv. "/commit"
    pattern: str = ""    # regex patroon, bijv. "maak.*commit"

    def matches(self, user_input: str) -> bool:
        """Check of de input deze trigger activeert."""
        text = user_input.strip()
        if self.command and text.lower().startswith(self.command.lower()):
            return True
        if self.pattern:
            try:
                if re.search(self.pattern, text, re.IGNORECASE):
                    return True
            except re.error:
                pass
        return False


@dataclass
class SkillVariable:
    """Een variabele in een skill template."""
    name: str
    default: str = ""
    description: str = ""


@dataclass
class Skill:
    """Een herbruikbare prompt template."""
    id: str
    name: str
    description: str = ""
    trigger: SkillTrigger = field(default_factory=SkillTrigger)
    prompt_template: str = ""
    variables: list[SkillVariable] = field(default_factory=list)
    permission: str = "read"
    min_trust_level: str = "owner"  # owner/trusted/external
    direct_tool: str = ""  # tool naam voor directe executie (bypassed LLM)
    direct_tool_args: dict = field(default_factory=dict)  # statische tool args

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Skill:
        """Maak een Skill vanuit een YAML-achtige dict."""
        trigger_data = data.get("trigger", {})
        trigger = SkillTrigger(
            command=trigger_data.get("command", ""),
            pattern=trigger_data.get("pattern", ""),
        )
        variables = [
            SkillVariable(
                name=v.get("name", ""),
                default=v.get("default", ""),
                description=v.get("description", ""),
            )
            for v in data.get("variables", [])
        ]
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            trigger=trigger,
            prompt_template=data.get("prompt_template", ""),
            variables=variables,
            permission=data.get("permission", "read"),
            min_trust_level=data.get("min_trust_level", "owner"),
            direct_tool=data.get("direct_tool", ""),
            direct_tool_args=data.get("direct_tool_args", {}),
        )
