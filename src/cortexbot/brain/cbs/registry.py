"""FlowRegistry -- laad en match CBS flows vanuit YAML bestanden."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from cortexbot.brain.cbs.models import Flow


TRUST_RANK = {"owner": 0, "trusted": 1, "external": 2}


class FlowRegistry:
    """Beheert CBS flow-definities, geladen uit YAML."""

    def __init__(self, cbs_dir: Path) -> None:
        self._cbs_dir = Path(cbs_dir)
        self._flows: dict[str, Flow] = {}

    def load(self) -> int:
        """Laad alle flows uit de CBS directory. Retourneert aantal geladen flows."""
        self._flows.clear()
        self._cbs_dir.mkdir(parents=True, exist_ok=True)

        for yaml_path in sorted(self._cbs_dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
                if not data or not isinstance(data, dict):
                    continue
                flow = Flow.from_dict(data)
                if flow.id and flow.steps:
                    self._flows[flow.id] = flow
            except Exception as e:
                logger.warning("CBS flow {} overgeslagen: {}", yaml_path.name, e)

        logger.info("{} CBS flows geladen uit {}", len(self._flows), self._cbs_dir)
        return len(self._flows)

    def get(self, flow_id: str) -> Flow | None:
        return self._flows.get(flow_id)

    def list_flows(self) -> list[Flow]:
        return list(self._flows.values())

    def get_permanent_rules(self) -> list[Flow]:
        """Retourneer alle flows met permanent=True."""
        return [f for f in self._flows.values() if f.settings.permanent]

    def match_triggers(
        self,
        context: dict[str, Any],
        trust_level: str = "owner",
    ) -> list[Flow]:
        """Zoek flows waarvan de trigger-conditions matchen op de context.

        Evalueert alleen eenvoudige trigger-conditions (context, trust_level).
        Retourneert flows gesorteerd op priority (hoog eerst).
        """
        caller_rank = TRUST_RANK.get(trust_level, 2)
        matched: list[Flow] = []

        for flow in self._flows.values():
            flow_rank = TRUST_RANK.get(flow.settings.min_trust_level, 0)
            if caller_rank > flow_rank:
                continue

            if self._check_trigger(flow, context, trust_level):
                matched.append(flow)

        matched.sort(key=lambda f: f.settings.priority, reverse=True)
        return matched

    def _check_trigger(
        self,
        flow: Flow,
        context: dict[str, Any],
        trust_level: str,
    ) -> bool:
        """Evalueer of alle trigger-conditions van een flow matchen.

        Ondersteunde trigger types:
        - context: check context fields (exists/equals)
        - trust_level: check trust level
        - skill_active: check of een specifieke skill actief is (via context["skill_id"])
        - message_pattern: regex match op het user message (via context["user_message"])
        - has_attachments: check of er bijlagen zijn (via context["has_attachments"])
        """
        if not flow.trigger.conditions:
            return False

        for cond in flow.trigger.conditions:
            if cond.type == "context":
                if cond.operator == "exists":
                    if cond.field not in context or not context[cond.field]:
                        return False
                elif cond.operator == "equals":
                    if context.get(cond.field) != cond.value:
                        return False
                else:
                    if cond.field not in context:
                        return False

            elif cond.type == "trust_level":
                if trust_level != cond.value:
                    return False

            elif cond.type == "skill_active":
                active_skill = context.get("skill_id", "")
                if active_skill != cond.value:
                    return False

            elif cond.type == "message_pattern":
                user_message = context.get("user_message", "")
                if not user_message or not cond.pattern:
                    return False
                try:
                    if not re.search(cond.pattern, user_message, re.IGNORECASE):
                        return False
                except re.error:
                    return False

            elif cond.type == "has_attachments":
                has_att = bool(context.get("has_attachments"))
                expected = cond.value if cond.value is not None else True
                if has_att != expected:
                    return False

            else:
                # Onbekende trigger condition types -- log en skip
                logger.debug("CBS trigger: onbekend type '{}' in flow '{}'", cond.type, flow.id)

        return True
