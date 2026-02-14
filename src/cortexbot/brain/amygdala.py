"""Amygdala -- risicobeoordeling voor taken en tool calls."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from loguru import logger

from cortexbot.models.types import RiskLevel, Task, ToolCall

# Destructieve keywords in taak-beschrijvingen
_CRITICAL_PATTERNS = [
    re.compile(r"\b(?:verwijder|delete|remove|drop|destroy|wipe|format)\b.*\b(?:alle|all|everything|alles)\b", re.I),
    re.compile(r"\b(?:rm\s+-rf|sudo\s+rm|format\s+c:)", re.I),
    re.compile(r"\b(?:drop\s+(?:table|database|schema))\b", re.I),
]

_HIGH_PATTERNS = [
    re.compile(r"\b(?:verwijder|delete|remove|overwrite|overschrijf)\b", re.I),
    re.compile(r"\b(?:chmod|chown|sudo|su\s)\b", re.I),
    re.compile(r"\b(?:install|uninstall|upgrade)\b", re.I),
    re.compile(r"\b(?:push|deploy|publish)\b", re.I),
]

_MEDIUM_PATTERNS = [
    re.compile(r"\b(?:schrijf|write|create|maak|edit|wijzig|modify)\b", re.I),
    re.compile(r"\b(?:move|mv|rename|hernoem)\b", re.I),
]

# Gevaarlijke paden
_DANGEROUS_PATHS = [
    "/etc", "/usr", "/bin", "/sbin", "/boot", "/dev", "/proc", "/sys",
    "/var/log", "/root", "~/.ssh", "~/.gnupg",
    "C:\\Windows", "C:\\System32",
]

# Gevaarlijke tool argumenten
_DANGEROUS_TOOL_ARGS = {
    "shell_exec": [
        re.compile(r"\brm\s+-[rf]", re.I),
        re.compile(r"\b(?:sudo|su)\b", re.I),
        re.compile(r">\s*/dev/", re.I),
        re.compile(r"\bkill\s+-9", re.I),
    ],
    "write_file": [
        re.compile(r"(?:/etc/|/usr/|~/.ssh/)", re.I),
    ],
}


@dataclass
class RiskAssessment:
    level: RiskLevel
    reasons: list[str]
    blocked: bool = False


class Amygdala:
    """Risk assessment engine -- evalueert taken en tool calls op gevaar."""

    def evaluate_task(self, task: Task) -> RiskAssessment:
        """Beoordeel het risico van een taak."""
        reasons: list[str] = []
        desc = task.description

        # Check critical
        for pattern in _CRITICAL_PATTERNS:
            if pattern.search(desc):
                reasons.append(f"Destructief patroon: {pattern.pattern[:40]}")
                logger.warning("CRITICAL risk: {}", task.description[:80])
                return RiskAssessment(RiskLevel.CRITICAL, reasons, blocked=True)

        # Check high
        for pattern in _HIGH_PATTERNS:
            if pattern.search(desc):
                reasons.append(f"Risicovol patroon: {pattern.pattern[:40]}")

        if reasons:
            return RiskAssessment(RiskLevel.HIGH, reasons)

        # Check medium
        for pattern in _MEDIUM_PATTERNS:
            if pattern.search(desc):
                reasons.append(f"Schrijf-operatie: {pattern.pattern[:40]}")

        if reasons:
            return RiskAssessment(RiskLevel.MEDIUM, reasons)

        return RiskAssessment(RiskLevel.LOW, [])

    def evaluate_tool_call(self, tool_call: ToolCall) -> RiskAssessment:
        """Beoordeel het risico van een specifieke tool call."""
        reasons: list[str] = []

        # Check gevaarlijke paden in argumenten
        for key, value in tool_call.arguments.items():
            if isinstance(value, str):
                for dangerous_path in _DANGEROUS_PATHS:
                    if dangerous_path in value:
                        reasons.append(f"Gevaarlijk pad: {dangerous_path}")
                        return RiskAssessment(RiskLevel.CRITICAL, reasons, blocked=True)

        # Check tool-specifieke patronen
        patterns = _DANGEROUS_TOOL_ARGS.get(tool_call.name, [])
        for key, value in tool_call.arguments.items():
            if isinstance(value, str):
                for pattern in patterns:
                    if pattern.search(value):
                        reasons.append(f"Gevaarlijk argument in {key}")
                        return RiskAssessment(RiskLevel.HIGH, reasons)

        # Write tools zijn medium risk
        if tool_call.name in ("write_file", "shell_exec"):
            return RiskAssessment(RiskLevel.MEDIUM, ["Schrijf/exec operatie"])

        return RiskAssessment(RiskLevel.LOW, [])

    async def log_assessment(
        self, db: Any, task_id: str, assessment: RiskAssessment
    ) -> None:
        """Log een risicobeoordeling in de audit log."""
        await db.insert("audit_log", {
            "event_type": "risk_assessment",
            "task_id": task_id,
            "details": str({
                "level": assessment.level.value,
                "reasons": assessment.reasons,
                "blocked": assessment.blocked,
            }),
        })
