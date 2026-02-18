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

# Veilige paden die niet geblokkeerd moeten worden (bijv. /dev/null in shell redirects)
_SAFE_PATH_EXCEPTIONS = [
    "/dev/null", "/dev/stdin", "/dev/stdout", "/dev/stderr",
    "/dev/fd/",  # file descriptors
]

# Gevaarlijke tool argumenten
_DANGEROUS_TOOL_ARGS = {
    "shell_exec": [
        re.compile(r"\brm\s+-[rf]", re.I),
        re.compile(r"\b(?:sudo|su)\b", re.I),
        re.compile(r">\s*/dev/(?!null\b)", re.I),
        re.compile(r"\bkill\s+-9", re.I),
    ],
    "write_file": [
        re.compile(r"(?:/etc/|/usr/|~/.ssh/)", re.I),
    ],
    "edit_file": [
        re.compile(r"(?:/etc/|/usr/|~/.ssh/)", re.I),
    ],
    "web_fetch": [
        re.compile(r"(?:file://|ftp://|data:)", re.I),
        re.compile(r"(?:127\.0\.0\.1|localhost|0\.0\.0\.0|::1)", re.I),
        # Cloud metadata endpoints (AWS, GCP, Azure)
        re.compile(r"169\.254\.169\.254", re.I),
        re.compile(r"metadata\.google\.internal", re.I),
        re.compile(r"169\.254\.170\.2", re.I),  # AWS ECS task metadata
        re.compile(r"fd00:ec2::254", re.I),  # AWS IPv6 metadata
        # Private IP ranges (RFC 1918 + link-local)
        re.compile(r"(?:^|://)10\.\d{1,3}\.\d{1,3}\.\d{1,3}", re.I),
        re.compile(r"(?:^|://)172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}", re.I),
        re.compile(r"(?:^|://)192\.168\.\d{1,3}\.\d{1,3}", re.I),
        re.compile(r"(?:^|://)169\.254\.\d{1,3}\.\d{1,3}", re.I),
    ],
}


# Argumenten die daadwerkelijk paden bevatten (de rest is content/data).
# shell_exec 'command' wordt apart gecheckt via _DANGEROUS_TOOL_ARGS.
_PATH_ARGUMENTS: dict[str, set[str]] = {
    "read_file": {"path"},
    "write_file": {"path"},
    "edit_file": {"path"},
    "list_dir": {"path"},
    "grep_search": {"path"},
    "glob_find": {"path", "pattern"},
    "shell_exec": {"command"},
    "web_fetch": set(),        # geen pad-argumenten, SSRF check via _DANGEROUS_TOOL_ARGS
    "web_search": set(),
    "ask_user": set(),
    "send_message": set(),
    "manage_agents": set(),
    "manage_contacts": set(),
    "manage_session": set(),
    "manage_purposes": set(),
    "manage_skills": set(),
    "spawn_agent": set(),
    "restart_server": set(),
}


def _is_real_dangerous_path(value: str, dangerous_path: str) -> bool:
    """Check of een dangerous path echt als systeempad voorkomt in de waarde.

    Voorkomt false positives zoals `.venv/bin/ruff` voor `/bin`.
    Een match is echt als het dangerous path:
    - aan het begin van de string staat, of
    - voorafgegaan wordt door whitespace of een shell-operator,
    EN niet voorafgegaan wordt door een pad-component (bijv. `.venv/`).
    """
    # Zoek alle voorkomens van het dangerous path in de value
    start = 0
    while True:
        idx = value.find(dangerous_path, start)
        if idx == -1:
            return False

        # Check of het een echt pad is: moet aan begin staan of na whitespace/shell-op
        if idx == 0:
            return True

        preceding_char = value[idx - 1]
        # Als het voorafgegaan wordt door een pad-separator, is het een subpad
        # (bijv. `.venv/bin` -> `/bin` is subpad, niet systeempad)
        if preceding_char in "/\\":
            # Dit is een subpad zoals .venv/bin -- geen systeempad
            start = idx + len(dangerous_path)
            continue

        # Na whitespace of shell-operator is het een echt argument
        if preceding_char in " \t;|&\n":
            return True

        start = idx + len(dangerous_path)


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

        # Check gevaarlijke paden alleen in pad-gerelateerde argumenten
        path_keys = _PATH_ARGUMENTS.get(tool_call.name)
        if path_keys is None:
            # Onbekende tool: check alleen keys die op een pad lijken
            path_keys = {
                k for k in tool_call.arguments
                if k.endswith(("path", "file", "dir", "directory"))
            }

        for key in path_keys:
            value = tool_call.arguments.get(key)
            if isinstance(value, str):
                for dangerous_path in _DANGEROUS_PATHS:
                    if not _is_real_dangerous_path(value, dangerous_path):
                        continue
                    if any(safe in value for safe in _SAFE_PATH_EXCEPTIONS):
                        continue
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
        if tool_call.name in ("write_file", "edit_file", "shell_exec"):
            return RiskAssessment(RiskLevel.MEDIUM, ["Schrijf/exec operatie"])

        # Web fetch is low-medium risk (externe content)
        if tool_call.name == "web_fetch":
            return RiskAssessment(RiskLevel.LOW, ["Externe URL ophalen"])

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
