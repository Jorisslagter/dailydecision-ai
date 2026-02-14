"""Credential detectie en DLP filtering."""

from __future__ import annotations

import re

# Patronen voor veelvoorkomende credentials
_PATTERNS = [
    (r"sk-or-[a-zA-Z0-9_-]{20,}", "OpenRouter API key"),
    (r"sk-[a-zA-Z0-9]{20,}", "OpenAI API key"),
    (r"ghp_[a-zA-Z0-9]{36}", "GitHub personal access token"),
    (r"glpat-[a-zA-Z0-9\-_]{20,}", "GitLab access token"),
    (r"xoxb-[0-9]{10,}-[a-zA-Z0-9]{20,}", "Slack bot token"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"-----BEGIN (?:RSA )?PRIVATE KEY-----", "Private key"),
    (r"(?i)password\s*[:=]\s*['\"][^'\"]{6,}['\"]", "Hardcoded password"),
    (r"(?i)(?:api[_-]?key|secret|token)\s*[:=]\s*['\"][a-zA-Z0-9_\-]{10,}['\"]", "API key/secret"),
]

_compiled = [(re.compile(p), label) for p, label in _PATTERNS]


def scan_text(text: str) -> list[dict[str, str]]:
    """Scan tekst op mogelijke credentials. Retourneert lijst van vondsten."""
    findings: list[dict[str, str]] = []
    for pattern, label in _compiled:
        for match in pattern.finditer(text):
            findings.append({
                "type": label,
                "match": match.group()[:20] + "...",
                "position": str(match.start()),
            })
    return findings


def redact_text(text: str) -> str:
    """Vervang gedetecteerde credentials door [REDACTED]."""
    result = text
    for pattern, _ in _compiled:
        result = pattern.sub("[REDACTED]", result)
    return result


def contains_secrets(text: str) -> bool:
    return len(scan_text(text)) > 0
