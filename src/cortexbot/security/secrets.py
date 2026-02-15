"""Credential detectie en DLP filtering."""

from __future__ import annotations

import re

# Patronen voor veelvoorkomende credentials
_PATTERNS = [
    # AI/LLM providers
    (r"sk-or-[a-zA-Z0-9_-]{20,}", "OpenRouter API key"),
    (r"sk-[a-zA-Z0-9]{20,}", "OpenAI API key"),
    (r"sk-ant-[a-zA-Z0-9_-]{20,}", "Anthropic API key"),

    # Git platforms
    (r"ghp_[a-zA-Z0-9]{36}", "GitHub personal access token"),
    (r"gho_[a-zA-Z0-9]{36}", "GitHub OAuth token"),
    (r"ghs_[a-zA-Z0-9]{36}", "GitHub installation token"),
    (r"glpat-[a-zA-Z0-9\-_]{20,}", "GitLab access token"),

    # Chat platforms
    (r"xoxb-[0-9]{10,}-[a-zA-Z0-9]{20,}", "Slack bot token"),
    (r"xoxp-[0-9]{10,}-[a-zA-Z0-9]{20,}", "Slack user token"),
    (r"[MN][A-Za-z0-9]{23,}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,}", "Discord bot token"),

    # Cloud providers
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"(?i)aws[_-]?secret[_-]?access[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9/+=]{40}", "AWS secret key"),

    # Payment providers
    (r"sk_live_[a-zA-Z0-9]{20,}", "Stripe secret key"),
    (r"pk_live_[a-zA-Z0-9]{20,}", "Stripe publishable key"),
    (r"rk_live_[a-zA-Z0-9]{20,}", "Stripe restricted key"),

    # Email/messaging
    (r"SG\.[a-zA-Z0-9_-]{22}\.[a-zA-Z0-9_-]{43}", "SendGrid API key"),

    # Crypto/keys
    (r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----", "Private key"),

    # Connection strings (met credentials)
    (r"(?i)(?:postgres|mysql|mongodb|redis)://[^:]+:[^@]+@", "Database connection string"),

    # Bearer tokens in headers
    (r"(?i)(?:authorization|bearer)\s*[:=]\s*['\"]?Bearer\s+[a-zA-Z0-9_\-\.]{20,}", "Bearer token"),

    # Generieke patronen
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
