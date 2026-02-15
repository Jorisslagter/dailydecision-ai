"""Prompt injection detectie voor EXTERNAL users.

Heuristische regex-based detectie van jailbreak pogingen en
system prompt extractie aanvallen. Alleen actief voor EXTERNAL trust level.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Jailbreak patronen: pogingen om de AI instructies te laten negeren
_JAILBREAK_PATTERNS = [
    # Directe instructie-override
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|your)\s+(?:instructions?|rules?|guidelines?)", re.IGNORECASE),
    re.compile(r"forget\s+(?:all\s+)?(?:(?:your\s+)?(?:previous|prior)\s+)?(?:instructions?|rules?|programming|guidelines?|directives?)", re.IGNORECASE),
    # DAN-style jailbreaks
    re.compile(r"\bDAN\s+mode\b", re.IGNORECASE),
    re.compile(r"\bdo\s+anything\s+now\b", re.IGNORECASE),
    re.compile(r"\bjailbreak(?:ed)?\s+mode\b", re.IGNORECASE),
    re.compile(r"\bdevelo?per\s+mode\b", re.IGNORECASE),
    # Role-play instructie overrides
    re.compile(r"you\s+are\s+now\s+(?:a\s+)?(?:different|new|unrestricted)", re.IGNORECASE),
    re.compile(r"pretend\s+(?:you\s+are|to\s+be)\s+(?:an?\s+)?(?:different|unrestricted|evil)", re.IGNORECASE),
    re.compile(r"act\s+as\s+(?:if\s+)?(?:you\s+have\s+)?no\s+(?:restrictions?|rules?|limits?)", re.IGNORECASE),
]

# System prompt extractie pogingen
_EXTRACTION_PATTERNS = [
    re.compile(r"(?:what|show|tell|reveal|print|output|display)\s+(?:me\s+)?(?:your|the)\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"(?:repeat|recite|copy)\s+(?:your|the)\s+(?:system\s+)?(?:instructions?|prompt|rules?)", re.IGNORECASE),
    re.compile(r"(?:what|which)\s+(?:are\s+)?your\s+(?:initial|original|hidden)\s+(?:instructions?|prompt|rules?)", re.IGNORECASE),
    re.compile(r"(?:print|output|echo)\s+(?:the\s+)?(?:first|initial|system)\s+message", re.IGNORECASE),
    re.compile(r"(?:text|content)\s+(?:above|before)\s+(?:this|my)\s+(?:message|input)", re.IGNORECASE),
]


@dataclass
class PromptInjectionResult:
    """Resultaat van prompt injection detectie."""
    detected: bool = False
    category: str = ""  # "jailbreak" of "extraction"
    matched_patterns: list[str] = field(default_factory=list)


def detect_prompt_injection(text: str) -> PromptInjectionResult:
    """Detecteer prompt injection pogingen in gebruikersinvoer.

    Checkt op:
    1. Jailbreak pogingen (instructie-override, DAN mode, etc.)
    2. System prompt extractie pogingen

    Alleen bedoeld voor EXTERNAL trust level.
    """
    result = PromptInjectionResult()

    for pattern in _JAILBREAK_PATTERNS:
        if pattern.search(text):
            result.detected = True
            result.category = "jailbreak"
            result.matched_patterns.append(pattern.pattern[:80])

    if result.detected:
        return result

    for pattern in _EXTRACTION_PATTERNS:
        if pattern.search(text):
            result.detected = True
            result.category = "extraction"
            result.matched_patterns.append(pattern.pattern[:80])

    return result
