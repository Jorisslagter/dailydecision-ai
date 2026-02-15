"""Discovery detector -- detecteert zoek/verken taken voor background routing."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Hoge confidence patronen: expliciete discovery-structuren
_HIGH_CONFIDENCE_PATTERNS = [
    re.compile(r"doorzoek\s+\S+", re.IGNORECASE),
    re.compile(r"zoek\s+.*?\s+in\s+.*(code|bestanden|src|map|folder)", re.IGNORECASE),
    re.compile(r"vind\s+(alle\s+)?.*?(functies|bestanden|classes|imports|variabelen)", re.IGNORECASE),
    re.compile(r"toon\s+alle?\s+.*?\s+in\b", re.IGNORECASE),
    re.compile(r"welke\s+(bestanden|functies|classes|modules)\s+", re.IGNORECASE),
    re.compile(r"overzicht\s+van\s+", re.IGNORECASE),
    re.compile(r"list\s+all\s+", re.IGNORECASE),
    re.compile(r"grep\s+.*?\s+(in|naar)\s+", re.IGNORECASE),
]

# Zoek-werkwoorden en target-woorden voor medium confidence (combinatie vereist)
_SEARCH_VERBS = {"zoek", "vind", "doorzoek", "toon", "laat zien", "geef", "lijst"}
_TARGET_WORDS = {
    "functies", "bestanden", "files", "classes", "imports", "variabelen",
    "modules", "endpoints", "routes", "async", "tests", "errors",
    "dependencies", "patronen", "patterns",
}

# Exclude patronen: als deze voorkomen is het GEEN pure discovery task
_EXCLUDE_PATTERNS = [
    re.compile(r"\b(fix|repareer|herstel|fout|bug|error)\b", re.IGNORECASE),
    re.compile(r"\b(schrijf|maak|bouw|implementeer|refactor)\b", re.IGNORECASE),
    re.compile(r"\b(wijzig|verander|update|pas aan)\b", re.IGNORECASE),
    re.compile(r"\b(test|tdd)\b", re.IGNORECASE),
]


@dataclass
class DiscoveryResult:
    """Resultaat van discovery detectie."""

    is_discovery: bool
    confidence: float  # 0.0 - 1.0


def detect(description: str) -> DiscoveryResult:
    """Detecteer of een taakbeschrijving een discovery/zoek task is.

    Returns DiscoveryResult met is_discovery en confidence score.
    """
    if not description or len(description) < 5:
        return DiscoveryResult(is_discovery=False, confidence=0.0)

    desc = description.strip()

    # Check exclude patronen: als de taak implementatie-gerelateerd is, geen discovery
    for pattern in _EXCLUDE_PATTERNS:
        if pattern.search(desc):
            return DiscoveryResult(is_discovery=False, confidence=0.1)

    # Check hoge confidence patronen
    for pattern in _HIGH_CONFIDENCE_PATTERNS:
        if pattern.search(desc):
            return DiscoveryResult(is_discovery=True, confidence=0.9)

    # Check medium confidence: zoek-werkwoord + target-woord combinatie
    desc_lower = desc.lower()
    has_verb = any(verb in desc_lower for verb in _SEARCH_VERBS)
    has_target = any(target in desc_lower for target in _TARGET_WORDS)

    if has_verb and has_target:
        return DiscoveryResult(is_discovery=True, confidence=0.7)

    # Alleen werkwoord zonder target: lage confidence
    if has_verb:
        return DiscoveryResult(is_discovery=False, confidence=0.3)

    return DiscoveryResult(is_discovery=False, confidence=0.0)
