"""Healing -- beslislogica voor self-healing subagent.

Bepaalt of een healing cycle gerechtvaardigd is op basis van
errors, warnings en severity. Inclusief backoff om oneindige
heal-loops te voorkomen.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import Counter
from dataclasses import dataclass
from enum import Enum


from cortexbot.brain.warning_capture import WarningEvent
from cortexbot.models.types import CycleResult


class HealingSeverity(str, Enum):
    SKIP = "skip"
    MINOR = "minor"
    MODERATE = "moderate"
    CRITICAL = "critical"


@dataclass
class HealingDecision:
    severity: HealingSeverity
    should_heal: bool
    reason: str
    context: str = ""  # Gesanitized context voor de healer


# Patronen die gemaskeerd worden in healing context
_SENSITIVE_RE = re.compile(
    r"(api[_-]?key|token|password|secret|authorization|credential|private[_-]?key)"
    r"\s*[=:]\s*\S+",
    re.IGNORECASE,
)

# Variabele delen uit log-berichten strippen voor deduplicatie
_VARIABLE_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})|"  # timestamps
    r"([0-9a-f]{8,})|"  # hex IDs
    r"(\d+\.\d+)|"  # floats
    r"(\d{4,})"  # grote getallen
)

# Max healing pogingen per task fingerprint (backoff)
_MAX_HEAL_ATTEMPTS = 2
_BACKOFF_WINDOW_SECONDS = 300  # 5 minuten


def _sanitize(text: str) -> str:
    """Maskeer gevoelige waarden."""
    return _SENSITIVE_RE.sub(
        lambda m: m.group().split("=")[0].split(":")[0] + "=***REDACTED***",
        text,
    )


def _warning_hash(message: str) -> str:
    """Hash een warning bericht zonder variabele delen (voor deduplicatie)."""
    normalized = _VARIABLE_RE.sub("_", message)
    return hashlib.md5(normalized.encode()).hexdigest()[:8]


class HealingTracker:
    """Houdt healing pogingen bij om backoff af te dwingen."""

    def __init__(self) -> None:
        # fingerprint -> list of timestamps
        self._attempts: dict[str, list[float]] = {}

    def can_heal(self, fingerprint: str) -> bool:
        """Check of healing toegestaan is (niet te vaak voor dezelfde fout)."""
        now = time.monotonic()
        attempts = self._attempts.get(fingerprint, [])
        # Filter op window
        recent = [t for t in attempts if now - t < _BACKOFF_WINDOW_SECONDS]
        self._attempts[fingerprint] = recent
        return len(recent) < _MAX_HEAL_ATTEMPTS

    def record_attempt(self, fingerprint: str) -> None:
        """Registreer een healing poging."""
        attempts = self._attempts.setdefault(fingerprint, [])
        attempts.append(time.monotonic())


def assess_healing(
    result: CycleResult,
    warnings: list[WarningEvent],
    min_budget: int,
    budget_remaining: int,
    tracker: HealingTracker,
) -> HealingDecision:
    """Bepaal of healing nodig en verantwoord is.

    Returns een HealingDecision met severity en of healing getriggerd moet worden.
    """
    # Absolute guards
    if result.is_healing_cycle:
        return HealingDecision(
            severity=HealingSeverity.SKIP,
            should_heal=False,
            reason="is_healing_cycle flag -- loop preventie",
        )

    if budget_remaining < min_budget:
        return HealingDecision(
            severity=HealingSeverity.SKIP,
            should_heal=False,
            reason=f"onvoldoende budget ({budget_remaining} < {min_budget})",
        )

    # Categoriseer warnings
    error_warnings = [w for w in warnings if w.level == "ERROR"]
    warn_warnings = [w for w in warnings if w.level == "WARNING"]

    # Tel herhaalde patronen
    warning_hashes = Counter(_warning_hash(w.message) for w in warn_warnings)
    repeated_patterns = sum(1 for count in warning_hashes.values() if count >= 3)

    # Bepaal severity
    if not result.success and (result.errors or error_warnings):
        severity = HealingSeverity.CRITICAL
        reason = f"taak mislukt met {len(result.errors)} errors, {len(error_warnings)} ERROR logs"
    elif not result.success:
        severity = HealingSeverity.MODERATE
        reason = "taak mislukt zonder expliciete errors"
    elif result.success and error_warnings:
        severity = HealingSeverity.MODERATE
        reason = f"taak geslaagd maar {len(error_warnings)} ERROR-level log(s)"
    elif result.success and repeated_patterns > 0:
        severity = HealingSeverity.MODERATE
        reason = f"taak geslaagd maar {repeated_patterns} herhaald warning patroon(en)"
    elif len(warn_warnings) <= 2 and not result.errors:
        severity = HealingSeverity.MINOR
        reason = f"{len(warn_warnings)} warning(s) -- alleen loggen"
    else:
        severity = HealingSeverity.MINOR
        reason = "geen significante problemen"

    # Alleen healen bij MODERATE of CRITICAL
    should_heal = severity in (HealingSeverity.MODERATE, HealingSeverity.CRITICAL)

    if not should_heal:
        return HealingDecision(
            severity=severity,
            should_heal=False,
            reason=reason,
        )

    # Backoff check
    fingerprint = _build_fingerprint(result, warnings)
    if not tracker.can_heal(fingerprint):
        return HealingDecision(
            severity=severity,
            should_heal=False,
            reason=f"backoff actief voor fingerprint {fingerprint[:8]}",
        )

    # Bouw context voor de healer (gesanitized)
    context = _build_healing_context(result, warnings)

    tracker.record_attempt(fingerprint)

    return HealingDecision(
        severity=severity,
        should_heal=True,
        reason=reason,
        context=context,
    )


def _build_fingerprint(result: CycleResult, warnings: list[WarningEvent]) -> str:
    """Bouw een fingerprint voor deduplicatie van healing triggers."""
    parts = []
    for err in result.errors[:3]:
        parts.append(_warning_hash(err))
    for w in warnings[:5]:
        parts.append(_warning_hash(w.message))
    combined = ":".join(sorted(parts))
    return hashlib.md5(combined.encode()).hexdigest()[:12]


def _build_healing_context(result: CycleResult, warnings: list[WarningEvent]) -> str:
    """Bouw een gesanitized context string voor de healer."""
    lines = []
    lines.append(f"Taak ID: {result.task_id}")
    lines.append(f"Success: {result.success}")
    lines.append(f"Iteraties: {result.iterations}")

    if result.errors:
        lines.append("\nErrors:")
        for err in result.errors[:5]:
            lines.append(f"  - {_sanitize(err[:200])}")

    if warnings:
        lines.append("\nWarnings:")
        for w in warnings[:10]:
            lines.append(f"  - [{w.level}] {w.subsystem}: {_sanitize(w.message[:200])}")

    return "\n".join(lines)
