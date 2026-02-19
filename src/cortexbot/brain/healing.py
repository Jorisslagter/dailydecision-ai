"""Healing -- beslislogica voor self-healing subagent.

Bepaalt of een healing cycle gerechtvaardigd is op basis van
errors, warnings en severity. Inclusief backoff om oneindige
heal-loops te voorkomen.

Performance monitoring: samplet CPU/RAM voor en na elke task,
vergelijkt token/duration met rolling baselines per tier, en
rapporteert anomalieen die meewegen in de healing decision.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from cortexbot.store.database import Database

from cortexbot.brain.warning_capture import WarningEvent
from cortexbot.models.types import CycleResult


# ---------------------------------------------------------------------------
# Performance monitoring
# ---------------------------------------------------------------------------


def sample_resources() -> dict[str, float]:
    """Lichtgewicht psutil wrapper: retourneert proc_cpu en proc_mem_mb."""
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        mem = proc.memory_info().rss / (1024 * 1024)
        cpu = proc.cpu_percent(interval=None)
        return {"proc_cpu": cpu, "proc_mem_mb": round(mem, 1)}
    except Exception:
        return {"proc_cpu": 0.0, "proc_mem_mb": 0.0}


def _stddev(values: list[float]) -> float:
    """Bereken standaarddeviatie met minimum floor van 10% van het gemiddelde."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    sd = math.sqrt(variance)
    # Minimum floor: 10% van het gemiddelde voorkomt dat bijna-identieke waarden
    # elke kleine afwijking als anomalie markeren
    floor = abs(mean) * 0.1
    return max(sd, floor)


@dataclass
class PerformanceMetrics:
    """Gemeten performance van een enkele cycle."""

    mem_before_mb: float = 0.0
    mem_after_mb: float = 0.0
    mem_delta_mb: float = 0.0
    cpu_before: float = 0.0
    cpu_after: float = 0.0
    tokens_used: int = 0
    duration_ms: int = 0
    tier: str = ""
    iterations: int = 0


@dataclass
class PerformanceBaseline:
    """Rolling baseline voor een model tier."""

    avg_tokens: float = 0.0
    avg_duration_ms: float = 0.0
    stddev_tokens: float = 0.0
    stddev_duration_ms: float = 0.0
    sample_count: int = 0


# Statische fallback-drempels per tier (als er <5 cycles zijn)
_FALLBACK_THRESHOLDS: dict[str, dict[str, float]] = {
    "light": {"max_tokens": 5_000, "max_duration_ms": 120_000},
    "medium": {"max_tokens": 30_000, "max_duration_ms": 120_000},
    "heavy": {"max_tokens": 100_000, "max_duration_ms": 120_000},
}

# Absolute drempels
_MAX_MEM_MB = 500.0
_MAX_CPU_PCT = 80.0
_MIN_BASELINE_SAMPLES = 5


class PerformanceMonitor:
    """Detecteert performance-anomalieen op basis van baselines en absolute drempels."""

    def __init__(self) -> None:
        self._baselines: dict[str, PerformanceBaseline] = {}

    async def load_baselines(self, db: "Database") -> None:
        """Laad rolling averages per tier uit de laatste 50 cycles."""
        try:
            rows = await db.execute_raw(
                "SELECT tier, tokens_used, duration_ms FROM cycles "
                "ORDER BY started_at DESC LIMIT 50"
            )
            if not rows:
                return

            per_tier: dict[str, dict[str, list[float]]] = {}
            for row in rows:
                tier = row["tier"] or "unknown"
                if tier not in per_tier:
                    per_tier[tier] = {"tokens": [], "duration": []}
                tokens = row["tokens_used"] or 0
                duration = row["duration_ms"] or 0
                if tokens > 0:
                    per_tier[tier]["tokens"].append(float(tokens))
                if duration > 0:
                    per_tier[tier]["duration"].append(float(duration))

            for tier, data in per_tier.items():
                tokens_list = data["tokens"]
                duration_list = data["duration"]
                count = len(tokens_list)
                if count == 0:
                    continue
                self._baselines[tier] = PerformanceBaseline(
                    avg_tokens=sum(tokens_list) / count,
                    avg_duration_ms=sum(duration_list) / len(duration_list) if duration_list else 0,
                    stddev_tokens=_stddev(tokens_list),
                    stddev_duration_ms=_stddev(duration_list) if len(duration_list) >= 2 else 0,
                    sample_count=count,
                )
            logger.debug("Performance baselines geladen: {}", {t: b.sample_count for t, b in self._baselines.items()})
        except Exception as e:
            logger.warning("Performance baselines laden mislukt: {}", e)

    def assess(self, metrics: PerformanceMetrics) -> list[str]:
        """Retourneer lijst anomalie-beschrijvingen (leeg = geen issues)."""
        issues: list[str] = []

        # Absolute drempels
        if metrics.mem_after_mb > _MAX_MEM_MB:
            issues.append(f"Hoog geheugengebruik: {metrics.mem_after_mb:.0f}MB (drempel: {_MAX_MEM_MB:.0f}MB)")
        if metrics.mem_delta_mb > _MAX_MEM_MB * 0.5:
            issues.append(f"Grote geheugentoename: +{metrics.mem_delta_mb:.0f}MB tijdens cycle")
        if metrics.cpu_after > _MAX_CPU_PCT:
            issues.append(f"Hoog CPU-gebruik: {metrics.cpu_after:.0f}% (drempel: {_MAX_CPU_PCT:.0f}%)")

        # Baseline-gebaseerde anomalieen
        tier = metrics.tier or "unknown"
        baseline = self._baselines.get(tier)

        if baseline and baseline.sample_count >= _MIN_BASELINE_SAMPLES:
            # Token anomalie: avg + 2*stddev
            token_threshold = baseline.avg_tokens + 2 * baseline.stddev_tokens
            if metrics.tokens_used > token_threshold and token_threshold > 0:
                issues.append(
                    f"Token anomalie ({tier}): {metrics.tokens_used} tokens "
                    f"(baseline: {baseline.avg_tokens:.0f} +/- {baseline.stddev_tokens:.0f})"
                )

            # Duration anomalie
            duration_threshold = baseline.avg_duration_ms + 2 * baseline.stddev_duration_ms
            if metrics.duration_ms > duration_threshold and duration_threshold > 0:
                issues.append(
                    f"Duration anomalie ({tier}): {metrics.duration_ms}ms "
                    f"(baseline: {baseline.avg_duration_ms:.0f} +/- {baseline.stddev_duration_ms:.0f}ms)"
                )
        else:
            # Fallback statische drempels
            fallback = _FALLBACK_THRESHOLDS.get(tier, _FALLBACK_THRESHOLDS["heavy"])
            if metrics.tokens_used > fallback["max_tokens"]:
                issues.append(
                    f"Token limiet ({tier}): {metrics.tokens_used} tokens "
                    f"(fallback drempel: {fallback['max_tokens']:.0f})"
                )
            if metrics.duration_ms > fallback["max_duration_ms"]:
                issues.append(
                    f"Duration limiet ({tier}): {metrics.duration_ms}ms "
                    f"(fallback drempel: {fallback['max_duration_ms']:.0f}ms)"
                )

        return issues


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
    perf_issues: list[str] | None = None,
    recent_system_errors: list[dict] | None = None,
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

    # Stalls: altijd loggen maar niet healen -- de healer kan skill/prompt fouten
    # niet fixen, dat is werk voor de cerebellum reflectie.
    stall_errors = [e for e in result.errors if e.startswith("stall:")]
    if stall_errors:
        return HealingDecision(
            severity=HealingSeverity.MODERATE,
            should_heal=False,
            reason=f"stall gedetecteerd ({stall_errors[0][:80]}) -- cerebellum reflectie volstaat",
        )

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
    elif result.success and warn_warnings:
        rep = f", {repeated_patterns} herhaald patroon" if repeated_patterns else ""
        severity = HealingSeverity.MODERATE
        reason = f"taak geslaagd maar {len(warn_warnings)} warning(s){rep}"
    else:
        severity = HealingSeverity.MINOR
        reason = "geen significante problemen"

    # Performance issues verhogen severity maar zetten should_heal=False
    # (een sub-agent kan RAM/CPU niet fixen)
    perf_escalated = False
    if perf_issues and severity not in (HealingSeverity.MODERATE, HealingSeverity.CRITICAL):
        if severity == HealingSeverity.SKIP:
            severity = HealingSeverity.MINOR
            perf_escalated = True
        elif severity == HealingSeverity.MINOR:
            severity = HealingSeverity.MODERATE
            perf_escalated = True
        reason = f"{reason} + {len(perf_issues)} performance issue(s)"

    # Onopgeloste system errors (ErrorCapture) bumpen naar minimaal MODERATE
    if recent_system_errors and severity == HealingSeverity.MINOR:
        severity = HealingSeverity.MODERATE
        reason = f"{reason} + {len(recent_system_errors)} onopgeloste system error(s)"

    # Alleen healen bij MODERATE of CRITICAL
    should_heal = severity in (HealingSeverity.MODERATE, HealingSeverity.CRITICAL)

    # Performance-geescaleerde severity mag niet healen
    if perf_escalated:
        should_heal = False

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
    context = _build_healing_context(result, warnings, perf_issues, recent_system_errors)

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


def _build_healing_context(
    result: CycleResult,
    warnings: list[WarningEvent],
    perf_issues: list[str] | None = None,
    recent_system_errors: list[dict] | None = None,
) -> str:
    """Bouw een gesanitized context string voor de healer."""
    lines = []
    lines.append(f"Taak ID: {result.task_id}")
    lines.append(f"Success: {result.success}")
    lines.append(f"Iteraties: {result.iterations}")

    if result.step_failure_context:
        lines.append("\n## Op welke stap ging het mis")
        lines.append(result.step_failure_context)

    if result.errors:
        lines.append("\nErrors:")
        for err in result.errors[:5]:
            lines.append(f"  - {_sanitize(err[:200])}")

    if warnings:
        lines.append("\nWarnings:")
        for w in warnings[:10]:
            lines.append(f"  - [{w.level}] {w.subsystem}: {_sanitize(w.message[:200])}")

    if perf_issues:
        lines.append("\nPerformance issues:")
        for issue in perf_issues[:5]:
            lines.append(f"  - {issue}")

    if recent_system_errors:
        lines.append("\nOnopgeloste system errors (error_log):")
        for e in recent_system_errors[:3]:
            lines.append(
                f"  - [{e.get('subsystem', '?')}] {e.get('error_type', '?')}: "
                f"{_sanitize(e.get('message', '')[:150])} "
                f"(x{e.get('occurrence_count', 1)})"
            )

    return "\n".join(lines)
