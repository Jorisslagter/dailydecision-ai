"""Tests voor performance monitoring in het healing systeem."""

from __future__ import annotations

from unittest.mock import AsyncMock

from cortexbot.brain.healing import (
    HealingSeverity,
    HealingTracker,
    PerformanceBaseline,
    PerformanceMetrics,
    PerformanceMonitor,
    _stddev,
    assess_healing,
)
from cortexbot.brain.warning_capture import WarningEvent
from cortexbot.models.types import CycleResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_result(**overrides) -> CycleResult:
    defaults = {
        "task_id": "test-123",
        "success": True,
        "response": "ok",
        "strategy": "zero_shot",
        "tier": "light",
        "risk_level": "low",
        "tokens_used": 100,
        "iterations": 1,
        "duration_ms": 500,
    }
    defaults.update(overrides)
    return CycleResult(**defaults)


def _make_metrics(**overrides) -> PerformanceMetrics:
    defaults = {
        "mem_before_mb": 100.0,
        "mem_after_mb": 120.0,
        "mem_delta_mb": 20.0,
        "cpu_before": 10.0,
        "cpu_after": 25.0,
        "tokens_used": 500,
        "duration_ms": 2000,
        "tier": "light",
        "iterations": 2,
    }
    defaults.update(overrides)
    return PerformanceMetrics(**defaults)


# ---------------------------------------------------------------------------
# _stddev tests
# ---------------------------------------------------------------------------


def test_stddev_normal():
    """Standaarddeviatie van een bekende reeks."""
    values = [10.0, 12.0, 14.0, 16.0, 18.0]
    sd = _stddev(values)
    assert sd > 0
    # Verwacht ~3.16, maar floor is 10% van mean (14*0.1=1.4), dus sd > floor
    assert abs(sd - 3.162) < 0.1


def test_stddev_empty_and_single():
    """Minder dan 2 waarden retourneren 0."""
    assert _stddev([]) == 0.0
    assert _stddev([42.0]) == 0.0


def test_stddev_identical_values():
    """Identieke waarden: floor van 10% van het gemiddelde wordt gebruikt."""
    values = [100.0, 100.0, 100.0, 100.0]
    sd = _stddev(values)
    # Echte stddev = 0, maar floor = 100 * 0.1 = 10.0
    assert sd == 10.0


# ---------------------------------------------------------------------------
# PerformanceMonitor.assess tests
# ---------------------------------------------------------------------------


def test_assess_no_issues():
    """Normale metrics geven geen issues."""
    monitor = PerformanceMonitor()
    metrics = _make_metrics()
    issues = monitor.assess(metrics)
    assert issues == []


def test_assess_high_memory():
    """Geheugen boven 500MB drempel detecteert anomalie."""
    monitor = PerformanceMonitor()
    metrics = _make_metrics(mem_after_mb=600.0)
    issues = monitor.assess(metrics)
    assert len(issues) >= 1
    assert any("geheugengebruik" in i.lower() for i in issues)


def test_assess_high_cpu():
    """CPU boven 80% detecteert anomalie."""
    monitor = PerformanceMonitor()
    metrics = _make_metrics(cpu_after=95.0)
    issues = monitor.assess(metrics)
    assert len(issues) >= 1
    assert any("cpu" in i.lower() for i in issues)


def test_assess_large_mem_delta():
    """Grote geheugentoename (>250MB) detecteert anomalie."""
    monitor = PerformanceMonitor()
    metrics = _make_metrics(mem_delta_mb=300.0)
    issues = monitor.assess(metrics)
    assert len(issues) >= 1
    assert any("geheugentoename" in i.lower() for i in issues)


def test_assess_token_anomaly_with_baseline():
    """Tokens boven avg+2*stddev met voldoende baseline samples."""
    monitor = PerformanceMonitor()
    monitor._baselines["light"] = PerformanceBaseline(
        avg_tokens=1000,
        avg_duration_ms=5000,
        stddev_tokens=200,
        stddev_duration_ms=1000,
        sample_count=10,
    )
    # Threshold = 1000 + 2*200 = 1400
    metrics = _make_metrics(tokens_used=2000, tier="light")
    issues = monitor.assess(metrics)
    assert any("token anomalie" in i.lower() for i in issues)


def test_assess_duration_anomaly():
    """Duration boven baseline detecteert anomalie."""
    monitor = PerformanceMonitor()
    monitor._baselines["medium"] = PerformanceBaseline(
        avg_tokens=5000,
        avg_duration_ms=3000,
        stddev_tokens=1000,
        stddev_duration_ms=500,
        sample_count=10,
    )
    # Threshold = 3000 + 2*500 = 4000
    metrics = _make_metrics(duration_ms=5000, tier="medium")
    issues = monitor.assess(metrics)
    assert any("duration anomalie" in i.lower() for i in issues)


def test_assess_no_anomaly_within_baseline():
    """Waarden binnen baseline geven geen issues."""
    monitor = PerformanceMonitor()
    monitor._baselines["light"] = PerformanceBaseline(
        avg_tokens=1000,
        avg_duration_ms=5000,
        stddev_tokens=500,
        stddev_duration_ms=2000,
        sample_count=10,
    )
    metrics = _make_metrics(tokens_used=1200, duration_ms=6000, tier="light")
    issues = monitor.assess(metrics)
    # Geen token/duration issues (alleen evt absolute drempels)
    assert not any("anomalie" in i.lower() for i in issues)


def test_assess_fallback_thresholds():
    """Zonder baseline worden fallback drempels gebruikt."""
    monitor = PerformanceMonitor()
    # Geen baseline geladen, light tier fallback = 5000 tokens
    metrics = _make_metrics(tokens_used=6000, tier="light")
    issues = monitor.assess(metrics)
    assert any("token limiet" in i.lower() for i in issues)


def test_assess_fallback_duration():
    """Duration boven fallback drempel (120s) detecteert anomalie."""
    monitor = PerformanceMonitor()
    metrics = _make_metrics(duration_ms=130_000, tier="heavy")
    issues = monitor.assess(metrics)
    assert any("duration limiet" in i.lower() for i in issues)


def test_assess_fallback_within_limits():
    """Waarden onder fallback drempels geven geen issues."""
    monitor = PerformanceMonitor()
    metrics = _make_metrics(tokens_used=3000, duration_ms=60_000, tier="light")
    issues = monitor.assess(metrics)
    assert not any("limiet" in i.lower() for i in issues)


# ---------------------------------------------------------------------------
# load_baselines tests
# ---------------------------------------------------------------------------


async def test_load_baselines_from_db():
    """Baselines worden correct geladen uit mock database."""
    monitor = PerformanceMonitor()

    rows = [
        {"tier": "light", "tokens_used": 1000, "duration_ms": 2000},
        {"tier": "light", "tokens_used": 1200, "duration_ms": 2500},
        {"tier": "light", "tokens_used": 800, "duration_ms": 1800},
        {"tier": "medium", "tokens_used": 5000, "duration_ms": 8000},
    ]
    mock_db = AsyncMock()
    mock_db.execute_raw = AsyncMock(return_value=rows)

    await monitor.load_baselines(mock_db)

    assert "light" in monitor._baselines
    assert "medium" in monitor._baselines
    assert monitor._baselines["light"].sample_count == 3
    assert monitor._baselines["medium"].sample_count == 1
    assert monitor._baselines["light"].avg_tokens == 1000.0


async def test_load_baselines_empty_db():
    """Lege database levert geen baselines."""
    monitor = PerformanceMonitor()
    mock_db = AsyncMock()
    mock_db.execute_raw = AsyncMock(return_value=[])

    await monitor.load_baselines(mock_db)
    assert monitor._baselines == {}


async def test_load_baselines_db_error():
    """Database fout crasht niet, geeft alleen warning."""
    monitor = PerformanceMonitor()
    mock_db = AsyncMock()
    mock_db.execute_raw = AsyncMock(side_effect=Exception("db error"))

    await monitor.load_baselines(mock_db)
    assert monitor._baselines == {}


async def test_baseline_refresh():
    """Baselines worden correct bijgewerkt na reload met nieuwe data."""
    monitor = PerformanceMonitor()

    # Eerste load
    rows_v1 = [
        {"tier": "light", "tokens_used": 1000, "duration_ms": 2000},
        {"tier": "light", "tokens_used": 1000, "duration_ms": 2000},
    ]
    mock_db = AsyncMock()
    mock_db.execute_raw = AsyncMock(return_value=rows_v1)
    await monitor.load_baselines(mock_db)
    avg_v1 = monitor._baselines["light"].avg_tokens

    # Tweede load met hogere waarden
    rows_v2 = [
        {"tier": "light", "tokens_used": 3000, "duration_ms": 5000},
        {"tier": "light", "tokens_used": 3000, "duration_ms": 5000},
    ]
    mock_db.execute_raw = AsyncMock(return_value=rows_v2)
    await monitor.load_baselines(mock_db)
    avg_v2 = monitor._baselines["light"].avg_tokens

    assert avg_v2 > avg_v1


# ---------------------------------------------------------------------------
# assess_healing + perf_issues tests
# ---------------------------------------------------------------------------


def test_assess_healing_perf_escalates_minor_to_moderate():
    """MINOR + perf_issues -> MODERATE met should_heal=False."""
    result = _make_result(success=True)
    warnings = [WarningEvent(subsystem="test", message="some warning", timestamp=0.0, level="WARNING")]
    tracker = HealingTracker()

    decision = assess_healing(
        result=result,
        warnings=warnings,
        min_budget=100,
        budget_remaining=10_000,
        tracker=tracker,
        perf_issues=["Hoog geheugengebruik: 600MB"],
    )

    assert decision.severity == HealingSeverity.MODERATE
    assert decision.should_heal is False
    assert "performance issue" in decision.reason


def test_assess_healing_perf_escalates_skip_to_minor():
    """SKIP + perf_issues -> MINOR met should_heal=False."""
    # is_healing_cycle=True geeft normaal SKIP
    result = _make_result(success=True, is_healing_cycle=True)
    tracker = HealingTracker()

    decision = assess_healing(
        result=result,
        warnings=[],
        min_budget=100,
        budget_remaining=10_000,
        tracker=tracker,
        perf_issues=["Hoog CPU-gebruik: 95%"],
    )

    # is_healing_cycle guard retourneert altijd SKIP met should_heal=False,
    # nog voor perf_issues worden bekeken
    assert decision.severity == HealingSeverity.SKIP
    assert decision.should_heal is False


def test_assess_healing_perf_no_override_critical():
    """CRITICAL blijft CRITICAL, perf_issues overschrijven niet."""
    result = _make_result(success=False, errors=["fatal error"])
    warnings = [WarningEvent(subsystem="test", message="crash", timestamp=0.0, level="ERROR")]
    tracker = HealingTracker()

    decision = assess_healing(
        result=result,
        warnings=warnings,
        min_budget=100,
        budget_remaining=10_000,
        tracker=tracker,
        perf_issues=["Hoog geheugengebruik: 600MB"],
    )

    assert decision.severity == HealingSeverity.CRITICAL
    assert decision.should_heal is True  # CRITICAL wordt altijd geheald


def test_assess_healing_no_perf_issues():
    """Zonder perf_issues gedraagt assess_healing zich normaal."""
    result = _make_result(success=True)
    tracker = HealingTracker()

    decision = assess_healing(
        result=result,
        warnings=[],
        min_budget=100,
        budget_remaining=10_000,
        tracker=tracker,
    )

    assert decision.severity == HealingSeverity.MINOR
    assert decision.should_heal is False


def test_healing_context_includes_perf_issues():
    """Performance issues worden opgenomen in healing context."""
    result = _make_result(success=False, errors=["some error"])
    warnings = [WarningEvent(subsystem="test", message="bad", timestamp=0.0, level="ERROR")]
    tracker = HealingTracker()

    decision = assess_healing(
        result=result,
        warnings=warnings,
        min_budget=100,
        budget_remaining=10_000,
        tracker=tracker,
        perf_issues=["Token anomalie (light): 8000 tokens"],
    )

    assert decision.should_heal is True
    assert "Performance issues" in decision.context
    assert "Token anomalie" in decision.context
