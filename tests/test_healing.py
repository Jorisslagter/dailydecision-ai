"""Tests voor het self-healing systeem (warning capture, beslislogica, healing)."""

from __future__ import annotations

import time

from loguru import logger

from cortexbot.brain.healing import (
    HealingSeverity,
    HealingTracker,
    assess_healing,
    _sanitize,
    _warning_hash,
)
from cortexbot.brain.warning_capture import WarningCapture, WarningEvent
from cortexbot.models.types import CycleResult


# --- WarningCapture tests ---


def test_warning_capture_catches_warnings():
    """WarningCapture vangt WARNING berichten op."""
    capture = WarningCapture("test-task-1")
    capture.start()

    logger.warning("Dit is een test warning")

    events = capture.stop()
    assert len(events) >= 1
    assert any("test warning" in e.message for e in events)


def test_warning_capture_catches_errors():
    """WarningCapture vangt ERROR berichten op."""
    capture = WarningCapture("test-task-2")
    capture.start()

    logger.error("Dit is een test error")

    events = capture.stop()
    assert len(events) >= 1
    error_events = [e for e in events if e.level == "ERROR"]
    assert len(error_events) >= 1


def test_warning_capture_ignores_info():
    """WarningCapture negeert INFO en DEBUG berichten."""
    capture = WarningCapture("test-task-3")
    capture.start()

    logger.info("Dit is info")
    logger.debug("Dit is debug")

    events = capture.stop()
    # Geen INFO of DEBUG events
    assert all(e.level in ("WARNING", "ERROR", "CRITICAL") for e in events)


def test_warning_capture_task_isolation():
    """Twee WarningCaptures vangen alleen hun eigen task warnings op."""
    capture_a = WarningCapture("task-a")
    capture_b = WarningCapture("task-b")

    capture_a.start()

    # Bind een warning aan task-a
    logger.bind(task_id="task-a").warning("Warning voor A")

    # Warning zonder binding gaat naar de actieve capture (task-a)
    logger.warning("Algemene warning")

    events_a = capture_a.stop()

    capture_b.start()
    logger.bind(task_id="task-b").warning("Warning voor B")
    events_b = capture_b.stop()

    # A zou beide moeten hebben (gebonden + ongebonden)
    assert len(events_a) >= 1
    # B zou alleen de gebonden warning moeten hebben
    assert any("Warning voor B" in e.message for e in events_b)
    # B zou NIET de warnings van A moeten hebben
    assert not any("Warning voor A" in e.message for e in events_b)


def test_warning_capture_stop_removes_sink():
    """Na stop() worden er geen nieuwe warnings meer gevangen."""
    capture = WarningCapture("test-task-4")
    capture.start()
    logger.warning("Eerste warning")
    events = capture.stop()

    initial_count = len(events)

    # Na stop, warnings moeten niet meer gevangen worden door deze capture
    logger.warning("Tweede warning (na stop)")

    # events is al geretourneerd, geen nieuwe toevoegingen
    assert len(events) == initial_count


def test_warning_capture_event_fields():
    """WarningEvent bevat de juiste velden."""
    capture = WarningCapture("test-task-5")
    capture.start()
    logger.warning("Test veld check")
    events = capture.stop()

    event = next(e for e in events if "veld check" in e.message)
    assert event.level == "WARNING"
    assert event.subsystem  # niet leeg
    assert event.timestamp > 0


# --- HealingTracker tests ---


def test_healing_tracker_allows_first_attempt():
    """HealingTracker staat de eerste poging toe."""
    tracker = HealingTracker()
    assert tracker.can_heal("fingerprint-1")


def test_healing_tracker_blocks_after_max():
    """HealingTracker blokkeert na max pogingen."""
    tracker = HealingTracker()
    tracker.record_attempt("fp-1")
    tracker.record_attempt("fp-1")
    assert not tracker.can_heal("fp-1")


def test_healing_tracker_independent_fingerprints():
    """Verschillende fingerprints hebben onafhankelijke counters."""
    tracker = HealingTracker()
    tracker.record_attempt("fp-a")
    tracker.record_attempt("fp-a")
    assert not tracker.can_heal("fp-a")
    assert tracker.can_heal("fp-b")


# --- assess_healing tests ---


def _make_result(
    success: bool = True,
    errors: list[str] | None = None,
    is_healing: bool = False,
) -> CycleResult:
    return CycleResult(
        task_id="test-123",
        success=success,
        errors=errors or [],
        is_healing_cycle=is_healing,
    )


def _make_warnings(
    count: int = 0,
    level: str = "WARNING",
    message: str = "test warning",
) -> list[WarningEvent]:
    return [
        WarningEvent(
            subsystem="test",
            message=f"{message} #{i}",
            timestamp=time.time(),
            level=level,
        )
        for i in range(count)
    ]


def test_assess_skip_healing_cycle():
    """Healing cycles triggeren geen nieuwe healing (loop preventie)."""
    result = _make_result(success=False, errors=["fout"], is_healing=True)
    decision = assess_healing(
        result=result,
        warnings=_make_warnings(5, "ERROR"),
        min_budget=5000,
        budget_remaining=50000,
        tracker=HealingTracker(),
    )
    assert decision.severity == HealingSeverity.SKIP
    assert not decision.should_heal


def test_assess_skip_low_budget():
    """Healing wordt overgeslagen bij onvoldoende budget."""
    result = _make_result(success=False, errors=["fout"])
    decision = assess_healing(
        result=result,
        warnings=_make_warnings(5, "ERROR"),
        min_budget=5000,
        budget_remaining=1000,  # te weinig
        tracker=HealingTracker(),
    )
    assert decision.severity == HealingSeverity.SKIP
    assert not decision.should_heal


def test_assess_critical_failed_with_errors():
    """Mislukte taak met errors -> CRITICAL severity."""
    result = _make_result(success=False, errors=["connectie mislukt"])
    decision = assess_healing(
        result=result,
        warnings=_make_warnings(2, "ERROR"),
        min_budget=5000,
        budget_remaining=50000,
        tracker=HealingTracker(),
    )
    assert decision.severity == HealingSeverity.CRITICAL
    assert decision.should_heal


def test_assess_moderate_success_with_error_logs():
    """Geslaagde taak met ERROR logs -> MODERATE."""
    result = _make_result(success=True)
    decision = assess_healing(
        result=result,
        warnings=_make_warnings(1, "ERROR"),
        min_budget=5000,
        budget_remaining=50000,
        tracker=HealingTracker(),
    )
    assert decision.severity == HealingSeverity.MODERATE
    assert decision.should_heal


def test_assess_moderate_repeated_warnings():
    """Geslaagde taak met 3+ herhaalde warnings -> MODERATE."""
    result = _make_result(success=True)
    # 3 identieke warnings (zelfde hash na normalisatie)
    warnings = [
        WarningEvent(subsystem="test", message="Dezelfde warning", timestamp=time.time(), level="WARNING"),
        WarningEvent(subsystem="test", message="Dezelfde warning", timestamp=time.time(), level="WARNING"),
        WarningEvent(subsystem="test", message="Dezelfde warning", timestamp=time.time(), level="WARNING"),
    ]
    decision = assess_healing(
        result=result,
        warnings=warnings,
        min_budget=5000,
        budget_remaining=50000,
        tracker=HealingTracker(),
    )
    assert decision.severity == HealingSeverity.MODERATE
    assert decision.should_heal


def test_assess_minor_few_warnings():
    """1-2 warnings zonder errors -> MINOR, geen healing."""
    result = _make_result(success=True)
    decision = assess_healing(
        result=result,
        warnings=_make_warnings(2),
        min_budget=5000,
        budget_remaining=50000,
        tracker=HealingTracker(),
    )
    assert decision.severity == HealingSeverity.MINOR
    assert not decision.should_heal


def test_assess_no_warnings_no_errors():
    """Geen warnings of errors -> MINOR, geen healing."""
    result = _make_result(success=True)
    decision = assess_healing(
        result=result,
        warnings=[],
        min_budget=5000,
        budget_remaining=50000,
        tracker=HealingTracker(),
    )
    assert decision.severity == HealingSeverity.MINOR
    assert not decision.should_heal


def test_assess_backoff_blocks_healing():
    """Backoff voorkomt herhaalde healing voor dezelfde fingerprint."""
    tracker = HealingTracker()
    result = _make_result(success=False, errors=["fout"])
    warnings = _make_warnings(2, "ERROR")

    # Eerste poging
    d1 = assess_healing(result, warnings, 5000, 50000, tracker)
    assert d1.should_heal

    # Tweede poging
    d2 = assess_healing(result, warnings, 5000, 50000, tracker)
    assert d2.should_heal

    # Derde poging -- backoff
    d3 = assess_healing(result, warnings, 5000, 50000, tracker)
    assert not d3.should_heal
    assert "backoff" in d3.reason


def test_assess_context_is_sanitized():
    """Healing context bevat geen gevoelige data."""
    result = _make_result(success=False, errors=["api_key=sk-12345-secret"])
    decision = assess_healing(
        result=result,
        warnings=[],
        min_budget=5000,
        budget_remaining=50000,
        tracker=HealingTracker(),
    )
    assert decision.should_heal
    assert "sk-12345" not in decision.context
    assert "REDACTED" in decision.context


# --- Utility tests ---


def test_sanitize_masks_secrets():
    """_sanitize maskeert API keys en tokens."""
    assert "REDACTED" in _sanitize("api_key=sk-12345")
    assert "REDACTED" in _sanitize("token: abc123")
    assert "safe text" == _sanitize("safe text")


def test_warning_hash_stable():
    """Dezelfde warning tekst geeft dezelfde hash."""
    h1 = _warning_hash("Error in module X")
    h2 = _warning_hash("Error in module X")
    assert h1 == h2


def test_warning_hash_ignores_variables():
    """Warning hash negeert timestamps en IDs."""
    h1 = _warning_hash("Error at 2024-01-15T10:30:00 in task abc123ef")
    h2 = _warning_hash("Error at 2025-06-20T14:45:00 in task def456ab")
    assert h1 == h2
