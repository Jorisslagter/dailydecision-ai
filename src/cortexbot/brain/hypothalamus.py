"""Hypothalamus -- Purpose Driver systeem voor proactief gedrag.

Evalueert purposes (YAML-bestanden) via puur rule-based conditions.
Kost 0 tokens -- alleen bij match wordt een Task door de Cortex pipeline gestuurd.
"""

from __future__ import annotations

import asyncio
import re
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Awaitable

import yaml
from loguru import logger
from pydantic import BaseModel, field_validator

from cortexbot.store.database import Database


# --- Enums & Models ---


class PurposeStatus(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


class ConditionType(str, Enum):
    TIME_WINDOW = "time_window"
    DAY_OF_WEEK = "day_of_week"
    INTERVAL = "interval"
    FILE_EXISTS = "file_exists"
    CIRCADIAN_PHASE = "circadian_phase"


class PurposeCondition(BaseModel):
    type: ConditionType
    value: str


class NotifyTarget(BaseModel):
    target: str
    on: str = "always"  # always, success, failure


class Purpose(BaseModel):
    """Een purpose definitie, gevalideerd vanuit YAML."""

    id: str
    name: str
    description: str = ""
    prompt_template: str
    conditions: list[PurposeCondition] = []
    priority: int = 5
    max_daily_runs: int = 1
    max_tokens_per_run: int = 30_000
    cooldown_minutes: int = 60
    notify: list[NotifyTarget] = []
    status: PurposeStatus = PurposeStatus.ACTIVE
    prefetch: dict[str, Any] = {}
    prefetch_timeout: int = 60
    agent_id: str | None = None  # Optioneel: welke agent profile deze purpose uitvoert
    execution_timeout: int = 300  # Max seconden voor de volledige uitvoering (default 5 min)

    @field_validator("prompt_template")
    @classmethod
    def validate_prompt_length(cls, v: str) -> str:
        if len(v) > 2000:
            raise ValueError("prompt_template mag maximaal 2000 tekens zijn")
        return v

    @field_validator("notify", mode="before")
    @classmethod
    def parse_notify(cls, v: Any) -> list[dict]:
        """Accepteer zowel string targets als dict targets."""
        if not v:
            return []
        result = []
        for item in v:
            if isinstance(item, str):
                result.append({"target": item})
            elif isinstance(item, dict):
                result.append(item)
            else:
                result.append({"target": str(item)})
        return result


class PulseResult:
    """Resultaat van een purpose evaluatie."""

    def __init__(self, purpose_id: str, triggered: bool, reason: str = "") -> None:
        self.purpose_id = purpose_id
        self.triggered = triggered
        self.reason = reason


# --- Evaluator ---


class PurposeEvaluator:
    """Puur rule-based condition checker. Kost 0 LLM tokens."""

    def __init__(self, circadian: Any | None = None) -> None:
        self._circadian = circadian

    def evaluate(
        self,
        purpose: Purpose,
        state: dict[str, Any],
        now: datetime | None = None,
    ) -> PulseResult:
        """Evalueer alle conditions van een purpose.

        Args:
            purpose: De purpose om te evalueren.
            state: Runtime state uit de database (purpose_state rij).
            now: Optioneel tijdstip voor testbaarheid.

        Returns:
            PulseResult met triggered=True als alle conditions matchen.
        """
        now = now or datetime.now()

        # Quick exits
        if purpose.status != PurposeStatus.ACTIVE:
            return PulseResult(purpose.id, False, f"status={purpose.status.value}")

        if state.get("is_running", 0):
            return PulseResult(purpose.id, False, "al bezig")

        # Daily limit check
        runs_today = state.get("runs_today", 0)
        runs_today_date = state.get("runs_today_date", "")
        if runs_today_date == now.date().isoformat():
            if runs_today >= purpose.max_daily_runs:
                return PulseResult(purpose.id, False, f"daily limit ({runs_today}/{purpose.max_daily_runs})")
        # Anders is het een nieuwe dag -- runs_today telt niet mee

        # Cooldown check
        last_run = state.get("last_run_at")
        if last_run:
            try:
                last_run_dt = datetime.fromisoformat(last_run)
                cooldown_end = last_run_dt + timedelta(minutes=purpose.cooldown_minutes)
                if now < cooldown_end:
                    remaining = int((cooldown_end - now).total_seconds() / 60)
                    return PulseResult(purpose.id, False, f"cooldown ({remaining}m over)")
            except ValueError:
                pass

        # Check alle conditions
        for condition in purpose.conditions:
            match, reason = self._check_condition(condition, now)
            if not match:
                return PulseResult(purpose.id, False, reason)

        return PulseResult(purpose.id, True)

    def _check_condition(
        self, condition: PurposeCondition, now: datetime
    ) -> tuple[bool, str]:
        """Check een enkele condition. Returns (match, reason)."""
        if condition.type == ConditionType.TIME_WINDOW:
            return self._check_time_window(condition.value, now)
        elif condition.type == ConditionType.DAY_OF_WEEK:
            return self._check_day_of_week(condition.value, now)
        elif condition.type == ConditionType.INTERVAL:
            # Interval wordt afgehandeld via cooldown/last_run in evaluate()
            return True, ""
        elif condition.type == ConditionType.FILE_EXISTS:
            return self._check_file_exists(condition.value)
        elif condition.type == ConditionType.CIRCADIAN_PHASE:
            return self._check_circadian_phase(condition.value, now)
        return False, f"onbekend condition type: {condition.type}"

    @staticmethod
    def _check_time_window(value: str, now: datetime) -> tuple[bool, str]:
        """Check of huidige tijd binnen een window valt. Format: 'HH:MM-HH:MM'."""
        match = re.match(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})", value)
        if not match:
            return False, f"ongeldig time_window format: {value}"

        start_h, start_m, end_h, end_m = (int(g) for g in match.groups())
        current_minutes = now.hour * 60 + now.minute
        start_minutes = start_h * 60 + start_m
        end_minutes = end_h * 60 + end_m

        if start_minutes <= end_minutes:
            ok = start_minutes <= current_minutes < end_minutes
        else:
            # Over middernacht: bijv. 22:00-06:00
            ok = current_minutes >= start_minutes or current_minutes < end_minutes

        if not ok:
            return False, f"buiten time_window {value}"
        return True, ""

    @staticmethod
    def _check_day_of_week(value: str, now: datetime) -> tuple[bool, str]:
        """Check of huidige dag in de lijst staat. Format: 'mon,tue,wed,...'."""
        day_map = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
        allowed_days = [d.strip().lower() for d in value.split(",")]
        current_day = now.weekday()

        for day_name in allowed_days:
            if day_map.get(day_name) == current_day:
                return True, ""

        day_names = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        return False, f"niet op {day_names[current_day]} (alleen {value})"

    @staticmethod
    def _check_file_exists(path: str) -> tuple[bool, str]:
        """Check of een bestand bestaat."""
        if Path(path).exists():
            return True, ""
        return False, f"bestand niet gevonden: {path}"

    def _check_circadian_phase(self, value: str, now: datetime) -> tuple[bool, str]:
        """Check of huidige circadiane fase in de lijst van toegestane fases zit."""
        if not self._circadian:
            # Geen circadian systeem -> condition altijd True (backward compatible)
            return True, ""
        return self._circadian.check_phase_match(value, now)


# --- Hypothalamus ---


class Hypothalamus:
    """Pulse-based purpose driver. Evalueert purposes periodiek, triggert bij match."""

    def __init__(
        self,
        db: Database,
        settings: Any,
        on_trigger: Callable[[str, str, int, list[NotifyTarget], dict[str, Any], int, str | None, int], Awaitable[None]] | None = None,
        on_pulse: Callable[[int, list[dict[str, str]]], None] | None = None,
        known_connections: list[str] | None = None,
        error_capture: Any | None = None,
        circadian: Any | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._purposes: dict[str, Purpose] = {}
        self._evaluator = PurposeEvaluator(circadian=circadian)
        self._pulse_task: asyncio.Task | None = None
        self._on_trigger = on_trigger
        self._on_pulse = on_pulse
        self._known_connections = known_connections or []
        self._tokens_used_today = 0
        self._tokens_date = date.today().isoformat()
        self._error_capture = error_capture
        self._last_pulse_at: datetime | None = None
        self._pulse_count: int = 0

    @property
    def purposes(self) -> dict[str, Purpose]:
        return self._purposes

    async def initialize(self) -> None:
        """Laad purposes van disk en herstel state uit DB."""
        self._load_purposes_from_disk()
        await self._restore_state()
        logger.info(
            "Hypothalamus geinitialiseerd: {} purposes geladen",
            len(self._purposes),
        )

    def _load_purposes_from_disk(self) -> None:
        """Laad alle YAML bestanden uit de purposes directory."""
        purposes_dir = Path(self._settings.purposes_dir)
        if not purposes_dir.exists():
            purposes_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Purposes directory aangemaakt: {}", purposes_dir)
            return

        new_purposes: dict[str, Purpose] = {}
        for yaml_path in sorted(purposes_dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
                if not data or not isinstance(data, dict):
                    continue
                purpose = Purpose(**data)
                new_purposes[purpose.id] = purpose
                logger.debug("Purpose geladen: {} ({})", purpose.id, purpose.name)
            except Exception as e:
                logger.error("Fout bij laden purpose {}: {}", yaml_path.name, e)

        # Atomic swap
        self._purposes = new_purposes

        # Valideer notify targets
        self._validate_notify_targets()

    def _validate_notify_targets(self) -> None:
        """Waarschuw bij onbekende notify targets."""
        if not self._known_connections:
            return
        for purpose in self._purposes.values():
            for nt in purpose.notify:
                if nt.target not in self._known_connections:
                    logger.warning(
                        "Purpose '{}' heeft onbekend notify target: '{}'",
                        purpose.id,
                        nt.target,
                    )

    async def _restore_state(self) -> None:
        """Herstel runtime state uit de database (runs vandaag, etc.)."""
        try:
            rows = await self._db.query("purpose_state")
        except Exception:
            # Tabel bestaat misschien nog niet
            return

        today = date.today().isoformat()
        for row in rows:
            pid = row["purpose_id"]
            if pid in self._purposes:
                # Reset runs_today als het een nieuwe dag is
                if row.get("runs_today_date") != today:
                    await self._db.execute(
                        "UPDATE purpose_state SET runs_today = 0, tokens_used_today = 0, "
                        "runs_today_date = ? WHERE purpose_id = ?",
                        (today, pid),
                    )

        # Laad totaal token gebruik vandaag
        token_rows = await self._db.query(
            "purpose_state",
            where="runs_today_date = ?",
            params=(today,),
        )
        self._tokens_used_today = sum(r.get("tokens_used_today", 0) for r in token_rows)
        self._tokens_date = today

    def update_known_connections(self, connections: list[str]) -> None:
        """Update bekende connection IDs en hervalideer notify targets."""
        self._known_connections = connections
        self._validate_notify_targets()

    async def reload(self) -> None:
        """Herlaad purposes van disk (na wijzigingen door manage_purposes tool)."""
        self._load_purposes_from_disk()
        await self._restore_state()
        logger.info("Hypothalamus herladen: {} purposes", len(self._purposes))

    async def force_trigger(self, purpose_id: str) -> bool:
        """Forceer uitvoering van een purpose, ongeacht conditions of cooldown.

        Vuurt de trigger als background task af zodat de caller niet hoeft
        te wachten op de volledige uitvoering van de purpose.

        Returns True als de purpose gevonden is.
        """
        purpose = self._purposes.get(purpose_id)
        if not purpose:
            return False
        logger.info("Dashboard force-trigger purpose: {}", purpose_id)
        asyncio.create_task(self._trigger_purpose(purpose, datetime.now()))
        return True

    def start_pulse_loop(self) -> None:
        """Start de achtergrond pulse loop."""
        if self._pulse_task and not self._pulse_task.done():
            return
        self._pulse_task = asyncio.create_task(self._pulse_loop())
        logger.info(
            "Hypothalamus pulse loop gestart (interval={}s)",
            self._settings.purpose_pulse_interval,
        )

    async def _pulse_loop(self) -> None:
        """Hoofdloop: evalueer purposes elke N seconden."""
        try:
            while True:
                await asyncio.sleep(self._settings.purpose_pulse_interval)
                if not self._settings.purpose_enabled:
                    continue
                self._pulse_count += 1
                self._last_pulse_at = datetime.now()
                active = sum(1 for p in self._purposes.values() if p.status == "active")
                logger.info("Hypothalamus pulse #{} ({} actieve purposes)", self._pulse_count, active)
                try:
                    await self._pulse()
                except Exception as e:
                    logger.error("Pulse fout: {}", e)
                    if self._error_capture:
                        await self._error_capture.capture("hypothalamus", e)
        except asyncio.CancelledError:
            logger.info("Hypothalamus pulse loop gestopt na {} pulses", self._pulse_count)

    async def _pulse(self) -> None:
        """Evalueer alle actieve purposes en trigger bij match."""
        now = datetime.now()

        # Reset dag-tellers als nodig
        today = now.date().isoformat()
        if self._tokens_date != today:
            self._tokens_used_today = 0
            self._tokens_date = today

        # Sorteer op prioriteit (lager = hogere prioriteit)
        sorted_purposes = sorted(
            self._purposes.values(),
            key=lambda p: p.priority,
        )

        pulse_summary: list[dict[str, str]] = []

        for purpose in sorted_purposes:
            state = await self._get_state(purpose.id)
            result = self._evaluator.evaluate(purpose, state, now)

            if result.triggered:
                logger.info("Purpose triggert: {} ({})", purpose.id, purpose.name)
                pulse_summary.append({"id": purpose.id, "status": "triggered"})
                await self._trigger_purpose(purpose, now)
            else:
                logger.debug("Purpose skip: {} -- {}", purpose.id, result.reason)
                pulse_summary.append({"id": purpose.id, "status": "skip", "reason": result.reason})

        if self._on_pulse:
            try:
                self._on_pulse(self._pulse_count, pulse_summary)
            except Exception as e:
                logger.error("on_pulse callback fout: {}", e)

    async def _get_state(self, purpose_id: str) -> dict[str, Any]:
        """Haal runtime state op uit de database."""
        row = await self._db.fetch_one(
            "SELECT * FROM purpose_state WHERE purpose_id = ?",
            (purpose_id,),
        )
        if row:
            return dict(row)
        # Initialiseer state voor nieuwe purpose
        today = date.today().isoformat()
        await self._db.insert("purpose_state", {
            "purpose_id": purpose_id,
            "status": "active",
            "runs_today": 0,
            "runs_today_date": today,
            "total_runs": 0,
            "total_successes": 0,
            "tokens_used_today": 0,
            "is_running": 0,
        })
        return {
            "purpose_id": purpose_id,
            "status": "active",
            "runs_today": 0,
            "runs_today_date": today,
            "total_runs": 0,
            "total_successes": 0,
            "tokens_used_today": 0,
            "is_running": 0,
        }

    async def _trigger_purpose(self, purpose: Purpose, now: datetime) -> None:
        """Markeer purpose als running en roep de trigger callback aan."""
        today = now.date().isoformat()

        # Markeer als running
        await self._db.execute(
            "UPDATE purpose_state SET is_running = 1, last_run_at = ?, "
            "runs_today_date = ? WHERE purpose_id = ?",
            (now.isoformat(), today, purpose.id),
        )

        # Log de run
        await self._db.execute(
            "INSERT INTO purpose_runs (purpose_id, triggered_at, task_id) VALUES (?, ?, ?)",
            (purpose.id, now.isoformat(), ""),
        )

        if self._on_trigger:
            try:
                await self._on_trigger(
                    purpose.id,
                    purpose.prompt_template,
                    purpose.max_tokens_per_run,
                    purpose.notify,
                    purpose.prefetch,
                    purpose.prefetch_timeout,
                    purpose.agent_id,
                    purpose.execution_timeout,
                )
            except Exception as e:
                logger.error("Trigger callback fout voor {}: {}", purpose.id, e)
                if self._error_capture:
                    await self._error_capture.capture(
                        "hypothalamus", e, context={"purpose_id": purpose.id}
                    )
                await self.record_result(purpose.id, False, 0, str(e))

    async def record_result(
        self,
        purpose_id: str,
        success: bool,
        tokens_used: int,
        response_preview: str = "",
        task_id: str = "",
    ) -> None:
        """Sla het resultaat op na uitvoering van een purpose."""
        now = datetime.now()
        today = now.date().isoformat()

        # Update purpose_state
        await self._db.execute(
            "UPDATE purpose_state SET "
            "is_running = 0, "
            "runs_today = CASE WHEN runs_today_date = ? THEN runs_today + 1 ELSE 1 END, "
            "runs_today_date = ?, "
            "total_runs = total_runs + 1, "
            "total_successes = total_successes + CASE WHEN ? THEN 1 ELSE 0 END, "
            "tokens_used_today = CASE WHEN runs_today_date = ? THEN tokens_used_today + ? ELSE ? END "
            "WHERE purpose_id = ?",
            (today, today, success, today, tokens_used, tokens_used, purpose_id),
        )

        # Update de meest recente purpose_runs entry (twee-stappen voor SQLite compatibiliteit)
        row = await self._db.fetch_one(
            "SELECT id FROM purpose_runs "
            "WHERE purpose_id = ? AND completed_at IS NULL "
            "ORDER BY triggered_at DESC LIMIT 1",
            (purpose_id,),
        )
        if row:
            await self._db.execute(
                "UPDATE purpose_runs SET completed_at = ?, success = ?, tokens_used = ?, "
                "task_id = ?, response_preview = ? WHERE id = ?",
                (now.isoformat(), 1 if success else 0, tokens_used, task_id,
                 response_preview[:500], row["id"]),
            )

        # Update interne budget teller
        self._tokens_used_today += tokens_used
        logger.info(
            "Purpose {} afgerond: success={}, tokens={}, budget_remaining={}",
            purpose_id, success, tokens_used,
            self._settings.daily_purpose_budget - self._tokens_used_today,
        )

    async def stop(self) -> None:
        """Stop de pulse loop."""
        if self._pulse_task and not self._pulse_task.done():
            self._pulse_task.cancel()
            try:
                await self._pulse_task
            except asyncio.CancelledError:
                pass
        self._pulse_task = None
        logger.info("Hypothalamus gestopt")

    async def get_purposes_overview(self) -> dict[str, Any]:
        """Geef een overzicht van alle purposes met hun state en pulse info."""
        purposes = []
        now = datetime.now()
        today = date.today().isoformat()
        for purpose in sorted(self._purposes.values(), key=lambda p: p.priority):
            state = await self._get_state(purpose.id)
            runs_today = state.get("runs_today", 0) if state.get("runs_today_date") == today else 0

            # Dry-run evaluatie: zou deze purpose nu triggeren?
            result = self._evaluator.evaluate(purpose, state, now)

            purposes.append({
                "id": purpose.id,
                "name": purpose.name,
                "status": purpose.status.value,
                "priority": purpose.priority,
                "runs_today": runs_today,
                "max_daily": purpose.max_daily_runs,
                "last_run": state.get("last_run_at", "-"),
                "total_runs": state.get("total_runs", 0),
                "is_running": bool(state.get("is_running", 0)),
                "would_trigger": result.triggered,
                "block_reason": result.reason if not result.triggered else "",
            })
        return {
            "last_pulse_at": self._last_pulse_at.isoformat() if self._last_pulse_at else None,
            "pulse_count": self._pulse_count,
            "purposes": purposes,
        }

    async def get_purpose_history(
        self, purpose_id: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Haal uitvoeringsgeschiedenis op voor een purpose."""
        return await self._db.query(
            "purpose_runs",
            where="purpose_id = ?",
            params=(purpose_id,),
            order_by="triggered_at DESC",
            limit=limit,
        )
