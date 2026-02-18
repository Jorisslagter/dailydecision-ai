"""Circadian System -- dagritme bewustzijn voor CortexBot.

Bepaalt welk gedrag wanneer gepast is op basis van fase-definities
in data/circadian.yaml. Wordt bevraagd door Hypothalamus (purpose gating),
Cortex (prompt injectie) en hook registry (tool gating).
"""

from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml
from loguru import logger
from pydantic import BaseModel, field_validator


# Dag-naam naar weekday integer (locale-onafhankelijk)
_DAY_MAP: dict[str, int] = {
    "mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6,
}
_DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_VALID_DAYS = set(_DAY_MAP.keys())
_VALID_RESTRICTIONS = {"no_client_messaging", "no_work"}
_WINDOW_RE = re.compile(r"^(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})$")


class Phase(BaseModel):
    """Een circadiane fase met tijdwindow en restricties."""

    id: str
    window: str  # "HH:MM-HH:MM"
    days: list[str]  # ["mon", "tue", ...]
    label: str
    description: str = ""
    restrictions: list[str] = []

    @field_validator("days", mode="before")
    @classmethod
    def validate_days(cls, v: list[str]) -> list[str]:
        for d in v:
            if d.lower() not in _VALID_DAYS:
                raise ValueError(f"Ongeldige dag: {d} (kies uit {sorted(_VALID_DAYS)})")
        return [d.lower() for d in v]

    @field_validator("window")
    @classmethod
    def validate_window(cls, v: str) -> str:
        if not _WINDOW_RE.match(v):
            raise ValueError(f"Ongeldig window format: {v} (verwacht HH:MM-HH:MM)")
        return v

    @field_validator("restrictions", mode="before")
    @classmethod
    def validate_restrictions(cls, v: list[str]) -> list[str]:
        for r in v:
            if r not in _VALID_RESTRICTIONS:
                raise ValueError(f"Onbekende restrictie: {r} (kies uit {sorted(_VALID_RESTRICTIONS)})")
        return v


class CircadianSystem:
    """Centraal dagritme systeem.

    Leest fase-definities uit YAML en biedt query-methodes voor
    andere brain modules om fase-bewuste beslissingen te nemen.
    """

    def __init__(self, config_path: Path) -> None:
        self._config_path = Path(config_path)
        self._phases: list[Phase] = []
        self._timezone: ZoneInfo | None = None
        self._raw_config: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Laad of herlaad fase-definities van disk."""
        if not self._config_path.exists():
            logger.warning("Circadian config niet gevonden: {}", self._config_path)
            self._phases = []
            return

        try:
            raw = yaml.safe_load(self._config_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                logger.error("Circadian config is geen valid YAML dict")
                self._phases = []
                return
            self._raw_config = raw
        except Exception as e:
            logger.error("Fout bij laden circadian config: {}", e)
            self._phases = []
            return

        # Timezone
        tz_name = raw.get("timezone", "")
        if tz_name:
            try:
                self._timezone = ZoneInfo(tz_name)
            except Exception:
                logger.warning("Ongeldige timezone '{}', gebruik lokale tijd", tz_name)
                self._timezone = None
        else:
            self._timezone = None

        # Parse phases
        phases: list[Phase] = []
        for phase_data in raw.get("phases", []):
            try:
                phases.append(Phase(**phase_data))
            except Exception as e:
                logger.error("Ongeldige circadian fase: {} -- {}", phase_data.get("id", "?"), e)

        self._phases = phases
        logger.debug("Circadian geladen: {} fases, tz={}", len(phases), tz_name or "local")

    @property
    def phases(self) -> list[Phase]:
        return list(self._phases)

    def _now(self, now: datetime | None = None) -> datetime:
        """Geef huidige tijd in de geconfigureerde timezone."""
        if now is not None:
            return now
        if self._timezone:
            return datetime.now(self._timezone)
        return datetime.now()

    def get_current_phase(self, now: datetime | None = None) -> Phase | None:
        """Bepaal de huidige fase op basis van dag en tijd.

        Returns de eerste matchende fase, of None als geen fase matcht.
        """
        now = self._now(now)
        current_day = _DAY_NAMES[now.weekday()]
        current_minutes = now.hour * 60 + now.minute

        for phase in self._phases:
            if current_day not in phase.days:
                continue
            if self._in_window(phase.window, current_minutes):
                return phase
        return None

    def has_restriction(self, restriction: str, now: datetime | None = None) -> bool:
        """Check of de huidige fase een bepaalde restrictie heeft."""
        phase = self.get_current_phase(now)
        if not phase:
            return False
        return restriction in phase.restrictions

    def get_prompt_context(self, now: datetime | None = None) -> str:
        """Genereer prompt-blok met fase-informatie voor system prompt injectie."""
        phase = self.get_current_phase(now)
        if not phase:
            return ""

        lines = [
            f"DAGRITME: {phase.label}",
            f"Fase: {phase.id} | {phase.description}",
        ]
        if phase.restrictions:
            restriction_labels = {
                "no_client_messaging": "Geen klantberichten versturen",
                "no_work": "Geen werktaken uitvoeren",
            }
            labels = [restriction_labels.get(r, r) for r in phase.restrictions]
            lines.append(f"Restricties: {', '.join(labels)}")

        return "\n".join(lines)

    def check_phase_match(
        self, allowed_phases: str, now: datetime | None = None,
    ) -> tuple[bool, str]:
        """Check of de huidige fase in de lijst van toegestane fases zit.

        Args:
            allowed_phases: Komma-gescheiden fase IDs (bijv. "ochtend,focus,afrondend")
            now: Optioneel tijdstip voor testbaarheid.

        Returns:
            (match, reason) tuple voor gebruik in PurposeEvaluator.
        """
        phase = self.get_current_phase(now)
        if not phase:
            # Geen fase actief -> permissief (geen circadian config = alles OK)
            return True, ""

        allowed = {p.strip().lower() for p in allowed_phases.split(",")}
        if phase.id in allowed:
            return True, ""
        return False, f"circadian fase '{phase.id}' niet in [{allowed_phases}]"

    def save(self) -> None:
        """Schrijf de huidige configuratie atomair terug naar disk."""
        data: dict[str, Any] = {}
        if self._timezone:
            data["timezone"] = str(self._timezone)
        elif "timezone" in self._raw_config:
            data["timezone"] = self._raw_config["timezone"]

        data["phases"] = [
            {
                "id": p.id,
                "window": p.window,
                "days": p.days,
                "label": p.label,
                "description": p.description,
                "restrictions": p.restrictions,
            }
            for p in self._phases
        ]

        # Atomaire write via tempfile + os.replace
        dir_path = self._config_path.parent
        dir_path.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=str(dir_path), suffix=".yaml.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
            os.replace(tmp_path, str(self._config_path))
        except Exception:
            # Opruimen bij fout
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def add_phase(self, phase: Phase) -> None:
        """Voeg een fase toe en sla op."""
        # Check duplicaat ID
        if any(p.id == phase.id for p in self._phases):
            raise ValueError(f"Fase '{phase.id}' bestaat al")
        self._phases.append(phase)
        self.save()

    def update_phase(self, phase_id: str, **updates: Any) -> Phase:
        """Wijzig een bestaande fase en sla op."""
        for i, p in enumerate(self._phases):
            if p.id == phase_id:
                data = p.model_dump()
                data.update(updates)
                updated = Phase(**data)
                self._phases[i] = updated
                self.save()
                return updated
        raise ValueError(f"Fase '{phase_id}' niet gevonden")

    def delete_phase(self, phase_id: str) -> None:
        """Verwijder een fase en sla op."""
        before = len(self._phases)
        self._phases = [p for p in self._phases if p.id != phase_id]
        if len(self._phases) == before:
            raise ValueError(f"Fase '{phase_id}' niet gevonden")
        self.save()

    @staticmethod
    def _in_window(window: str, current_minutes: int) -> bool:
        """Check of current_minutes binnen een HH:MM-HH:MM window valt.

        Handelt middernacht-overgang correct af:
        bijv. 18:00-08:00 -> actief als nu >= 18:00 OF nu < 08:00.
        """
        m = _WINDOW_RE.match(window)
        if not m:
            return False
        start = int(m.group(1)) * 60 + int(m.group(2))
        end = int(m.group(3)) * 60 + int(m.group(4))

        if start <= end:
            return start <= current_minutes < end
        else:
            # Over middernacht
            return current_minutes >= start or current_minutes < end
