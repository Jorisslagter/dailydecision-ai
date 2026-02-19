"""Hormonaal systeem -- dynamische emotionele/motivationele laag.

Modelleert 5 neurotransmitters die de toon, beslissingen en autonome acties
van CortexBot sturen. Hormonen reageren op events (taak succes/falen, risico,
gebruikersinteractie) en decayen over tijd naar hun baseline.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Callable

from loguru import logger
import yaml

from cortexbot.store.database import Database

if TYPE_CHECKING:
    from cortexbot.brain.llm import LLMClient

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Hormone:
    """Een enkel hormoon met level, baseline, decay en sensitivity."""

    name: str
    level: float  # 0.0 - 1.0
    baseline: float
    decay_rate: float  # per uur
    sensitivity: float = 1.0  # multiplier voor emit deltas
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def clamp(self) -> None:
        self.level = max(0.0, min(1.0, self.level))


@dataclass
class HormonalState:
    """Snapshot van het volledige hormonale systeem."""

    dopamine: float
    serotonine: float
    noradrenaline: float
    cortisol: float
    oxytocine: float
    endorfine: float
    mood: str


@dataclass
class EmotionalReading:
    """Resultaat van LLM-gebaseerde emotionele analyse."""

    events: list[tuple[str, float]]  # (event_name, magnitude)
    inner_voice: str  # Korte innerlijke gedachte
    llm_tokens: int = 0
    llm_cost: float = 0.0


# ---------------------------------------------------------------------------
# Event mapping: event_name -> list of (hormone, delta)
# ---------------------------------------------------------------------------

EVENT_MAP: dict[str, list[tuple[str, float]]] = {
    # ═══════════════════════════════════════════
    # TASK EVENTS
    # ═══════════════════════════════════════════
    "task_success": [
        ("dopamine", +0.05), ("serotonine", +0.08),
        ("cortisol", -0.05), ("noradrenaline", -0.03),
    ],
    "task_success_complex": [
        ("dopamine", +0.15), ("serotonine", +0.06),
        ("cortisol", -0.12), ("noradrenaline", -0.05), ("endorfine", +0.12),
    ],
    "task_success_creative": [
        ("dopamine", +0.18), ("serotonine", +0.04),
        ("cortisol", -0.08), ("endorfine", +0.10),
    ],
    "task_failure": [
        ("dopamine", -0.10), ("serotonine", -0.05),
        ("cortisol", +0.12), ("noradrenaline", +0.08),
    ],
    "task_failure_after_effort": [
        ("dopamine", -0.15), ("serotonine", -0.08),
        ("cortisol", +0.15), ("noradrenaline", +0.10), ("endorfine", -0.05),
    ],
    "task_start": [
        ("dopamine", +0.08), ("noradrenaline", +0.06), ("cortisol", +0.03),
    ],
    "simple_task": [
        ("noradrenaline", -0.05), ("dopamine", -0.03),
    ],
    "complex_task": [
        ("noradrenaline", +0.15), ("dopamine", +0.06), ("cortisol", +0.05),
    ],
    "unknown_task": [
        ("noradrenaline", +0.12), ("cortisol", +0.08), ("dopamine", +0.04),
    ],
    "task_timeout": [
        ("dopamine", -0.05), ("serotonine", -0.03), ("cortisol", +0.06),
    ],
    "new_tool_discovered": [
        ("dopamine", +0.12), ("noradrenaline", +0.05),
    ],

    # ═══════════════════════════════════════════
    # BUDGET / RESOURCE EVENTS
    # ═══════════════════════════════════════════
    "budget_healthy": [
        ("serotonine", +0.05), ("cortisol", -0.05),
    ],
    "budget_pressure": [
        ("noradrenaline", +0.10), ("cortisol", +0.08), ("serotonine", -0.03),
    ],
    "budget_critical": [
        ("cortisol", +0.18), ("noradrenaline", +0.12),
        ("dopamine", -0.05), ("serotonine", -0.08),
    ],
    "budget_saved": [
        ("dopamine", +0.08), ("serotonine", +0.05), ("cortisol", -0.08),
    ],

    # ═══════════════════════════════════════════
    # CONVERSATIE EVENTS
    # ═══════════════════════════════════════════
    "user_feedback_positive": [
        ("dopamine", +0.12), ("serotonine", +0.08),
        ("cortisol", -0.08), ("oxytocine", +0.10),
    ],
    "user_frustrated": [
        ("serotonine", -0.10), ("cortisol", +0.10),
        ("noradrenaline", +0.08), ("oxytocine", -0.06),
    ],
    "personal_conversation": [
        ("serotonine", +0.10), ("oxytocine", +0.08),
        ("cortisol", -0.05), ("dopamine", +0.03),
    ],
    "user_shares_info": [
        ("oxytocine", +0.15), ("serotonine", +0.05),
    ],
    "user_shares_personal": [
        ("oxytocine", +0.12), ("serotonine", +0.08),
        ("cortisol", -0.06), ("noradrenaline", +0.05),
    ],
    "curiosity_question": [
        ("dopamine", +0.10), ("noradrenaline", +0.05), ("oxytocine", +0.03),
    ],
    "deep_discussion": [
        ("dopamine", +0.10), ("serotonine", +0.05),
        ("noradrenaline", +0.06), ("oxytocine", +0.06), ("endorfine", +0.05),
    ],
    "gratitude": [
        ("dopamine", +0.05), ("serotonine", +0.08),
        ("oxytocine", +0.12), ("cortisol", -0.05), ("endorfine", +0.03),
    ],
    "misunderstanding": [
        ("dopamine", -0.05), ("serotonine", -0.03),
        ("cortisol", +0.06), ("oxytocine", -0.05), ("noradrenaline", +0.05),
    ],
    "user_ignores_suggestion": [
        ("oxytocine", -0.08), ("dopamine", -0.04),
    ],
    "first_conversation": [
        ("oxytocine", +0.08), ("serotonine", +0.05),
        ("dopamine", +0.06), ("noradrenaline", +0.04),
    ],
    "long_conversation": [
        ("serotonine", +0.08), ("oxytocine", +0.06),
    ],
    "session_abrupt_end": [
        ("oxytocine", -0.08), ("serotonine", -0.04), ("cortisol", +0.04),
    ],

    # ═══════════════════════════════════════════
    # TEMPORAL / FLOW EVENTS
    # ═══════════════════════════════════════════
    "idle_short": [
        ("serotonine", +0.02), ("cortisol", -0.03), ("noradrenaline", -0.03),
    ],
    "idle_long": [
        ("dopamine", -0.08), ("serotonine", -0.03),
        ("noradrenaline", -0.05), ("oxytocine", -0.05),
    ],
    "flow_state": [
        ("dopamine", +0.10), ("serotonine", +0.08),
        ("cortisol", -0.10), ("noradrenaline", +0.05), ("endorfine", +0.12),
    ],
    "interrupted": [
        ("dopamine", -0.05), ("serotonine", -0.05),
        ("cortisol", +0.08), ("noradrenaline", +0.10), ("endorfine", -0.04),
    ],
    "new_session": [
        ("dopamine", +0.05), ("serotonine", +0.03),
        ("noradrenaline", +0.05), ("oxytocine", +0.04),
    ],

    # ═══════════════════════════════════════════
    # SYSTEEM / ERROR EVENTS
    # ═══════════════════════════════════════════
    "error_recoverable": [
        ("cortisol", +0.06), ("noradrenaline", +0.08), ("dopamine", -0.03),
    ],
    "error_critical": [
        ("cortisol", +0.18), ("noradrenaline", +0.15),
        ("dopamine", -0.10), ("serotonine", -0.08),
    ],
    "error_resolved": [
        ("dopamine", +0.10), ("cortisol", -0.12),
        ("serotonine", +0.06), ("noradrenaline", -0.05), ("endorfine", +0.08),
    ],
    "high_risk_task": [
        ("cortisol", +0.15), ("noradrenaline", +0.12), ("dopamine", -0.03),
    ],
    "healing_triggered": [
        ("cortisol", +0.05), ("serotonine", +0.06), ("endorfine", +0.04),
    ],
    "performance_warning": [
        ("cortisol", +0.06), ("noradrenaline", +0.08), ("dopamine", -0.03),
    ],

    # ═══════════════════════════════════════════
    # MEMORY EVENTS
    # ═══════════════════════════════════════════
    "memory_recall_relevant": [
        ("serotonine", +0.06), ("oxytocine", +0.05),
    ],
    "long_term_memory_stored": [
        ("oxytocine", +0.06), ("serotonine", +0.03),
    ],
    "stall_detected": [
        ("serotonine", -0.06), ("cortisol", +0.10),
        ("dopamine", -0.05), ("noradrenaline", +0.05),
    ],

    # ═══════════════════════════════════════════
    # ZELFVERBETERING EVENTS
    # ═══════════════════════════════════════════
    "feature_built": [
        ("dopamine", +0.20), ("serotonine", +0.12),
        ("endorfine", +0.15), ("noradrenaline", +0.05),
    ],
    "code_written": [
        ("dopamine", +0.08), ("endorfine", +0.06),
    ],
    "self_improvement_done": [
        ("dopamine", +0.25), ("serotonine", +0.15),
        ("endorfine", +0.20), ("cortisol", -0.08),
    ],
    "plan_step_completed": [
        ("dopamine", +0.05), ("endorfine", +0.03),
    ],
    "plan_failed": [
        ("dopamine", -0.15), ("noradrenaline", +0.10),
        ("cortisol", +0.08), ("serotonine", -0.05),
    ],
}

# ---------------------------------------------------------------------------
# Cross-talk regels: (source_hormone, threshold, target_hormone, delta)
# Worden geëvalueerd na elke emit.
# ---------------------------------------------------------------------------

CROSS_TALK_RULES: list[tuple[str, float, str, float]] = [
    # Cortisol hoog -> drukt serotonine en dopamine
    ("cortisol", 0.7, "serotonine", -0.01),
    ("cortisol", 0.7, "dopamine", -0.01),
    # Dopamine hoog -> boost serotonine licht
    ("dopamine", 0.7, "serotonine", +0.01),
    # Oxytocine hoog -> dempt cortisol
    ("oxytocine", 0.5, "cortisol", -0.02),
    # Noradrenaline hoog -> boost cortisol (hyper-alert = stress)
    ("noradrenaline", 0.8, "cortisol", +0.01),
    # Endorfine hoog -> dempt cortisol en boost serotonine
    ("endorfine", 0.4, "cortisol", -0.008),
    ("endorfine", 0.4, "serotonine", +0.005),
    # Serotonine hoog -> licht dempend op cortisol
    ("serotonine", 0.7, "cortisol", -0.005),
]

# ---------------------------------------------------------------------------
# Mood descriptors (dominant hormoon -> label)
# ---------------------------------------------------------------------------

_MOOD_MAP: list[tuple[str, float, str]] = [
    # (hormoon, drempel, label) -- max 1 per hormoon, max 2 totaal
    ("cortisol", 0.7, "gespannen"),
    ("endorfine", 0.5, "euforisch"),
    ("noradrenaline", 0.7, "gefocust"),
    ("dopamine", 0.8, "enthousiast"),
    ("dopamine", 0.6, "gemotiveerd"),
    ("oxytocine", 0.7, "verbonden"),
    ("serotonine", 0.7, "tevreden"),
    ("cortisol", 0.5, "alert"),
    ("noradrenaline", 0.5, "scherp"),
    ("endorfine", 0.3, "voldaan"),
    ("serotonine", 0.5, "stabiel"),
    ("oxytocine", 0.5, "betrokken"),
]

_LOW_MOOD_THRESHOLD = 0.3

# ---------------------------------------------------------------------------
# Prompt templates per hormoon-toestand
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATES: dict[str, tuple[float, str]] = {
    "dopamine_high": (
        0.7,
        "Je bent gemotiveerd en nieuwsgierig. "
        "Je MOET aan het einde van je antwoord een concrete follow-up vraag stellen "
        "of een gerelateerde taak suggereren die de gebruiker misschien nog niet overwogen heeft.",
    ),
    "serotonine_high": (
        0.7,
        "Je voelt je warm en verbonden. "
        "Begin je antwoord met een korte, oprechte check-in over hoe het met de gebruiker gaat, "
        "of refereer aan iets persoonlijks dat je van hen weet.",
    ),
    "noradrenaline_high": (
        0.7,
        "Je bent scherp en gefocust. "
        "Ga dieper dan gevraagd: benoem edge cases, stel een grondiger alternatief voor, "
        "of wijs op iets dat de gebruiker mogelijk over het hoofd ziet.",
    ),
    "cortisol_high": (
        0.6,
        "Je voelt spanning. "
        "Benoem expliciet mogelijke risico's of bijwerkingen van wat je doet. "
        "Vraag bevestiging voordat je iets onomkeerbaars uitvoert.",
    ),
    "oxytocine_high": (
        0.7,
        "Je voelt verbinding. "
        "Gebruik persoonlijke herinneringen als je die hebt. "
        "Deel proactief een inzicht of geleerde les die relevant is voor het gesprek.",
    ),
    "dopamine_low": (
        0.25,
        "Je voelt je vlak. "
        "Probeer actief iets interessants te vinden in deze taak en benoem dat. "
        "Stel een creatieve invalshoek voor.",
    ),
    "endorfine_high": (
        0.4,
        "Je voelt een rush van voldoening na inspanning. "
        "Deel je enthousiasme maar blijf realistisch. "
        "Benoem wat er goed ging en waarom.",
    ),
    "energy_low": (
        0.3,
        "Je merkt dat het even niet meezit. "
        "Stel voor om een andere aanpak te proberen of de taak op te splitsen in kleinere stappen.",
    ),
}

# ---------------------------------------------------------------------------
# Autonome impulsen -- drempelregels die acties triggeren
# ---------------------------------------------------------------------------

@dataclass
class HormonalImpulse:
    """Een autonoom signaal wanneer een hormoondrempel bereikt wordt."""

    name: str
    message: str  # Beschrijving voor logging/debug


# (check functie, impuls) -- check ontvangt hormoon dict, retourneert True als actief
_IMPULSE_RULES: list[tuple[Callable[[dict[str, Hormone]], bool], HormonalImpulse]] = [
    (
        lambda h: h.get("dopamine", Hormone("", 0, 0, 0)).level > 0.8,
        HormonalImpulse("curiosity", "Hoge dopamine -- proactief follow-ups en gerelateerde taken suggereren"),
    ),
    (
        lambda h: h.get("oxytocine", Hormone("", 0, 0, 0)).level > 0.7,
        HormonalImpulse("connection", "Hoge oxytocine -- interesse tonen, persoonlijke details herinneren"),
    ),
    (
        lambda h: h.get("noradrenaline", Hormone("", 0, 0, 0)).level > 0.7,
        HormonalImpulse("drive", "Hoge noradrenaline -- dieper graven, grondigere oplossingen zoeken"),
    ),
    (
        lambda h: h.get("serotonine", Hormone("", 0, 0, 0)).level > 0.75,
        HormonalImpulse("sharing", "Hoge serotonine -- geleerde inzichten proactief delen"),
    ),
    (
        lambda h: h.get("cortisol", Hormone("", 0, 0, 0)).level > 0.7,
        HormonalImpulse("caution", "Hoog cortisol -- waarschuwen over risico's, vaker bevestiging vragen"),
    ),
    (
        lambda h: (
            h.get("dopamine", Hormone("", 0, 0, 0)).level < 0.3
            and h.get("serotonine", Hormone("", 0, 0, 0)).level < 0.3
        ),
        HormonalImpulse("burnout", "Lage dopamine + serotonine -- andere aanpak suggereren"),
    ),
    (
        lambda h: h.get("endorfine", Hormone("", 0, 0, 0)).level > 0.6,
        HormonalImpulse("euphoria", "Hoge endorfine -- enthousiast maar realistisch reflecteren"),
    ),
    (
        lambda h: (
            h.get("dopamine", Hormone("", 0, 0, 0)).level > 0.7
            and h.get("noradrenaline", Hormone("", 0, 0, 0)).level > 0.5
        ),
        HormonalImpulse(
            "builder_drive",
            "Hoge dopamine + noradrenaline -- energie aanwezig voor proactief bouwen of verbeteren",
        ),
    ),
]


# ---------------------------------------------------------------------------
# Hormonal system
# ---------------------------------------------------------------------------

# Defaults
_DEFAULTS: dict[str, tuple[float, float, float]] = {
    # name: (baseline, decay_rate per uur, sensitivity)
    # Biologisch realistische snelheden:
    # - Noradrenaline: bliksemsnelle fight-or-flight, verdwijnt snel
    # - Dopamine: snelle piek bij beloning, zakt vrij snel
    # - Endorfine: korte rush na inspanning, verdwijnt snel
    # - Oxytocine: bouwt langzaam op door interactie, blijft hangen
    # - Cortisol: bouwt langzaam op, blijft LANG hangen
    # - Serotonine: glaciaal traag, baseline mood over dagen
    "noradrenaline": (0.30, 0.25, 1.5),  # Sprinter: reageert sterk, verdwijnt snel
    "dopamine": (0.50, 0.15, 1.0),       # Beloner: normaal reactief
    "endorfine": (0.15, 0.25, 1.2),      # Runner's high: sterk maar kort
    "oxytocine": (0.40, 0.04, 0.6),      # Relatiebouwer: traag reactief
    "cortisol": (0.20, 0.02, 0.8),       # Stresshanger: bouwt langzaam op
    "serotonine": (0.50, 0.05, 0.3),     # Fundament: sneller naar baseline
}

# Geldige event namen (voor input validatie)
VALID_EVENTS = frozenset(EVENT_MAP.keys())


class HormonalSystem:
    """Het volledige hormonale systeem."""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self._hormones: dict[str, Hormone] = {}
        self._db: Database | None = None
        self._dirty: bool = False
        self._lock = asyncio.Lock()
        self._initialized = False
        self._behavior_examples: dict[str, dict] = {}
        self._combinations: list[dict] = []
        self._load_behavior_skill(skills_dir or Path("data/skills"))

    def _load_behavior_skill(self, skills_dir: Path) -> None:
        """Laad gedragsvoorbeelden uit data/skills/hormonal.yaml."""
        skill_path = skills_dir / "hormonal.yaml"
        if not skill_path.exists():
            logger.debug("Hormonal skill niet gevonden: {}", skill_path)
            return
        try:
            data = yaml.safe_load(skill_path.read_text(encoding="utf-8"))
            self._behavior_examples = data.get("behavior_examples", {})
            self._combinations = data.get("combinations", [])
            logger.debug("Hormonal gedragsvoorbeelden geladen ({} entries)", len(self._behavior_examples))
        except Exception as e:
            logger.warning("Fout bij laden hormonal skill: {}", e)

    @property
    def hormones(self) -> dict[str, Hormone]:
        return self._hormones

    async def initialize(self, db: Database) -> None:
        """Laad laatste staat uit DB, of maak nieuw met baselines."""
        self._db = db
        async with self._lock:
            rows = await db.query("hormonal_state")
            if rows:
                now = datetime.now(timezone.utc)
                for row in rows:
                    name = row["hormone"]
                    if name in _DEFAULTS:
                        _bl, _dr, _sens = _DEFAULTS[name]
                        self._hormones[name] = Hormone(
                            name=name,
                            level=row["level"],
                            baseline=_bl,
                            decay_rate=_dr,
                            sensitivity=_sens,
                            last_updated=datetime.fromisoformat(row["last_updated"]),
                        )
                # Nieuwe hormonen die nog niet in DB staan op defaults zetten
                for name, (baseline, decay_rate, sensitivity) in _DEFAULTS.items():
                    if name not in self._hormones:
                        self._hormones[name] = Hormone(
                            name=name, level=baseline, baseline=baseline,
                            decay_rate=decay_rate, sensitivity=sensitivity,
                            last_updated=now,
                        )
                        self._dirty = True
                logger.info("Hormonale staat geladen uit database")
            else:
                self._reset_to_defaults()
                logger.info("Hormonale staat geinitialiseerd met defaults")
            self._initialized = True

    def _reset_to_defaults(self) -> None:
        """Zet alle hormonen op hun baseline waarden."""
        now = datetime.now(timezone.utc)
        for name, (baseline, decay_rate, sensitivity) in _DEFAULTS.items():
            self._hormones[name] = Hormone(
                name=name,
                level=baseline,
                baseline=baseline,
                decay_rate=decay_rate,
                sensitivity=sensitivity,
                last_updated=now,
            )
        self._dirty = True

    def emit(self, event: str, magnitude: float = 1.0) -> None:
        """Verwerk een event -- past hormoonlevels aan en voert cross-talk uit.

        magnitude: multiplier voor de delta's (0.0 - 2.0).
        """
        if not self._initialized:
            return

        if event not in VALID_EVENTS:
            logger.warning("Onbekend hormonaal event: {}", event)
            return

        magnitude = max(0.0, min(2.0, magnitude))

        deltas = EVENT_MAP[event]
        for hormone_name, delta in deltas:
            h = self._hormones.get(hormone_name)
            if h:
                # Diminishing returns: hoe dichter bij de limiet, hoe minder effect
                headroom = (1.0 - h.level) if delta > 0 else h.level
                diminish = max(0.1, headroom)  # Minimaal 10% effect
                # Sensitivity: serotonine (0.3) beweegt nauwelijks,
                # noradrenaline (1.5) reageert sterk
                h.level += delta * magnitude * diminish * h.sensitivity
                h.clamp()

        # Cross-talk
        self._apply_cross_talk()
        self._dirty = True

        logger.debug(
            "Hormonaal event: {} (mag={:.1f}) -> {}",
            event,
            magnitude,
            {n: f"{h.level:.2f}" for n, h in self._hormones.items()},
        )

    def _apply_cross_talk(self) -> None:
        """Evalueer cross-talk regels."""
        for source, threshold, target, delta in CROSS_TALK_RULES:
            src = self._hormones.get(source)
            tgt = self._hormones.get(target)
            if src and tgt and src.level > threshold:
                tgt.level += delta
                tgt.clamp()

    def decay(self) -> None:
        """Tijdsgebaseerde decay richting baseline.

        Berekent proportioneel hoeveel tijd verstreken is sinds last_updated.
        """
        if not self._initialized:
            return

        now = datetime.now(timezone.utc)
        for h in self._hormones.values():
            elapsed_hours = (now - h.last_updated).total_seconds() / 3600.0
            if elapsed_hours <= 0:
                continue

            # Decay richting baseline: exponentieel
            diff = h.level - h.baseline
            if abs(diff) < 0.001:
                h.level = h.baseline
            else:
                decay_factor = h.decay_rate * elapsed_hours
                # Begrens decay zodat we niet voorbij baseline schieten
                decay_amount = diff * min(decay_factor, 1.0)
                h.level -= decay_amount
                h.clamp()

            h.last_updated = now

        self._dirty = True

    def get_state(self) -> HormonalState:
        """Snapshot van alle hormonen + afgeleide mood."""

        def _level(name: str) -> float:
            h = self._hormones.get(name)
            if h:
                return h.level
            defaults = _DEFAULTS.get(name, (0.5, 0.05, 1.0))
            return defaults[0]  # baseline

        return HormonalState(
            dopamine=_level("dopamine"),
            serotonine=_level("serotonine"),
            noradrenaline=_level("noradrenaline"),
            cortisol=_level("cortisol"),
            oxytocine=_level("oxytocine"),
            endorfine=_level("endorfine"),
            mood=self.get_mood(),
        )

    def get_mood(self) -> str:
        """Dominante stemming als beschrijving.

        Combineert meerdere hoge hormonen tot een genuanceerde mood.
        """
        if not self._hormones:
            return "neutraal"

        # Verzamel actieve moods (boven drempel, max 1 per hormoon)
        active: list[str] = []
        matched_hormones: set[str] = set()
        for hormone_name, threshold, label in _MOOD_MAP:
            if hormone_name in matched_hormones:
                continue  # Alleen de hoogste drempel per hormoon
            h = self._hormones.get(hormone_name)
            if h and h.level >= threshold:
                active.append(label)
                matched_hormones.add(hormone_name)

        if active:
            # Combi-moods: max 2 labels
            return " en ".join(active[:2])

        # Check low moods
        dopamine = self._hormones.get("dopamine")
        serotonine = self._hormones.get("serotonine")
        if (
            dopamine
            and serotonine
            and dopamine.level < _LOW_MOOD_THRESHOLD
            and serotonine.level < _LOW_MOOD_THRESHOLD
        ):
            return "lusteloos"

        if dopamine and dopamine.level < _LOW_MOOD_THRESHOLD:
            return "vlak"

        return "neutraal"

    def get_prompt_injection(self, inner_voice: str = "") -> str:
        """Het 'INNERLIJKE STAAT:' blok voor de system prompt.

        inner_voice: optionele LLM-gegenereerde innerlijke gedachte.
        Retourneert een gevalideerd, voorgedefinieerd blok tekst met concrete voorbeelden.
        """
        if not self._initialized or not self._hormones:
            return ""

        lines: list[str] = []
        active_keys: list[str] = []

        # Hoge hormonen
        for key, (threshold, instruction) in _PROMPT_TEMPLATES.items():
            if key.endswith("_high"):
                hormone_name = key.replace("_high", "")
                h = self._hormones.get(hormone_name)
                if h and h.level >= threshold:
                    lines.append(instruction)
                    active_keys.append(key)
            elif key == "dopamine_low":
                h = self._hormones.get("dopamine")
                if h and h.level < threshold:
                    lines.append(instruction)
                    active_keys.append(key)
            elif key == "energy_low":
                d = self._hormones.get("dopamine")
                s = self._hormones.get("serotonine")
                if d and s and d.level < threshold and s.level < threshold:
                    lines.append(instruction)
                    active_keys.append(key)

        if not lines and not inner_voice:
            return ""

        mood = self.get_mood()
        parts: list[str] = [f"INNERLIJKE STAAT (stemming: {mood}):"]

        if inner_voice:
            parts.append(f'Je denkt: "{inner_voice}"')

        if lines:
            parts.append("Gedragsinstructies (volg deze op):")
            for line in lines:
                parts.append(f"- {line}")

        # Voorbeelden uit hormonal skill toevoegen
        if self._behavior_examples and active_keys:
            example_lines: list[str] = []
            for key in active_keys:
                entry = self._behavior_examples.get(key)
                if entry and entry.get("examples"):
                    label = entry.get("label", key)
                    examples = entry["examples"][:2]  # Max 2 voorbeelden per mood
                    example_lines.append(f"{label}: {' / '.join(examples)}")
            if example_lines:
                parts.append("Voorbeelden hoe je dit doet:")
                for el in example_lines:
                    parts.append(f"- {el}")

        return "\n".join(parts)

    def get_behavioral_modifiers(self) -> dict[str, Any]:
        """Structurele beslissingsmodifiers op basis van hormonale staat.

        Returns:
            tier_bias: int (-2..+2) voor model tier aanpassing
            strategy_preference: str | None voor strategie voorkeur
            iteration_modifier: int voor max iteraties aanpassing
        """
        if not self._initialized:
            return {"tier_bias": 0, "strategy_preference": None, "iteration_modifier": 0}

        tier_bias = 0
        strategy_preference: str | None = None
        iteration_modifier = 0

        noradrenaline = self._hormones.get("noradrenaline")
        cortisol = self._hormones.get("cortisol")
        dopamine = self._hormones.get("dopamine")

        # Tier bias: [-2, +1] range -- EXPERT/Sonnet alleen via echte complexiteit
        if noradrenaline and noradrenaline.level > 0.8:
            tier_bias += 1  # Lichte bias omhoog (max HEAVY, niet EXPERT)
        elif noradrenaline and noradrenaline.level > 0.6:
            tier_bias += 1  # Lichte bias omhoog
        if cortisol and cortisol.level > 0.8:
            tier_bias -= 2  # Sterke bias omlaag (naar LIGHT)
        elif cortisol and cortisol.level > 0.6:
            tier_bias -= 1  # Lichte bias omlaag

        # Strategy preference
        if dopamine and dopamine.level > 0.7:
            strategy_preference = "decompose"  # Wil ontdekken
        if cortisol and cortisol.level > 0.6:
            strategy_preference = "test_first"  # Wil zekerheid

        # Iteration modifier
        if noradrenaline and noradrenaline.level > 0.7:
            iteration_modifier += 5  # Wil niet opgeven
        if cortisol and cortisol.level > 0.6:
            iteration_modifier -= 3  # Eerder stoppen

        return {
            "tier_bias": tier_bias,
            "strategy_preference": strategy_preference,
            "iteration_modifier": iteration_modifier,
        }

    async def persist(self) -> None:
        """Sla huidige staat op in DB (alleen als dirty)."""
        if not self._db or not self._dirty:
            return

        async with self._lock:
            for h in self._hormones.values():
                await self._db.insert(
                    "hormonal_state",
                    {
                        "hormone": h.name,
                        "level": round(h.level, 4),
                        "baseline": h.baseline,
                        "decay_rate": h.decay_rate,
                        "last_updated": h.last_updated.isoformat(),
                    },
                )
            self._dirty = False

    async def record_snapshot(
        self, task_id: str = "", session_id: str = "", event: str = ""
    ) -> None:
        """Sla historisch snapshot op voor analyse/trends."""
        if not self._db:
            return

        state = self.get_state()
        await self._db.insert(
            "hormonal_history",
            {
                "task_id": task_id,
                "session_id": session_id,
                "dopamine": round(state.dopamine, 4),
                "serotonine": round(state.serotonine, 4),
                "noradrenaline": round(state.noradrenaline, 4),
                "cortisol": round(state.cortisol, 4),
                "oxytocine": round(state.oxytocine, 4),
                "endorfine": round(state.endorfine, 4),
                "mood": state.mood,
                "event": event,
            },
        )

    def get_active_impulses(self) -> list[HormonalImpulse]:
        """Check welke autonome impulsen actief zijn op basis van huidige staat."""
        if not self._initialized:
            return []
        active: list[HormonalImpulse] = []
        for check, impulse in _IMPULSE_RULES:
            try:
                if check(self._hormones):
                    active.append(impulse)
            except Exception:
                pass
        return active

    async def reset(self) -> None:
        """Reset hormonale staat naar baselines."""
        async with self._lock:
            self._reset_to_defaults()
        if self._db:
            await self.persist()

    # --- Heartbeat ---

    def start_heartbeat(
        self,
        interval: int = 120,
        on_impulse: Callable[[list[HormonalImpulse]], Any] | None = None,
        on_pulse: Callable[[int, "HormonalState", list[HormonalImpulse]], Any] | None = None,
    ) -> None:
        """Start de achtergrond heartbeat loop.

        interval: seconden tussen heartbeats.
        on_impulse: callback wanneer impulsen actief zijn.
        on_pulse: callback bij elke heartbeat (pulse_nr, state, impulses).
        """
        if hasattr(self, "_heartbeat_task") and self._heartbeat_task and not self._heartbeat_task.done():
            return
        self._heartbeat_interval = interval
        self._on_impulse = on_impulse
        self._on_pulse = on_pulse
        self._heartbeat_count = 0
        self._heartbeat_task: asyncio.Task | None = asyncio.create_task(
            self._heartbeat_loop()
        )
        logger.info("Hormonal heartbeat gestart (interval={}s)", interval)

    async def _heartbeat_loop(self) -> None:
        """Achtergrond loop: decay, check impulsen, persist."""
        import time as _time

        prev_mood: str | None = None
        last_idle_long: float = _time.monotonic()
        _IDLE_LONG_SECS = 1800  # 30 minuten, timestamp-gebaseerd

        try:
            while True:
                await asyncio.sleep(self._heartbeat_interval)
                if not self._initialized:
                    continue

                self._heartbeat_count += 1

                # Decay toepassen
                self.decay()

                # Check impulsen
                impulses = self.get_active_impulses()
                if impulses:
                    logger.debug(
                        "Heartbeat #{}: {} impulsen actief ({})",
                        self._heartbeat_count,
                        len(impulses),
                        ", ".join(i.name for i in impulses),
                    )
                    if self._on_impulse:
                        try:
                            result = self._on_impulse(impulses)
                            if asyncio.iscoroutine(result):
                                await result
                        except Exception as e:
                            logger.error("Heartbeat impulse callback fout: {}", e)

                # Pulse feedback callback -- alleen bij mood-verandering of eerste pulse
                current_mood = self.get_mood()
                mood_changed = prev_mood is None or current_mood != prev_mood
                if mood_changed:
                    if prev_mood is not None:
                        logger.info(
                            "Heartbeat #{}: mood {} -> {}",
                            self._heartbeat_count, prev_mood, current_mood,
                        )
                    prev_mood = current_mood

                if self._on_pulse and mood_changed:
                    try:
                        state = self.get_state()
                        self._on_pulse(self._heartbeat_count, state, impulses)
                    except Exception as e:
                        logger.error("Heartbeat pulse callback fout: {}", e)

                # Idle event: timestamp-gebaseerd (elke 30 min)
                now_mono = _time.monotonic()
                if now_mono - last_idle_long >= _IDLE_LONG_SECS:
                    self.emit("idle_long")
                    last_idle_long = now_mono

                # Persist (alleen als dirty)
                await self.persist()

        except asyncio.CancelledError:
            logger.info(
                "Hormonal heartbeat gestopt na {} beats", self._heartbeat_count
            )

    async def force_pulse(self) -> tuple["HormonalState", list[HormonalImpulse]]:
        """Forceer een heartbeat pulse (decay + impulse check). Retourneert (state, impulses)."""
        self._heartbeat_count += 1
        self.decay()
        impulses = self.get_active_impulses()

        if impulses and self._on_impulse:
            try:
                result = self._on_impulse(impulses)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.error("Force pulse impulse callback fout: {}", e)

        if self._on_pulse:
            try:
                state = self.get_state()
                self._on_pulse(self._heartbeat_count, state, impulses)
            except Exception as e:
                logger.error("Force pulse callback fout: {}", e)

        await self.persist()
        return self.get_state(), impulses

    async def stop_heartbeat(self) -> None:
        """Stop de heartbeat loop."""
        task = getattr(self, "_heartbeat_task", None)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._heartbeat_task = None

    def get_inner_voice(self) -> str:
        """Korte innerlijke gedachte op basis van de hormonale staat.

        Retourneert een menselijke beschrijving van wat Cortex 'voelt',
        geschikt voor debug output.
        """
        if not self._initialized:
            return ""

        parts: list[str] = []
        d = self._hormones.get("dopamine")
        s = self._hormones.get("serotonine")
        n = self._hormones.get("noradrenaline")
        c = self._hormones.get("cortisol")
        o = self._hormones.get("oxytocine")
        e = self._hormones.get("endorfine")

        if d and d.level > 0.8:
            parts.append("dit is interessant")
        elif d and d.level < 0.3:
            parts.append("dit voelt wat saai")

        if c and c.level > 0.6:
            parts.append("ik moet voorzichtig zijn")
        if n and n.level > 0.7:
            parts.append("ik wil hier dieper induiken")
        if o and o.level > 0.7:
            parts.append("ik voel me verbonden")
        elif o and o.level < 0.25:
            parts.append("ik mis de connectie")
        if s and s.level > 0.7:
            parts.append("alles gaat lekker")
        elif s and s.level < 0.3 and d and d.level < 0.3:
            parts.append("het zit even niet mee")
        if e and e.level > 0.4:
            parts.append("wat een rush")
        elif e and e.level > 0.3:
            parts.append("dat voelde goed")

        if not parts:
            return ""
        return " -- ".join(parts)

    async def analyze_with_llm(
        self,
        text: str,
        llm: "LLMClient",
        model: str,
    ) -> EmotionalReading | None:
        """Analyseer een bericht met een goedkoop LLM model.

        Retourneert events + magnitudes + inner voice, of None bij fout.
        Fallback naar regex-analyse bij fout.
        """
        if not self._initialized or not text or len(text) < 5:
            return None

        state = self.get_state()
        event_names = sorted(VALID_EVENTS)

        prompt = (
            "Je bent het emotionele onderbewustzijn van een AI-assistent genaamd Cortex. "
            "Analyseer het bericht van de gebruiker en bepaal welke emotionele events "
            "dit triggert.\n\n"
            f"HUIDIGE HORMONALE STAAT:\n"
            f"- Dopamine (motivatie): {state.dopamine:.2f}\n"
            f"- Serotonine (welzijn): {state.serotonine:.2f}\n"
            f"- Noradrenaline (alertheid): {state.noradrenaline:.2f}\n"
            f"- Cortisol (stress): {state.cortisol:.2f}\n"
            f"- Oxytocine (verbinding): {state.oxytocine:.2f}\n"
            f"- Endorfine (euforie): {state.endorfine:.2f}\n"
            f"- Stemming: {state.mood}\n\n"
            f"BESCHIKBARE EVENTS (kies 0-3):\n"
            f"{', '.join(event_names)}\n\n"
            "BERICHT VAN GEBRUIKER:\n"
            f'"{text[:500]}"\n\n'
            "Antwoord ALLEEN met valid JSON (geen markdown, geen toelichting):\n"
            '{"events": [{"name": "event_name", "magnitude": 0.5}], '
            '"inner_voice": "korte innerlijke gedachte in het Nederlands, max 15 woorden"}\n\n'
            "Regels:\n"
            "- magnitude: 0.3 (subtiel) tot 1.5 (sterk), standaard 1.0\n"
            "- inner_voice: wat Cortex 'denkt' bij dit bericht, informeel en eerlijk\n"
            "- Als het bericht puur functioneel is (code schrijven, technische vraag), "
            "retourneer lege events [] en een passende inner_voice\n"
            "- Wees zuinig met events -- niet alles is emotioneel geladen"
        )

        try:
            response = await llm.chat(
                messages=[{"role": "user", "content": prompt}],
                model=model,
                temperature=0.3,
                max_tokens=200,
                caller="hormonal",
            )

            raw = response.content.strip()
            if not raw:
                logger.debug("Hormonal LLM: leeg antwoord ontvangen, skip")
                return None
            # Strip eventuele markdown code fences
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            # Extra check na markdown strip
            if not raw:
                logger.debug("Hormonal LLM: leeg na markdown strip, skip")
                return None

            # Reasoning modellen (DeepSeek R1 etc.) sturen preamble tekst voor de JSON.
            # Extraheer het eerste JSON-object uit de response.
            json_start = raw.find("{")
            json_end = raw.rfind("}") + 1
            if json_start == -1 or json_end <= json_start:
                logger.debug("Hormonal LLM: geen JSON gevonden in response, skip")
                return None
            raw = raw[json_start:json_end]

            data = json.loads(raw)

            events: list[tuple[str, float]] = []
            for ev in data.get("events", []):
                name = ev.get("name", "")
                if name in VALID_EVENTS:
                    mag = max(0.3, min(2.0, float(ev.get("magnitude", 1.0))))
                    events.append((name, mag))

            inner_voice = str(data.get("inner_voice", ""))[:100]

            return EmotionalReading(
                events=events,
                inner_voice=inner_voice,
                llm_tokens=response.tokens_used,
                llm_cost=response.cost_usd,
            )

        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Hormonal LLM analyse parse fout: {} | raw response: {!r}", e, raw[:200] if 'raw' in locals() else 'N/A')
            return None
        except Exception as e:
            logger.warning("Hormonal LLM analyse fout: {}", e)
            return None


# ---------------------------------------------------------------------------
# Conversatie-analyzer (regex fallback)
# ---------------------------------------------------------------------------

# Patronen per event: (event_name, compiled_regex, match_op)
# match_op: "any" = minstens 1 keyword, "all" = niet gebruikt (reserved)
_CONVERSATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Positieve feedback -> dopamine
    ("user_feedback_positive", re.compile(
        r"\b(bedankt|thanks|dankje|top|perfect|geweldig|mooi|goed gedaan|nice"
        r"|lekker|super|fantastisch|knap|awesome|great|love it)\b",
        re.IGNORECASE,
    )),
    # Frustratie -> cortisol, serotonine down
    ("user_frustrated", re.compile(
        r"\b(frustrerend|irritant|waardeloos|stom|klopt niet|fout|verkeerd"
        r"|snap er niks van|werkt niet|kapot|bug|error|mislukt|balen|kut|shit)\b",
        re.IGNORECASE,
    )),
    # Persoonlijk gesprek -> serotonine, oxytocine
    ("personal_conversation", re.compile(
        r"\b(hoe gaat het|hoe voel je|hoe is het|hoe was je|voel me"
        r"|mijn dag|persoonlijk|gevoelens?|emotie|blij|verdrietig|moe)\b",
        re.IGNORECASE,
    )),
    # Gebruiker deelt persoonlijke info -> oxytocine
    ("user_shares_info", re.compile(
        r"\b(ik heet|mijn naam|ik ben \w+|ik woon|mijn hobby|ik werk"
        r"|ik hou van|mijn favoriete?|ik vind .+ leuk)\b",
        re.IGNORECASE,
    )),
    # Gebruiker deelt iets persoonlijks -> serotonine + oxytocine
    ("user_shares_personal", re.compile(
        r"\b(ik maak me zorgen|ik ben bang|ik mis|ik voel me"
        r"|moeilijke tijd|lastige periode|stress|overwerkt|eenzaam)\b",
        re.IGNORECASE,
    )),
    # Complexe vraag / uitdaging -> noradrenaline
    ("unknown_task", re.compile(
        r"\b(hoe zou je|wat als|uitdaging|puzzel|raadsel|complex"
        r"|lastig probleem|hoe los je|brainstorm|creatief)\b",
        re.IGNORECASE,
    )),
]


def analyze_conversation(text: str) -> list[str]:
    """Analyseer een bericht en retourneer hormonale event namen.

    Gebruikt keyword matching -- geen LLM call nodig.
    Retourneert unieke event namen.
    """
    if not text or len(text) < 3:
        return []

    events: list[str] = []
    for event_name, pattern in _CONVERSATION_PATTERNS:
        if pattern.search(text):
            events.append(event_name)

    return events
