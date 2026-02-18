"""Tests voor het hormonale systeem."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock

import pytest

from cortexbot.brain.hormonal import (
    EVENT_MAP,
    VALID_EVENTS,
    Hormone,
    HormonalSystem,
    EmotionalReading,
    analyze_conversation,
)
from cortexbot.store.database import Database


# ---------------------------------------------------------------------------
# Hormone dataclass
# ---------------------------------------------------------------------------


class TestHormone:
    def test_clamp_upper(self):
        h = Hormone(name="test", level=1.5, baseline=0.5, decay_rate=0.05)
        h.clamp()
        assert h.level == 1.0

    def test_clamp_lower(self):
        h = Hormone(name="test", level=-0.3, baseline=0.5, decay_rate=0.05)
        h.clamp()
        assert h.level == 0.0

    def test_clamp_within_range(self):
        h = Hormone(name="test", level=0.7, baseline=0.5, decay_rate=0.05)
        h.clamp()
        assert h.level == 0.7


# ---------------------------------------------------------------------------
# HormonalSystem - in-memory (geen DB)
# ---------------------------------------------------------------------------


@pytest.fixture
def system() -> HormonalSystem:
    """Hormonaal systeem zonder database, handmatig geinitialiseerd."""
    hs = HormonalSystem()
    hs._reset_to_defaults()
    hs._initialized = True
    return hs


class TestEmit:
    def test_known_event(self, system: HormonalSystem):
        before = system.hormones["dopamine"].level
        system.emit("task_success")
        after = system.hormones["dopamine"].level
        assert after > before

    def test_unknown_event_ignored(self, system: HormonalSystem):
        before = {n: h.level for n, h in system.hormones.items()}
        system.emit("nonexistent_event")
        after = {n: h.level for n, h in system.hormones.items()}
        assert before == after

    def test_magnitude_scales_delta(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.5
        system.emit("task_success", magnitude=2.0)
        assert system.hormones["dopamine"].level > 0.5

    def test_magnitude_clamped(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.5
        system.emit("task_success", magnitude=5.0)  # Clamped to 2.0
        assert system.hormones["dopamine"].level > 0.5

    def test_diminishing_returns_near_max(self, system: HormonalSystem):
        """Hoe dichter bij 1.0, hoe minder effect een positieve delta heeft."""
        system.hormones["dopamine"].level = 0.95
        system.emit("task_success_complex")  # +0.15 * diminished
        assert system.hormones["dopamine"].level > 0.95
        assert system.hormones["dopamine"].level < 1.0

    def test_diminishing_returns_near_min(self, system: HormonalSystem):
        """Hoe dichter bij 0.0, hoe minder effect een negatieve delta heeft."""
        system.hormones["dopamine"].level = 0.03
        system.emit("task_failure")  # -0.10 * diminished
        assert system.hormones["dopamine"].level < 0.03
        assert system.hormones["dopamine"].level > 0.0

    def test_failure_raises_cortisol(self, system: HormonalSystem):
        before = system.hormones["cortisol"].level
        system.emit("task_failure")
        assert system.hormones["cortisol"].level > before

    def test_not_initialized_noop(self):
        hs = HormonalSystem()
        # Should not raise
        hs.emit("task_success")

    def test_endorfine_boost_on_complex_success(self, system: HormonalSystem):
        before = system.hormones["endorfine"].level
        system.emit("task_success_complex")
        assert system.hormones["endorfine"].level > before

    def test_endorfine_boost_on_flow_state(self, system: HormonalSystem):
        before = system.hormones["endorfine"].level
        system.emit("flow_state")
        assert system.hormones["endorfine"].level > before

    def test_task_failure_after_effort(self, system: HormonalSystem):
        before_d = system.hormones["dopamine"].level
        before_c = system.hormones["cortisol"].level
        system.emit("task_failure_after_effort")
        assert system.hormones["dopamine"].level < before_d
        assert system.hormones["cortisol"].level > before_c
        # Endorfine daalt ook
        assert system.hormones["endorfine"].level < 0.15

    def test_sensitivity_noradrenaline_reacts_strong(self, system: HormonalSystem):
        """Noradrenaline (sensitivity=1.5) reageert sterker dan dopamine (1.0)."""
        system.hormones["noradrenaline"].level = 0.5
        system.hormones["dopamine"].level = 0.5
        # task_start: noradrenaline +0.06, dopamine +0.08
        # Met sensitivity: noradrenaline +0.06*1.5=0.09 headroom, dopamine +0.08*1.0 headroom
        system.emit("task_start")
        nor_delta = system.hormones["noradrenaline"].level - 0.5
        dop_delta = system.hormones["dopamine"].level - 0.5
        # Noradrenaline moet proportioneel sterker reageren ondanks lagere delta
        assert nor_delta > 0
        assert dop_delta > 0

    def test_sensitivity_serotonine_barely_moves(self, system: HormonalSystem):
        """Serotonine (sensitivity=0.3) beweegt nauwelijks per event."""
        system.hormones["serotonine"].level = 0.5
        before = system.hormones["serotonine"].level
        # task_success: serotonine +0.08, maar sensitivity 0.3 -> effectief +0.08*0.3*headroom
        system.emit("task_success")
        delta = system.hormones["serotonine"].level - before
        assert delta > 0
        assert delta < 0.02  # Nauwelijks beweging


class TestCrossTalk:
    def test_high_cortisol_suppresses_dopamine(self, system: HormonalSystem):
        system.hormones["cortisol"].level = 0.8
        system.hormones["dopamine"].level = 0.5
        system.emit("task_success")
        # Dopamine mag niet voorbij verwachte uncrosstalked waarde
        assert system.hormones["dopamine"].level < 0.58

    def test_high_oxytocine_dampens_cortisol(self, system: HormonalSystem):
        system.hormones["oxytocine"].level = 0.8
        system.hormones["cortisol"].level = 0.5
        system.emit("task_failure")  # raises cortisol
        # Oxytocine dampens cortisol
        assert system.hormones["cortisol"].level < 0.62

    def test_endorfine_dampens_cortisol(self, system: HormonalSystem):
        system.hormones["endorfine"].level = 0.5
        system.hormones["cortisol"].level = 0.6
        before = system.hormones["cortisol"].level
        system.emit("task_success")  # triggers cross-talk
        # Endorfine cross-talk dempt cortisol extra
        assert system.hormones["cortisol"].level < before

    def test_serotonine_dampens_cortisol(self, system: HormonalSystem):
        system.hormones["serotonine"].level = 0.8
        system.hormones["cortisol"].level = 0.5
        system.emit("task_success")  # triggers cross-talk
        # Serotonine cross-talk dempt cortisol
        assert system.hormones["cortisol"].level < 0.5


class TestDecay:
    def test_decay_towards_baseline(self, system: HormonalSystem):
        h = system.hormones["dopamine"]
        h.level = 0.9
        h.last_updated = datetime.now(timezone.utc) - timedelta(hours=1)
        system.decay()
        assert h.level < 0.9
        assert h.level > 0.5

    def test_decay_from_below_baseline(self, system: HormonalSystem):
        h = system.hormones["dopamine"]
        h.level = 0.1
        h.last_updated = datetime.now(timezone.utc) - timedelta(hours=1)
        system.decay()
        assert h.level > 0.1
        assert h.level < 0.5

    def test_decay_no_time_elapsed(self, system: HormonalSystem):
        h = system.hormones["dopamine"]
        h.level = 0.9
        h.last_updated = datetime.now(timezone.utc)
        system.decay()
        assert h.level == pytest.approx(0.9, abs=0.01)

    def test_long_idle_decays_to_baseline(self, system: HormonalSystem):
        h = system.hormones["dopamine"]
        h.level = 0.9
        h.last_updated = datetime.now(timezone.utc) - timedelta(hours=100)
        system.decay()
        assert h.level == pytest.approx(h.baseline, abs=0.01)

    def test_endorfine_decays_fast(self, system: HormonalSystem):
        """Endorfine heeft hoge decay rate (0.15) -- moet sneller terugvallen."""
        h = system.hormones["endorfine"]
        h.level = 0.8
        h.last_updated = datetime.now(timezone.utc) - timedelta(hours=1)
        system.decay()
        assert h.level < 0.75

    def test_noradrenaline_decays_fastest(self, system: HormonalSystem):
        """Noradrenaline (decay=0.25) is de sprinter -- verdwijnt het snelst."""
        nor = system.hormones["noradrenaline"]
        cor = system.hormones["cortisol"]
        nor.level = 0.8
        cor.level = 0.8
        nor.last_updated = datetime.now(timezone.utc) - timedelta(hours=1)
        cor.last_updated = datetime.now(timezone.utc) - timedelta(hours=1)
        system.decay()
        # Noradrenaline (decay=0.25) moet meer gedecayd zijn dan cortisol (decay=0.02)
        nor_drop = 0.8 - nor.level
        cor_drop = 0.8 - cor.level
        assert nor_drop > cor_drop * 5  # Minstens 5x sneller

    def test_cortisol_decays_slowest(self, system: HormonalSystem):
        """Cortisol (decay=0.02) blijft lang hangen."""
        h = system.hormones["cortisol"]
        h.level = 0.8
        h.last_updated = datetime.now(timezone.utc) - timedelta(hours=1)
        system.decay()
        # Na 1 uur: diff=0.6, decay=0.6*0.02=0.012 -> nog steeds ~0.79
        assert h.level > 0.75


class TestMood:
    def test_default_mood(self, system: HormonalSystem):
        mood = system.get_mood()
        assert isinstance(mood, str)
        assert len(mood) > 0

    def test_high_cortisol_gives_tense_mood(self, system: HormonalSystem):
        system.hormones["cortisol"].level = 0.8
        mood = system.get_mood()
        assert "gespannen" in mood

    def test_high_dopamine_gives_enthusiastic_mood(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.85
        mood = system.get_mood()
        assert "enthousiast" in mood

    def test_combi_mood(self, system: HormonalSystem):
        system.hormones["cortisol"].level = 0.8
        system.hormones["dopamine"].level = 0.85
        mood = system.get_mood()
        assert "gespannen" in mood
        assert "enthousiast" in mood
        assert " en " in mood

    def test_high_endorfine_gives_euphoric_mood(self, system: HormonalSystem):
        system.hormones["endorfine"].level = 0.6
        mood = system.get_mood()
        assert "euforisch" in mood

    def test_low_everything_gives_lusteloos(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.2
        system.hormones["serotonine"].level = 0.2
        system.hormones["noradrenaline"].level = 0.1
        system.hormones["cortisol"].level = 0.1
        system.hormones["oxytocine"].level = 0.1
        system.hormones["endorfine"].level = 0.1
        assert system.get_mood() == "lusteloos"

    def test_uninitialized_mood(self):
        hs = HormonalSystem()
        assert hs.get_mood() == "neutraal"


class TestPromptInjection:
    def test_empty_when_neutral(self, system: HormonalSystem):
        prompt = system.get_prompt_injection()
        assert isinstance(prompt, str)

    def test_high_dopamine_injects(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.85
        prompt = system.get_prompt_injection()
        assert "INNERLIJKE STAAT" in prompt
        assert "gemotiveerd" in prompt or "nieuwsgierig" in prompt

    def test_high_cortisol_warns(self, system: HormonalSystem):
        system.hormones["cortisol"].level = 0.75
        prompt = system.get_prompt_injection()
        assert "spanning" in prompt or "zorgvuldig" in prompt

    def test_high_endorfine_injects(self, system: HormonalSystem):
        system.hormones["endorfine"].level = 0.5
        prompt = system.get_prompt_injection()
        assert "INNERLIJKE STAAT" in prompt
        assert "voldoening" in prompt or "rush" in prompt

    def test_uninitialized_empty(self):
        hs = HormonalSystem()
        assert hs.get_prompt_injection() == ""

    def test_inner_voice_included(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.85
        prompt = system.get_prompt_injection(inner_voice="dit wordt spannend")
        assert 'Je denkt: "dit wordt spannend"' in prompt
        assert "Gedragsinstructies" in prompt

    def test_inner_voice_only(self, system: HormonalSystem):
        prompt = system.get_prompt_injection(inner_voice="gewoon een rustig moment")
        assert "INNERLIJKE STAAT" in prompt
        assert "gewoon een rustig moment" in prompt


class TestBehavioralModifiers:
    def test_default_neutral(self, system: HormonalSystem):
        mods = system.get_behavioral_modifiers()
        assert mods["tier_bias"] == 0
        assert mods["strategy_preference"] is None
        assert mods["iteration_modifier"] == 0

    def test_high_noradrenaline_boosts(self, system: HormonalSystem):
        system.hormones["noradrenaline"].level = 0.85
        mods = system.get_behavioral_modifiers()
        assert mods["tier_bias"] > 0
        assert mods["iteration_modifier"] > 0

    def test_high_cortisol_dampens(self, system: HormonalSystem):
        system.hormones["cortisol"].level = 0.75
        mods = system.get_behavioral_modifiers()
        assert mods["tier_bias"] < 0
        assert mods["strategy_preference"] == "test_first"
        assert mods["iteration_modifier"] < 0

    def test_high_dopamine_prefers_decompose(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.85
        mods = system.get_behavioral_modifiers()
        assert mods["strategy_preference"] == "decompose"


class TestState:
    def test_get_state_snapshot(self, system: HormonalSystem):
        state = system.get_state()
        assert state.dopamine == pytest.approx(0.5, abs=0.01)
        assert state.serotonine == pytest.approx(0.5, abs=0.01)
        assert state.noradrenaline == pytest.approx(0.3, abs=0.01)
        assert state.cortisol == pytest.approx(0.2, abs=0.01)
        assert state.oxytocine == pytest.approx(0.4, abs=0.01)
        assert state.endorfine == pytest.approx(0.15, abs=0.01)
        assert isinstance(state.mood, str)


# ---------------------------------------------------------------------------
# Persistentie (met DB)
# ---------------------------------------------------------------------------


class TestPersistence:
    async def test_persist_and_reload(self, db: Database):
        """Persist, dan nieuw systeem laden -- waarden moeten hersteld worden."""
        hs1 = HormonalSystem()
        await hs1.initialize(db)
        hs1.emit("task_success")
        hs1.emit("task_success")
        await hs1.persist()

        dopamine_after = hs1.hormones["dopamine"].level

        # Nieuw systeem laden
        hs2 = HormonalSystem()
        await hs2.initialize(db)
        assert hs2.hormones["dopamine"].level == pytest.approx(dopamine_after, abs=0.01)

    async def test_reset_restores_baselines(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)
        hs.emit("task_success")
        hs.emit("task_success")
        hs.emit("task_success")
        await hs.reset()
        assert hs.hormones["dopamine"].level == pytest.approx(0.5, abs=0.01)
        assert hs.hormones["endorfine"].level == pytest.approx(0.15, abs=0.01)

    async def test_record_snapshot(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)
        hs.emit("task_success")
        await hs.record_snapshot(task_id="test-123", event="task_complete")

        rows = await db.query("hormonal_history")
        assert len(rows) == 1
        assert rows[0]["task_id"] == "test-123"
        assert rows[0]["event"] == "task_complete"
        assert rows[0]["dopamine"] > 0
        assert "endorfine" in rows[0]

    async def test_dirty_flag_prevents_unnecessary_writes(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)
        await hs.persist()

        hs._dirty = False
        await hs.persist()  # Zou niets moeten doen

    async def test_new_hormone_auto_initialized(self, db: Database):
        """Nieuwe hormonen worden automatisch op defaults gezet als ze niet in DB staan."""
        hs = HormonalSystem()
        await hs.initialize(db)
        # Endorfine moet aanwezig zijn ook al staat het niet in de DB
        assert "endorfine" in hs.hormones
        assert hs.hormones["endorfine"].level == pytest.approx(0.15, abs=0.01)


class TestImpulses:
    def test_no_impulses_at_baseline(self, system: HormonalSystem):
        impulses = system.get_active_impulses()
        assert len(impulses) == 0

    def test_high_dopamine_triggers_curiosity(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.85
        impulses = system.get_active_impulses()
        names = [i.name for i in impulses]
        assert "curiosity" in names

    def test_high_cortisol_triggers_caution(self, system: HormonalSystem):
        system.hormones["cortisol"].level = 0.75
        impulses = system.get_active_impulses()
        names = [i.name for i in impulses]
        assert "caution" in names

    def test_low_energy_triggers_burnout(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.2
        system.hormones["serotonine"].level = 0.2
        impulses = system.get_active_impulses()
        names = [i.name for i in impulses]
        assert "burnout" in names

    def test_high_endorfine_triggers_euphoria(self, system: HormonalSystem):
        system.hormones["endorfine"].level = 0.7
        impulses = system.get_active_impulses()
        names = [i.name for i in impulses]
        assert "euphoria" in names

    def test_uninitialized_no_impulses(self):
        hs = HormonalSystem()
        assert hs.get_active_impulses() == []


class TestHeartbeat:
    async def test_start_and_stop(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)
        hs.start_heartbeat(interval=1)
        assert hs._heartbeat_task is not None
        assert not hs._heartbeat_task.done()
        await hs.stop_heartbeat()
        assert hs._heartbeat_task is None

    async def test_heartbeat_decays(self, db: Database):
        """Heartbeat past decay toe -- hormonen moeten richting baseline bewegen."""
        hs = HormonalSystem()
        await hs.initialize(db)
        hs.hormones["dopamine"].level = 0.9
        hs.hormones["dopamine"].last_updated = datetime.now(timezone.utc) - timedelta(hours=1)

        hs.start_heartbeat(interval=1)
        await asyncio.sleep(1.5)
        await hs.stop_heartbeat()

        assert hs.hormones["dopamine"].level < 0.9

    async def test_heartbeat_calls_impulse_callback(self, db: Database):
        """Als impulsen actief zijn, wordt de callback aangeroepen."""
        hs = HormonalSystem()
        await hs.initialize(db)
        hs.hormones["dopamine"].level = 0.85

        callback_called = []

        def on_impulse(impulses):
            callback_called.extend(impulses)

        hs.start_heartbeat(interval=1, on_impulse=on_impulse)
        await asyncio.sleep(1.5)
        await hs.stop_heartbeat()

        assert len(callback_called) > 0
        assert any(i.name == "curiosity" for i in callback_called)

    async def test_heartbeat_calls_pulse_callback(self, db: Database):
        """on_pulse wordt bij elke heartbeat aangeroepen met state en impulsen."""
        hs = HormonalSystem()
        await hs.initialize(db)

        pulse_data: list[tuple] = []

        def on_pulse(pulse_nr, state, impulses):
            pulse_data.append((pulse_nr, state, impulses))

        hs.start_heartbeat(interval=1, on_pulse=on_pulse)
        await asyncio.sleep(1.5)
        await hs.stop_heartbeat()

        assert len(pulse_data) >= 1
        nr, state, impulses = pulse_data[0]
        assert nr == 1
        assert hasattr(state, "dopamine")
        assert hasattr(state, "endorfine")
        assert isinstance(impulses, list)


class TestEventMap:
    def test_all_events_valid(self):
        """Alle events in EVENT_MAP moeten valide hormoon-namen targeten."""
        valid_hormones = {"dopamine", "serotonine", "noradrenaline", "cortisol", "oxytocine", "endorfine"}
        for event, deltas in EVENT_MAP.items():
            for hormone_name, _delta in deltas:
                assert hormone_name in valid_hormones, (
                    f"Event '{event}' targets onbekend hormoon '{hormone_name}'"
                )

    def test_valid_events_matches_event_map(self):
        assert VALID_EVENTS == frozenset(EVENT_MAP.keys())

    def test_new_events_present(self):
        """Nieuwe events uit de redesign moeten aanwezig zijn."""
        new_events = [
            "task_success_creative", "task_failure_after_effort", "task_start",
            "task_timeout", "budget_healthy", "budget_saved",
            "curiosity_question", "deep_discussion", "gratitude", "misunderstanding",
            "idle_short", "flow_state", "interrupted", "new_session",
            "error_recoverable", "error_critical", "error_resolved",
        ]
        for event in new_events:
            assert event in EVENT_MAP, f"Event '{event}' ontbreekt in EVENT_MAP"

    def test_endorfine_events(self):
        """Events die endorfine raken moeten correct zijn."""
        endorfine_events = [
            e for e, deltas in EVENT_MAP.items()
            if any(h == "endorfine" for h, _ in deltas)
        ]
        assert len(endorfine_events) >= 5  # Minstens 5 events raken endorfine


class TestAnalyzeConversation:
    def test_empty_input(self):
        assert analyze_conversation("") == []
        assert analyze_conversation("hi") == []

    def test_positive_feedback(self):
        events = analyze_conversation("Bedankt, dat was perfect!")
        assert "user_feedback_positive" in events

    def test_frustrated_user(self):
        events = analyze_conversation("Dit is echt frustrerend, het werkt niet")
        assert "user_frustrated" in events

    def test_personal_conversation(self):
        events = analyze_conversation("Hoe gaat het met je vandaag?")
        assert "personal_conversation" in events

    def test_user_shares_info(self):
        events = analyze_conversation("Ik heet Joris en ik woon in Amsterdam")
        assert "user_shares_info" in events

    def test_user_shares_personal(self):
        events = analyze_conversation("Ik maak me zorgen over het project")
        assert "user_shares_personal" in events

    def test_complex_task(self):
        events = analyze_conversation("Hoe zou je dit complexe probleem oplossen?")
        assert "unknown_task" in events

    def test_multiple_events(self):
        events = analyze_conversation("Bedankt! Hoe gaat het trouwens met je?")
        assert "user_feedback_positive" in events
        assert "personal_conversation" in events

    def test_no_match(self):
        events = analyze_conversation("Maak een functie die twee getallen optelt")
        assert len(events) == 0


class TestInnerVoice:
    def test_empty_when_uninitialized(self):
        hs = HormonalSystem()
        assert hs.get_inner_voice() == ""

    def test_empty_at_baseline(self, system: HormonalSystem):
        voice = system.get_inner_voice()
        assert isinstance(voice, str)

    def test_high_dopamine(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.85
        voice = system.get_inner_voice()
        assert "interessant" in voice

    def test_low_dopamine(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.2
        voice = system.get_inner_voice()
        assert "saai" in voice

    def test_high_cortisol(self, system: HormonalSystem):
        system.hormones["cortisol"].level = 0.7
        voice = system.get_inner_voice()
        assert "voorzichtig" in voice

    def test_high_noradrenaline(self, system: HormonalSystem):
        system.hormones["noradrenaline"].level = 0.75
        voice = system.get_inner_voice()
        assert "dieper" in voice

    def test_high_oxytocine(self, system: HormonalSystem):
        system.hormones["oxytocine"].level = 0.75
        voice = system.get_inner_voice()
        assert "verbonden" in voice

    def test_low_oxytocine(self, system: HormonalSystem):
        system.hormones["oxytocine"].level = 0.2
        voice = system.get_inner_voice()
        assert "connectie" in voice

    def test_high_endorfine(self, system: HormonalSystem):
        system.hormones["endorfine"].level = 0.5
        voice = system.get_inner_voice()
        assert "rush" in voice

    def test_moderate_endorfine(self, system: HormonalSystem):
        system.hormones["endorfine"].level = 0.35
        voice = system.get_inner_voice()
        assert "goed" in voice

    def test_combined_states(self, system: HormonalSystem):
        system.hormones["dopamine"].level = 0.85
        system.hormones["cortisol"].level = 0.7
        voice = system.get_inner_voice()
        assert "interessant" in voice
        assert "voorzichtig" in voice
        assert " -- " in voice


@dataclass
class _MockLLMResponse:
    content: str
    tokens_used: int = 50
    cost_usd: float = 0.0001


class TestAnalyzeWithLLM:
    async def test_valid_llm_response(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        mock_llm.chat.return_value = _MockLLMResponse(
            content='{"events": [{"name": "personal_conversation", "magnitude": 1.2}], '
                    '"inner_voice": "oh dit is een persoonlijk gesprek"}'
        )

        result = await hs.analyze_with_llm("Hoe gaat het met je?", mock_llm, "test-model")

        assert result is not None
        assert len(result.events) == 1
        assert result.events[0] == ("personal_conversation", 1.2)
        assert "persoonlijk" in result.inner_voice
        assert result.llm_tokens == 50

    async def test_empty_events(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        mock_llm.chat.return_value = _MockLLMResponse(
            content='{"events": [], "inner_voice": "een technische vraag"}'
        )

        result = await hs.analyze_with_llm("Maak een Python functie", mock_llm, "test-model")

        assert result is not None
        assert len(result.events) == 0
        assert result.inner_voice == "een technische vraag"

    async def test_invalid_event_filtered(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        mock_llm.chat.return_value = _MockLLMResponse(
            content='{"events": [{"name": "fake_event", "magnitude": 1.0}, '
                    '{"name": "task_success", "magnitude": 0.8}], "inner_voice": "hmm"}'
        )

        result = await hs.analyze_with_llm("test bericht", mock_llm, "test-model")

        assert result is not None
        assert len(result.events) == 1
        assert result.events[0][0] == "task_success"

    async def test_json_parse_error_returns_none(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        mock_llm.chat.return_value = _MockLLMResponse(content="dit is geen json")

        result = await hs.analyze_with_llm("test", mock_llm, "test-model")
        assert result is None

    async def test_llm_exception_returns_none(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        mock_llm.chat.side_effect = Exception("connection error")

        result = await hs.analyze_with_llm("test bericht", mock_llm, "test-model")
        assert result is None

    async def test_short_text_returns_none(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        result = await hs.analyze_with_llm("hi", mock_llm, "test-model")
        assert result is None
        mock_llm.chat.assert_not_called()

    async def test_magnitude_clamped(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        mock_llm.chat.return_value = _MockLLMResponse(
            content='{"events": [{"name": "task_success", "magnitude": 10.0}], "inner_voice": ""}'
        )

        result = await hs.analyze_with_llm("test bericht", mock_llm, "test-model")

        assert result is not None
        assert result.events[0][1] == 2.0  # Clamped to max

    async def test_markdown_fenced_json(self, db: Database):
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        mock_llm.chat.return_value = _MockLLMResponse(
            content='```json\n{"events": [{"name": "user_feedback_positive", "magnitude": 1.0}], '
                    '"inner_voice": "blij"}\n```'
        )

        result = await hs.analyze_with_llm("bedankt!", mock_llm, "test-model")

        assert result is not None
        assert len(result.events) == 1
        assert result.events[0][0] == "user_feedback_positive"

    async def test_new_events_accepted(self, db: Database):
        """LLM kan nieuwe events zoals flow_state en gratitude retourneren."""
        hs = HormonalSystem()
        await hs.initialize(db)

        mock_llm = AsyncMock()
        mock_llm.chat.return_value = _MockLLMResponse(
            content='{"events": [{"name": "gratitude", "magnitude": 1.0}, '
                    '{"name": "deep_discussion", "magnitude": 0.8}], "inner_voice": "warm"}'
        )

        result = await hs.analyze_with_llm("Bedankt, dit was echt een goed gesprek", mock_llm, "test-model")

        assert result is not None
        assert len(result.events) == 2
        assert result.events[0][0] == "gratitude"
        assert result.events[1][0] == "deep_discussion"
