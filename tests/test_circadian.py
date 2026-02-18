"""Tests voor het circadiane ritme systeem."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
import yaml

from cortexbot.brain.circadian import CircadianSystem, Phase


# --- Helpers ---


def _write_config(tmp_path: Path, data: dict) -> Path:
    config_path = tmp_path / "circadian.yaml"
    config_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    return config_path


def _default_config() -> dict:
    return {
        "timezone": "Europe/Amsterdam",
        "phases": [
            {
                "id": "nacht",
                "window": "18:00-08:00",
                "days": ["mon", "tue", "wed", "thu", "fri"],
                "label": "Nacht",
                "description": "Geen klantcontact.",
                "restrictions": ["no_client_messaging"],
            },
            {
                "id": "ochtend",
                "window": "08:00-10:00",
                "days": ["mon", "tue", "wed", "thu", "fri"],
                "label": "Ochtend",
                "description": "Email checks.",
                "restrictions": [],
            },
            {
                "id": "focus",
                "window": "10:00-17:00",
                "days": ["mon", "tue", "wed", "thu", "fri"],
                "label": "Focus",
                "description": "Deep work.",
                "restrictions": [],
            },
            {
                "id": "afrondend",
                "window": "17:00-18:00",
                "days": ["mon", "tue", "wed", "thu", "fri"],
                "label": "Afrondend",
                "description": "Wrap-up.",
                "restrictions": [],
            },
            {
                "id": "weekend",
                "window": "00:00-23:59",
                "days": ["sat", "sun"],
                "label": "Weekend",
                "description": "Geen werk.",
                "restrictions": ["no_client_messaging", "no_work"],
            },
        ],
    }


@pytest.fixture
def system(tmp_path: Path) -> CircadianSystem:
    config_path = _write_config(tmp_path, _default_config())
    return CircadianSystem(config_path)


# --- Phase detectie ---


class TestPhaseDetection:
    def test_weekday_morning(self, system: CircadianSystem) -> None:
        # Dinsdag 09:00
        now = datetime(2026, 2, 17, 9, 0)  # dinsdag
        phase = system.get_current_phase(now)
        assert phase is not None
        assert phase.id == "ochtend"

    def test_weekday_focus(self, system: CircadianSystem) -> None:
        # Woensdag 14:00
        now = datetime(2026, 2, 18, 14, 0)  # woensdag
        phase = system.get_current_phase(now)
        assert phase is not None
        assert phase.id == "focus"

    def test_weekday_afrondend(self, system: CircadianSystem) -> None:
        # Donderdag 17:30
        now = datetime(2026, 2, 19, 17, 30)  # donderdag
        phase = system.get_current_phase(now)
        assert phase is not None
        assert phase.id == "afrondend"

    def test_weekday_night_evening(self, system: CircadianSystem) -> None:
        # Maandag 22:00 -> nacht fase
        now = datetime(2026, 2, 16, 22, 0)  # maandag
        phase = system.get_current_phase(now)
        assert phase is not None
        assert phase.id == "nacht"

    def test_weekday_night_early_morning(self, system: CircadianSystem) -> None:
        # Woensdag 03:00 -> nacht fase (middernacht-overgang)
        now = datetime(2026, 2, 18, 3, 0)  # woensdag
        phase = system.get_current_phase(now)
        assert phase is not None
        assert phase.id == "nacht"

    def test_weekend(self, system: CircadianSystem) -> None:
        # Zaterdag 14:00
        now = datetime(2026, 2, 21, 14, 0)  # zaterdag
        phase = system.get_current_phase(now)
        assert phase is not None
        assert phase.id == "weekend"

    def test_weekend_midnight(self, system: CircadianSystem) -> None:
        # Zondag 00:01
        now = datetime(2026, 2, 22, 0, 1)  # zondag
        phase = system.get_current_phase(now)
        assert phase is not None
        assert phase.id == "weekend"


# --- Middernacht-overgang ---


class TestMidnightCrossing:
    def test_window_18_to_08_at_23(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 16, 23, 0)  # maandag 23:00
        assert system.get_current_phase(now).id == "nacht"

    def test_window_18_to_08_at_07(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 17, 7, 0)  # dinsdag 07:00
        assert system.get_current_phase(now).id == "nacht"

    def test_window_18_to_08_at_08(self, system: CircadianSystem) -> None:
        # 08:00 is grens -> ochtend start
        now = datetime(2026, 2, 17, 8, 0)  # dinsdag 08:00
        assert system.get_current_phase(now).id == "ochtend"

    def test_in_window_static(self) -> None:
        # Direct test van _in_window
        assert CircadianSystem._in_window("18:00-08:00", 23 * 60) is True  # 23:00
        assert CircadianSystem._in_window("18:00-08:00", 3 * 60) is True  # 03:00
        assert CircadianSystem._in_window("18:00-08:00", 8 * 60) is False  # 08:00 (grens)
        assert CircadianSystem._in_window("18:00-08:00", 12 * 60) is False  # 12:00
        assert CircadianSystem._in_window("18:00-08:00", 18 * 60) is True  # 18:00 (start)


# --- Restrictions ---


class TestRestrictions:
    def test_no_client_messaging_night(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 16, 22, 0)  # maandag nacht
        assert system.has_restriction("no_client_messaging", now) is True

    def test_no_restriction_focus(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 17, 14, 0)  # dinsdag focus
        assert system.has_restriction("no_client_messaging", now) is False

    def test_weekend_has_no_work(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 21, 12, 0)  # zaterdag
        assert system.has_restriction("no_work", now) is True
        assert system.has_restriction("no_client_messaging", now) is True

    def test_no_restriction_when_no_phase(self, tmp_path: Path) -> None:
        # Lege config -> geen fase -> geen restrictie
        config_path = _write_config(tmp_path, {"phases": []})
        system = CircadianSystem(config_path)
        assert system.has_restriction("no_client_messaging") is False


# --- Phase match (voor hypothalamus) ---


class TestPhaseMatch:
    def test_match_allowed(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 17, 9, 0)  # ochtend
        match, reason = system.check_phase_match("ochtend,focus", now)
        assert match is True
        assert reason == ""

    def test_no_match(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 16, 22, 0)  # nacht
        match, reason = system.check_phase_match("ochtend,focus,afrondend", now)
        assert match is False
        assert "nacht" in reason

    def test_match_weekend(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 21, 12, 0)  # weekend
        match, _ = system.check_phase_match("weekend,nacht", now)
        assert match is True

    def test_no_phases_configured(self, tmp_path: Path) -> None:
        config_path = _write_config(tmp_path, {"phases": []})
        system = CircadianSystem(config_path)
        match, _ = system.check_phase_match("ochtend,focus")
        assert match is True  # Geen config -> permissief


# --- Prompt context ---


class TestPromptContext:
    def test_focus_context(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 17, 14, 0)  # dinsdag focus
        ctx = system.get_prompt_context(now)
        assert "Focus" in ctx
        assert "DAGRITME" in ctx
        assert "Restricties" not in ctx  # focus heeft geen restricties

    def test_night_context_has_restrictions(self, system: CircadianSystem) -> None:
        now = datetime(2026, 2, 16, 22, 0)  # nacht
        ctx = system.get_prompt_context(now)
        assert "Restricties" in ctx
        assert "klantberichten" in ctx.lower()

    def test_empty_when_no_phase(self, tmp_path: Path) -> None:
        config_path = _write_config(tmp_path, {"phases": []})
        system = CircadianSystem(config_path)
        assert system.get_prompt_context() == ""


# --- CRUD operaties ---


class TestCRUD:
    def test_add_phase(self, system: CircadianSystem) -> None:
        new_phase = Phase(
            id="lunch",
            window="12:00-13:00",
            days=["mon", "tue", "wed", "thu", "fri"],
            label="Lunch",
            description="Lunchpauze.",
            restrictions=[],
        )
        system.add_phase(new_phase)
        assert any(p.id == "lunch" for p in system.phases)

    def test_add_duplicate_raises(self, system: CircadianSystem) -> None:
        new_phase = Phase(
            id="nacht",
            window="22:00-06:00",
            days=["mon"],
            label="Nacht2",
        )
        with pytest.raises(ValueError, match="bestaat al"):
            system.add_phase(new_phase)

    def test_update_phase(self, system: CircadianSystem) -> None:
        updated = system.update_phase("ochtend", label="Vroege ochtend", window="07:00-10:00")
        assert updated.label == "Vroege ochtend"
        assert updated.window == "07:00-10:00"
        # Persistentie check
        system.load()
        reloaded = next(p for p in system.phases if p.id == "ochtend")
        assert reloaded.label == "Vroege ochtend"

    def test_update_nonexistent_raises(self, system: CircadianSystem) -> None:
        with pytest.raises(ValueError, match="niet gevonden"):
            system.update_phase("nonexistent", label="Test")

    def test_delete_phase(self, system: CircadianSystem) -> None:
        count_before = len(system.phases)
        system.delete_phase("afrondend")
        assert len(system.phases) == count_before - 1
        assert not any(p.id == "afrondend" for p in system.phases)

    def test_delete_nonexistent_raises(self, system: CircadianSystem) -> None:
        with pytest.raises(ValueError, match="niet gevonden"):
            system.delete_phase("nonexistent")

    def test_save_and_reload(self, system: CircadianSystem) -> None:
        system.add_phase(Phase(
            id="test",
            window="13:00-14:00",
            days=["fri"],
            label="Testfase",
        ))
        system.load()
        assert any(p.id == "test" for p in system.phases)


# --- Edge cases ---


class TestEdgeCases:
    def test_no_config_file(self, tmp_path: Path) -> None:
        system = CircadianSystem(tmp_path / "nonexistent.yaml")
        assert system.phases == []
        assert system.get_current_phase() is None
        assert system.has_restriction("no_work") is False

    def test_invalid_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "bad.yaml"
        config_path.write_text("not: [valid: yaml: content")
        system = CircadianSystem(config_path)
        # Moet niet crashen, gewoon lege fases
        assert system.phases == []

    def test_invalid_phase_skipped(self, tmp_path: Path) -> None:
        config = {
            "phases": [
                {"id": "good", "window": "09:00-17:00", "days": ["mon"], "label": "Good"},
                {"id": "bad", "window": "invalid", "days": ["mon"], "label": "Bad"},
            ],
        }
        config_path = _write_config(tmp_path, config)
        system = CircadianSystem(config_path)
        assert len(system.phases) == 1
        assert system.phases[0].id == "good"

    def test_invalid_day_rejected(self) -> None:
        with pytest.raises(ValueError, match="Ongeldige dag"):
            Phase(id="test", window="09:00-17:00", days=["monday"], label="Test")

    def test_invalid_restriction_rejected(self) -> None:
        with pytest.raises(ValueError, match="Onbekende restrictie"):
            Phase(
                id="test", window="09:00-17:00", days=["mon"],
                label="Test", restrictions=["invalid_restriction"],
            )

    def test_invalid_window_format_rejected(self) -> None:
        with pytest.raises(ValueError, match="Ongeldig window"):
            Phase(id="test", window="9am-5pm", days=["mon"], label="Test")

    def test_timezone_applied(self, tmp_path: Path) -> None:
        config = _default_config()
        config["timezone"] = "Europe/Amsterdam"
        config_path = _write_config(tmp_path, config)
        system = CircadianSystem(config_path)
        # Moet geen error geven, timezone wordt correct geladen
        assert system._timezone is not None

    def test_invalid_timezone_fallback(self, tmp_path: Path) -> None:
        config = _default_config()
        config["timezone"] = "Invalid/Timezone"
        config_path = _write_config(tmp_path, config)
        system = CircadianSystem(config_path)
        assert system._timezone is None  # Fallback naar lokale tijd


# --- Hypothalamus integratie ---


class TestHypothalamusIntegration:
    def test_circadian_condition_in_evaluator(self, system: CircadianSystem) -> None:
        from cortexbot.brain.hypothalamus import ConditionType, PurposeEvaluator

        evaluator = PurposeEvaluator(circadian=system)
        from cortexbot.brain.hypothalamus import PurposeCondition

        condition = PurposeCondition(type=ConditionType.CIRCADIAN_PHASE, value="ochtend,focus")

        # Ochtend -> match
        now = datetime(2026, 2, 17, 9, 0)
        match, _ = evaluator._check_condition(condition, now)
        assert match is True

        # Nacht -> geen match
        now = datetime(2026, 2, 16, 22, 0)
        match, reason = evaluator._check_condition(condition, now)
        assert match is False
        assert "nacht" in reason

    def test_evaluator_without_circadian(self) -> None:
        from cortexbot.brain.hypothalamus import ConditionType, PurposeCondition, PurposeEvaluator

        evaluator = PurposeEvaluator()  # Geen circadian systeem
        condition = PurposeCondition(type=ConditionType.CIRCADIAN_PHASE, value="ochtend,focus")

        # Zonder circadian systeem: altijd True (backward compatible)
        match, _ = evaluator._check_condition(condition, datetime(2026, 2, 16, 22, 0))
        assert match is True


# --- Management tool ---


class TestManageTool:
    @pytest.fixture
    def tool(self, system: CircadianSystem):
        from cortexbot.tools.circadian import ManageCircadian
        return ManageCircadian(system)

    async def test_status(self, tool) -> None:
        result = await tool.execute(action="status")
        assert "fases" in result.lower() or "fase" in result.lower()

    async def test_create(self, tool) -> None:
        result = await tool.execute(
            action="create", id="lunch", window="12:00-13:00",
            days=["mon", "tue"], label="Lunch",
        )
        assert "aangemaakt" in result

    async def test_create_invalid_id(self, tool) -> None:
        result = await tool.execute(action="create", id="INVALID!")
        assert "Ongeldig" in result

    async def test_edit(self, tool) -> None:
        result = await tool.execute(action="edit", id="ochtend", label="Nieuwe label")
        assert "bijgewerkt" in result

    async def test_delete(self, tool) -> None:
        result = await tool.execute(action="delete", id="afrondend")
        assert "verwijderd" in result

    async def test_reload(self, tool) -> None:
        result = await tool.execute(action="reload")
        assert "herladen" in result

    async def test_invalid_action(self, tool) -> None:
        result = await tool.execute(action="invalid")
        assert "Ongeldige actie" in result
