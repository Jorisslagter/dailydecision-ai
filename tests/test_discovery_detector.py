"""Tests voor brain/discovery.py en discovery-gerelateerde strategie fixes."""

from __future__ import annotations

from cortexbot.brain.discovery import DiscoveryResult, detect
from cortexbot.brain.strategies import TestFirst
from cortexbot.models.types import Task


# --- Discovery detector tests ---


class TestDiscoveryDetect:
    """Tests voor de detect() functie."""

    def test_high_confidence_doorzoek_src(self):
        result = detect("doorzoek src/ naar async functies")
        assert result.is_discovery
        assert result.confidence >= 0.7

    def test_high_confidence_vind_alle_functies(self):
        result = detect("vind alle async functies in de codebase")
        assert result.is_discovery
        assert result.confidence >= 0.7

    def test_high_confidence_toon_alle(self):
        result = detect("toon alle imports in src/cortexbot/")
        assert result.is_discovery
        assert result.confidence >= 0.7

    def test_high_confidence_zoek_in_bestanden(self):
        result = detect("zoek naar 'TODO' in alle bestanden")
        assert result.is_discovery
        assert result.confidence >= 0.7

    def test_high_confidence_welke_functies(self):
        result = detect("welke functies gebruiken asyncio?")
        assert result.is_discovery
        assert result.confidence >= 0.7

    def test_high_confidence_overzicht(self):
        result = detect("overzicht van alle endpoints")
        assert result.is_discovery
        assert result.confidence >= 0.7

    def test_medium_confidence_zoek_werkwoord_plus_target(self):
        result = detect("zoek de async functies")
        assert result.is_discovery
        assert result.confidence >= 0.7

    def test_not_discovery_fix_bug(self):
        result = detect("fix de bug in cli.py")
        assert not result.is_discovery

    def test_not_discovery_schrijf_functie(self):
        result = detect("schrijf een functie die bestanden zoekt")
        assert not result.is_discovery

    def test_not_discovery_implementeer(self):
        result = detect("implementeer een nieuwe zoekfunctie")
        assert not result.is_discovery

    def test_not_discovery_refactor(self):
        result = detect("refactor de zoeklogica in search.py")
        assert not result.is_discovery

    def test_not_discovery_test(self):
        result = detect("test de zoekfunctie in tools/search.py")
        assert not result.is_discovery

    def test_not_discovery_empty(self):
        result = detect("")
        assert not result.is_discovery
        assert result.confidence == 0.0

    def test_not_discovery_short(self):
        result = detect("hoi")
        assert not result.is_discovery

    def test_not_discovery_generic_question(self):
        result = detect("wat is het weer vandaag?")
        assert not result.is_discovery
        assert result.confidence == 0.0

    def test_exclude_takes_priority(self):
        """Als zowel zoek- als exclude-patronen matchen, wint exclude."""
        result = detect("fix de fout in de zoekfunctie")
        assert not result.is_discovery

    def test_result_dataclass(self):
        result = detect("doorzoek src/")
        assert isinstance(result, DiscoveryResult)
        assert hasattr(result, "is_discovery")
        assert hasattr(result, "confidence")


# --- Strategy false positive fix tests ---


class TestStrategyDiscoveryExclusion:
    """Tests dat discovery taken geen hoge TestFirst score krijgen."""

    def test_doorzoek_low_score(self):
        strategy = TestFirst()
        task = Task(description="doorzoek src/ naar async functies")
        assert strategy.should_use(task) <= 0.2

    def test_vind_alle_low_score(self):
        strategy = TestFirst()
        task = Task(description="vind alle classes in de codebase")
        assert strategy.should_use(task) <= 0.2

    def test_zoek_in_low_score(self):
        strategy = TestFirst()
        task = Task(description="zoek in de code naar TODO items")
        assert strategy.should_use(task) <= 0.2

    def test_toon_alle_low_score(self):
        strategy = TestFirst()
        task = Task(description="toon alle imports in brain/")
        assert strategy.should_use(task) <= 0.2

    def test_overzicht_low_score(self):
        strategy = TestFirst()
        task = Task(description="overzicht van alle endpoints")
        assert strategy.should_use(task) <= 0.2

    def test_fix_bug_still_high(self):
        """Regressie: fix/bug taken moeten nog steeds hoge score krijgen."""
        strategy = TestFirst()
        task = Task(description="fix de bug in de test suite")
        assert strategy.should_use(task) >= 0.6

    def test_implement_functie_still_medium(self):
        """Regressie: implementatie taken moeten medium score houden."""
        strategy = TestFirst()
        task = Task(description="implementeer deze functie")
        assert strategy.should_use(task) >= 0.5
