"""Tests voor skill restrictions per TrustLevel (Fase 3.2)."""

from __future__ import annotations

from cortexbot.models.skills import Skill, SkillTrigger


def _make_skill(skill_id: str, command: str, min_trust: str = "owner") -> Skill:
    return Skill(
        id=skill_id,
        name=skill_id,
        trigger=SkillTrigger(command=command),
        prompt_template=f"Skill {skill_id}: {{user_input}}",
        min_trust_level=min_trust,
    )


class TestSkillTrustLevel:
    """Test dat skills correct gefilterd worden op trust level."""

    def test_skill_model_default_trust(self) -> None:
        skill = Skill(id="test", name="test")
        assert skill.min_trust_level == "owner"

    def test_skill_from_dict_with_trust(self) -> None:
        data = {
            "id": "help",
            "name": "Help",
            "min_trust_level": "external",
            "trigger": {"command": "/help"},
            "prompt_template": "Help: {user_input}",
        }
        skill = Skill.from_dict(data)
        assert skill.min_trust_level == "external"

    def test_skill_from_dict_default_trust(self) -> None:
        data = {"id": "deploy", "name": "Deploy", "trigger": {"command": "/deploy"}}
        skill = Skill.from_dict(data)
        assert skill.min_trust_level == "owner"


class TestSkillRegistryMatching:
    """Test de trust-level-aware skill matching in SkillRegistry."""

    def _make_registry(self, skills: list[Skill]):
        from cortexbot.brain.skills import SkillRegistry
        from pathlib import Path
        reg = SkillRegistry(Path("/tmp/nonexistent"))
        reg._skills = {s.id: s for s in skills}
        return reg

    def test_owner_sees_owner_skill(self) -> None:
        reg = self._make_registry([_make_skill("deploy", "/deploy", "owner")])
        assert reg.match("/deploy", trust_level="owner") is not None

    def test_trusted_cannot_see_owner_skill(self) -> None:
        reg = self._make_registry([_make_skill("deploy", "/deploy", "owner")])
        assert reg.match("/deploy", trust_level="trusted") is None

    def test_external_cannot_see_owner_skill(self) -> None:
        reg = self._make_registry([_make_skill("deploy", "/deploy", "owner")])
        assert reg.match("/deploy", trust_level="external") is None

    def test_trusted_sees_trusted_skill(self) -> None:
        reg = self._make_registry([_make_skill("status", "/status", "trusted")])
        assert reg.match("/status", trust_level="trusted") is not None

    def test_owner_sees_trusted_skill(self) -> None:
        reg = self._make_registry([_make_skill("status", "/status", "trusted")])
        assert reg.match("/status", trust_level="owner") is not None

    def test_external_cannot_see_trusted_skill(self) -> None:
        reg = self._make_registry([_make_skill("status", "/status", "trusted")])
        assert reg.match("/status", trust_level="external") is None

    def test_external_sees_external_skill(self) -> None:
        reg = self._make_registry([_make_skill("help", "/help", "external")])
        assert reg.match("/help", trust_level="external") is not None

    def test_owner_sees_external_skill(self) -> None:
        reg = self._make_registry([_make_skill("help", "/help", "external")])
        assert reg.match("/help", trust_level="owner") is not None

    def test_mixed_skills_correct_filtering(self) -> None:
        """Bij meerdere skills worden alleen toegankelijke gematcht."""
        skills = [
            _make_skill("deploy", "/deploy", "owner"),
            _make_skill("status", "/status", "trusted"),
            _make_skill("help", "/help", "external"),
        ]
        reg = self._make_registry(skills)

        # EXTERNAL ziet alleen /help
        assert reg.match("/deploy", trust_level="external") is None
        assert reg.match("/status", trust_level="external") is None
        assert reg.match("/help", trust_level="external") is not None

        # TRUSTED ziet /status en /help
        assert reg.match("/deploy", trust_level="trusted") is None
        assert reg.match("/status", trust_level="trusted") is not None
        assert reg.match("/help", trust_level="trusted") is not None

        # OWNER ziet alles
        assert reg.match("/deploy", trust_level="owner") is not None
        assert reg.match("/status", trust_level="owner") is not None
        assert reg.match("/help", trust_level="owner") is not None

    def test_no_match_returns_none(self) -> None:
        reg = self._make_registry([_make_skill("deploy", "/deploy", "owner")])
        assert reg.match("/unknown", trust_level="owner") is None
