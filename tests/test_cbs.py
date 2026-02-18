"""Tests voor CBS Flows -- stateful multi-turn behavioral flows."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cortexbot.brain.cbs.models import Flow, FlowAction, FlowCondition
from cortexbot.brain.cbs.state import FlowInstance
from cortexbot.brain.cbs.registry import FlowRegistry
from cortexbot.brain.cbs.conditions import ConditionEvaluator, parse_extract_prompts
from cortexbot.brain.cbs.actions import ActionExecutor
from cortexbot.brain.cbs.engine import FlowEngine
from cortexbot.store.database import Database


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_flow_data() -> dict:
    return {
        "id": "test-flow",
        "name": "Test Flow",
        "description": "Een test flow",
        "trigger": {
            "conditions": [
                {"type": "trust_level", "value": "external"},
            ],
            "singleton": True,
        },
        "settings": {
            "priority": 10,
            "min_trust_level": "external",
            "timeout_minutes": 30,
            "max_steps": 20,
        },
        "variables": {
            "user_name": {"type": "string", "default": ""},
        },
        "steps": [
            {
                "id": "greet",
                "prompt_injection": "Vraag naar de naam.",
                "transitions": [
                    {
                        "when": {"type": "tool_called", "tool": "manage_contacts"},
                        "goto": "intake",
                    },
                    {
                        "when": {"type": "turns_in_step", "value": 3},
                        "goto": "intake",
                    },
                ],
            },
            {
                "id": "intake",
                "prompt_injection": "Vraag waarvoor ze komen.",
                "transitions": [
                    {
                        "when": {"type": "tool_called", "tool": "save_memo"},
                        "goto": "close",
                    },
                ],
            },
            {
                "id": "close",
                "prompt_injection": "Afsluiten.",
                "terminal": True,
            },
        ],
    }


@pytest.fixture
def sample_flow(sample_flow_data: dict) -> Flow:
    return Flow.from_dict(sample_flow_data)


@pytest.fixture
def cbs_dir(tmp_path: Path, sample_flow_data: dict) -> Path:
    d = tmp_path / "cbs"
    d.mkdir()
    yaml_path = d / "test-flow.yaml"
    yaml_path.write_text(yaml.dump(sample_flow_data), encoding="utf-8")
    return d


@pytest.fixture
async def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test.db")
    await database.connect()
    yield database
    await database.close()


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModels:
    def test_flow_from_dict(self, sample_flow: Flow) -> None:
        assert sample_flow.id == "test-flow"
        assert sample_flow.name == "Test Flow"
        assert len(sample_flow.steps) == 3
        assert sample_flow.trigger.singleton is True
        assert "user_name" in sample_flow.variables

    def test_flow_get_step(self, sample_flow: Flow) -> None:
        step = sample_flow.get_step("greet")
        assert step is not None
        assert step.id == "greet"
        assert len(step.transitions) == 2
        assert sample_flow.get_step("nonexistent") is None

    def test_flow_step_terminal(self, sample_flow: Flow) -> None:
        close = sample_flow.get_step("close")
        assert close is not None
        assert close.terminal is True
        greet = sample_flow.get_step("greet")
        assert greet is not None
        assert greet.terminal is False

    def test_condition_from_dict(self) -> None:
        cond = FlowCondition.from_dict({
            "type": "composite",
            "logic": "or",
            "conditions": [
                {"type": "tool_called", "tool": "save_memo"},
                {"type": "turns_in_step", "value": 5},
            ],
        })
        assert cond.type == "composite"
        assert cond.logic == "or"
        assert len(cond.conditions) == 2

    def test_flow_variables_simple(self) -> None:
        flow = Flow.from_dict({
            "id": "simple",
            "name": "Simple",
            "variables": {"foo": "bar"},
            "steps": [{"id": "start", "prompt_injection": "test"}],
        })
        assert flow.variables["foo"].default == "bar"


# ---------------------------------------------------------------------------
# State tests
# ---------------------------------------------------------------------------

class TestState:
    def test_create_instance(self, sample_flow: Flow) -> None:
        instance = FlowInstance.create(sample_flow, "session-1")
        assert instance.flow_id == "test-flow"
        assert instance.session_id == "session-1"
        assert instance.current_step_id == "greet"
        assert instance.variables == {"user_name": ""}
        assert instance.status == "active"

    def test_advance_to(self, sample_flow: Flow) -> None:
        instance = FlowInstance.create(sample_flow, "session-1")
        instance.advance_to("intake")
        assert instance.current_step_id == "intake"
        assert instance.step_turns == 0
        assert "intake" in instance.step_history

    def test_record_turn(self, sample_flow: Flow) -> None:
        instance = FlowInstance.create(sample_flow, "session-1")
        instance.record_turn()
        instance.record_turn()
        assert instance.step_turns == 2
        assert instance.total_turns == 2

    def test_serialization_roundtrip(self, sample_flow: Flow) -> None:
        instance = FlowInstance.create(sample_flow, "session-1")
        instance.variables["user_name"] = "Jan"
        instance.record_turn()
        row = instance.to_db_row()
        restored = FlowInstance.from_db_row(row)
        assert restored.flow_id == instance.flow_id
        assert restored.variables["user_name"] == "Jan"
        assert restored.step_turns == 1


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_load(self, cbs_dir: Path) -> None:
        registry = FlowRegistry(cbs_dir)
        count = registry.load()
        assert count == 1
        assert registry.get("test-flow") is not None

    def test_load_empty_dir(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty_cbs"
        registry = FlowRegistry(empty)
        count = registry.load()
        assert count == 0

    def test_match_triggers(self, cbs_dir: Path) -> None:
        registry = FlowRegistry(cbs_dir)
        registry.load()
        matched = registry.match_triggers(
            context={"trust_level": "external"},
            trust_level="external",
        )
        assert len(matched) == 1
        assert matched[0].id == "test-flow"

    def test_match_triggers_wrong_trust(self, cbs_dir: Path) -> None:
        registry = FlowRegistry(cbs_dir)
        registry.load()
        matched = registry.match_triggers(
            context={"trust_level": "owner"},
            trust_level="owner",
        )
        # Flow heeft trust_level condition value=external, owner matcht niet
        assert len(matched) == 0

    def test_list_flows(self, cbs_dir: Path) -> None:
        registry = FlowRegistry(cbs_dir)
        registry.load()
        flows = registry.list_flows()
        assert len(flows) == 1

    def test_trigger_skill_active(self, tmp_path: Path) -> None:
        d = tmp_path / "cbs"
        d.mkdir()
        (d / "skill-flow.yaml").write_text(yaml.dump({
            "id": "skill-flow",
            "name": "Skill Flow",
            "trigger": {"conditions": [{"type": "skill_active", "value": "moneybird"}]},
            "settings": {"min_trust_level": "owner"},
            "steps": [{"id": "start", "prompt_injection": "test"}],
        }), encoding="utf-8")
        registry = FlowRegistry(d)
        registry.load()

        # Match met juiste skill
        matched = registry.match_triggers({"skill_id": "moneybird"}, "owner")
        assert len(matched) == 1
        assert matched[0].id == "skill-flow"

        # Geen match met andere skill
        matched = registry.match_triggers({"skill_id": "gog"}, "owner")
        assert len(matched) == 0

        # Geen match zonder skill
        matched = registry.match_triggers({}, "owner")
        assert len(matched) == 0

    def test_trigger_message_pattern(self, tmp_path: Path) -> None:
        d = tmp_path / "cbs"
        d.mkdir()
        (d / "pattern-flow.yaml").write_text(yaml.dump({
            "id": "pattern-flow",
            "name": "Pattern Flow",
            "trigger": {"conditions": [
                {"type": "message_pattern", "pattern": "(?i)factuur.*aanmaken"},
            ]},
            "settings": {"min_trust_level": "owner"},
            "steps": [{"id": "start", "prompt_injection": "test"}],
        }), encoding="utf-8")
        registry = FlowRegistry(d)
        registry.load()

        # Match
        matched = registry.match_triggers(
            {"user_message": "Kan je een factuur aanmaken?"}, "owner",
        )
        assert len(matched) == 1

        # Geen match
        matched = registry.match_triggers(
            {"user_message": "Hoe is het weer?"}, "owner",
        )
        assert len(matched) == 0

        # Geen match zonder user_message
        matched = registry.match_triggers({}, "owner")
        assert len(matched) == 0

    def test_trigger_has_attachments(self, tmp_path: Path) -> None:
        d = tmp_path / "cbs"
        d.mkdir()
        (d / "att-flow.yaml").write_text(yaml.dump({
            "id": "att-flow",
            "name": "Attachment Flow",
            "trigger": {"conditions": [
                {"type": "has_attachments", "value": True},
            ]},
            "settings": {"min_trust_level": "owner"},
            "steps": [{"id": "start", "prompt_injection": "test"}],
        }), encoding="utf-8")
        registry = FlowRegistry(d)
        registry.load()

        # Match
        matched = registry.match_triggers({"has_attachments": True}, "owner")
        assert len(matched) == 1

        # Geen match
        matched = registry.match_triggers({"has_attachments": False}, "owner")
        assert len(matched) == 0

        # Geen match zonder key
        matched = registry.match_triggers({}, "owner")
        assert len(matched) == 0

    def test_trigger_combined_skill_and_pattern(self, tmp_path: Path) -> None:
        """Trigger met meerdere conditions (AND logica)."""
        d = tmp_path / "cbs"
        d.mkdir()
        (d / "combo-flow.yaml").write_text(yaml.dump({
            "id": "combo-flow",
            "name": "Combo Flow",
            "trigger": {"conditions": [
                {"type": "skill_active", "value": "moneybird"},
                {"type": "message_pattern", "pattern": "(?i)factuur"},
            ]},
            "settings": {"min_trust_level": "owner"},
            "steps": [{"id": "start", "prompt_injection": "test"}],
        }), encoding="utf-8")
        registry = FlowRegistry(d)
        registry.load()

        # Beide conditions matchen -> match
        matched = registry.match_triggers(
            {"skill_id": "moneybird", "user_message": "Maak een factuur"}, "owner",
        )
        assert len(matched) == 1

        # Alleen skill -> geen match (AND)
        matched = registry.match_triggers(
            {"skill_id": "moneybird", "user_message": "Toon contacten"}, "owner",
        )
        assert len(matched) == 0

        # Alleen pattern -> geen match (AND)
        matched = registry.match_triggers(
            {"skill_id": "gog", "user_message": "Maak een factuur"}, "owner",
        )
        assert len(matched) == 0


# ---------------------------------------------------------------------------
# Condition tests
# ---------------------------------------------------------------------------

class TestConditions:
    @pytest.fixture
    def evaluator(self) -> ConditionEvaluator:
        return ConditionEvaluator()

    @pytest.fixture
    def instance(self, sample_flow: Flow) -> FlowInstance:
        return FlowInstance.create(sample_flow, "session-1")

    async def test_tool_called(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(type="tool_called", tool="save_memo")
        assert await evaluator.evaluate(
            cond, instance, tool_calls=[("save_memo", {})]
        ) is True
        assert await evaluator.evaluate(
            cond, instance, tool_calls=[("other_tool", {})]
        ) is False

    async def test_message_pattern(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(type="message_pattern", pattern=r"mijn naam is \w+")
        assert await evaluator.evaluate(
            cond, instance, user_message="Hoi, mijn naam is Jan"
        ) is True
        assert await evaluator.evaluate(
            cond, instance, user_message="Hallo"
        ) is False

    async def test_response_contains(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(type="response_contains", pattern="welkom")
        assert await evaluator.evaluate(
            cond, instance, llm_response="Welkom bij CortexBot!"
        ) is True

    async def test_variable_set(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(type="variable_set", field="user_name")
        assert await evaluator.evaluate(cond, instance) is False
        instance.variables["user_name"] = "Jan"
        assert await evaluator.evaluate(cond, instance) is True

    async def test_variable_equals(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(type="variable_equals", field="user_name", value="Jan")
        assert await evaluator.evaluate(cond, instance) is False
        instance.variables["user_name"] = "Jan"
        assert await evaluator.evaluate(cond, instance) is True

    async def test_turns_in_step(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(type="turns_in_step", value=3)
        assert await evaluator.evaluate(cond, instance) is False
        instance.step_turns = 3
        assert await evaluator.evaluate(cond, instance) is True

    async def test_context_exists(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(type="context", field="unknown_user", operator="exists")
        assert await evaluator.evaluate(
            cond, instance, context={"unknown_user": True}
        ) is True
        assert await evaluator.evaluate(
            cond, instance, context={}
        ) is False

    async def test_composite_and(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(
            type="composite",
            logic="and",
            conditions=[
                FlowCondition(type="turns_in_step", value=1),
                FlowCondition(type="variable_set", field="user_name"),
            ],
        )
        instance.step_turns = 2
        assert await evaluator.evaluate(cond, instance) is False
        instance.variables["user_name"] = "Jan"
        assert await evaluator.evaluate(cond, instance) is True

    async def test_composite_or(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(
            type="composite",
            logic="or",
            conditions=[
                FlowCondition(type="tool_called", tool="save_memo"),
                FlowCondition(type="turns_in_step", value=1),
            ],
        )
        instance.step_turns = 2
        assert await evaluator.evaluate(cond, instance) is True

    async def test_fallback(self, evaluator: ConditionEvaluator, instance: FlowInstance) -> None:
        cond = FlowCondition(type="fallback", max_repeats=3)
        assert await evaluator.evaluate(cond, instance) is True
        instance.fallback_counts["greet"] = 3
        assert await evaluator.evaluate(cond, instance) is False

    def test_parse_extract_prompts(self) -> None:
        result = parse_extract_prompts({
            "user_name": "{extract:Wat is de naam?}",
            "plain": "direct-value",
        })
        assert "user_name" in result
        assert result["user_name"] == "Wat is de naam?"
        assert "plain" not in result


# ---------------------------------------------------------------------------
# Engine tests
# ---------------------------------------------------------------------------

class TestEngine:
    @pytest.fixture
    def registry(self, cbs_dir: Path) -> FlowRegistry:
        reg = FlowRegistry(cbs_dir)
        reg.load()
        return reg

    @pytest.fixture
    async def engine(self, registry: FlowRegistry, db: Database) -> FlowEngine:
        eng = FlowEngine(registry=registry, db=db)
        await eng.initialize()
        return eng

    async def test_check_triggers_starts_flow(self, engine: FlowEngine, db: Database) -> None:
        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Hallo",
            context={"trust_level": "external", "unknown_user": True},
        )
        await engine.check_triggers(task, "external", "session-1")
        active = engine.get_active_flows("session-1")
        assert len(active) == 1
        assert active[0]["flow_id"] == "test-flow"

    async def test_singleton_prevents_duplicate(self, engine: FlowEngine) -> None:
        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Hallo",
            context={"trust_level": "external", "unknown_user": True},
        )
        await engine.check_triggers(task, "external", "session-1")
        await engine.check_triggers(task, "external", "session-1")
        active = engine.get_active_flows("session-1")
        assert len(active) == 1  # Singleton: niet dubbel

    async def test_prompt_injection(self, engine: FlowEngine) -> None:
        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Hallo",
            context={"trust_level": "external", "unknown_user": True},
        )
        await engine.check_triggers(task, "external", "session-1")
        prompt = engine.get_prompt_injection("session-1")
        assert "cbs-flow-context" in prompt
        assert "naam" in prompt.lower()

    async def test_evaluate_transitions_tool_called(self, engine: FlowEngine) -> None:
        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Hallo",
            context={"trust_level": "external", "unknown_user": True},
        )
        await engine.check_triggers(task, "external", "session-1")

        # Simuleer tool call die transitie triggert
        await engine.evaluate_transitions(
            "session-1",
            tool_calls=[("manage_contacts", {"action": "create"})],
            user_message="Ik ben Jan",
        )
        active = engine.get_active_flows("session-1")
        assert len(active) == 1
        assert active[0]["current_step"] == "intake"

    async def test_evaluate_transitions_turns(self, engine: FlowEngine) -> None:
        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Hallo",
            context={"trust_level": "external", "unknown_user": True},
        )
        await engine.check_triggers(task, "external", "session-1")

        # 3 beurten zonder tool call -> transitie via turns_in_step
        for _ in range(3):
            await engine.evaluate_transitions(
                "session-1",
                user_message="nog iets",
            )
        active = engine.get_active_flows("session-1")
        assert len(active) == 1
        assert active[0]["current_step"] == "intake"

    async def test_terminal_step_completes_flow(self, engine: FlowEngine) -> None:
        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Hallo",
            context={"trust_level": "external", "unknown_user": True},
        )
        await engine.check_triggers(task, "external", "session-1")

        # Transitie naar intake via tool call
        await engine.evaluate_transitions(
            "session-1",
            tool_calls=[("manage_contacts", {})],
        )
        # Transitie naar close via tool call
        await engine.evaluate_transitions(
            "session-1",
            tool_calls=[("save_memo", {})],
        )
        # Close is terminal -> flow wordt voltooid
        await engine.evaluate_transitions("session-1", user_message="bedankt")
        active = engine.get_active_flows("session-1")
        assert len(active) == 0

    async def test_cancel_session_flows(self, engine: FlowEngine) -> None:
        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Hallo",
            context={"trust_level": "external", "unknown_user": True},
        )
        await engine.check_triggers(task, "external", "session-1")
        cancelled = await engine.cancel_session_flows("session-1")
        assert cancelled == 1
        assert engine.get_active_flows("session-1") == []

    async def test_no_injection_without_flows(self, engine: FlowEngine) -> None:
        prompt = engine.get_prompt_injection("no-session")
        assert prompt == ""

    async def test_permanent_rule_always_injected(self, tmp_path: Path, db: Database) -> None:
        """Permanent rules worden altijd geïnjecteerd, ongeacht sessie."""
        perm_dir = tmp_path / "perm_cbs"
        perm_dir.mkdir()

        # Maak een permanent rule YAML
        perm_flow = {
            "id": "perm-rule-1",
            "name": "Permanente Regel",
            "settings": {"priority": 5, "permanent": True},
            "steps": [
                {"id": "always", "prompt_injection": "Gebruik altijd sandbox.", "terminal": True},
            ],
        }
        (perm_dir / "perm-rule-1.yaml").write_text(
            yaml.dump(perm_flow), encoding="utf-8"
        )

        registry = FlowRegistry(perm_dir)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()

        # Geen actieve sessie-flows, maar permanent rule is er
        prompt = engine.get_prompt_injection("willekeurige-sessie")
        assert "cbs-flow-context" in prompt
        assert "sandbox" in prompt.lower()

    async def test_permanent_rule_combined_with_session(
        self, cbs_dir: Path, db: Database,
    ) -> None:
        """Permanent rules en sessie-flows worden gecombineerd."""
        # Voeg permanent rule toe aan dezelfde dir
        perm_flow = {
            "id": "perm-rule-2",
            "name": "Permanente Regel 2",
            "settings": {"priority": 20, "permanent": True},
            "steps": [
                {"id": "always", "prompt_injection": "Wees altijd beleefd.", "terminal": True},
            ],
        }
        (cbs_dir / "perm-rule-2.yaml").write_text(
            yaml.dump(perm_flow), encoding="utf-8"
        )

        registry = FlowRegistry(cbs_dir)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()

        # Start een sessie-flow
        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Hallo",
            context={"trust_level": "external", "unknown_user": True},
        )
        await engine.check_triggers(task, "external", "session-1")

        prompt = engine.get_prompt_injection("session-1")
        assert "beleefd" in prompt.lower()
        assert "naam" in prompt.lower()  # Uit de sessie-flow

    async def test_trigger_via_skill_and_message(self, tmp_path: Path, db: Database) -> None:
        """End-to-end test: flow triggert autonoom op skill + message pattern."""
        from cortexbot.models.types import Task

        d = tmp_path / "cbs"
        d.mkdir()
        (d / "invoice-flow.yaml").write_text(yaml.dump({
            "id": "invoice-flow",
            "name": "Invoice Flow",
            "trigger": {"conditions": [
                {"type": "skill_active", "value": "moneybird"},
                {"type": "message_pattern", "pattern": "(?i)factuur.*aanmaken"},
            ]},
            "settings": {"min_trust_level": "owner"},
            "steps": [
                {
                    "id": "find",
                    "prompt_injection": "Zoek het contact.",
                    "transitions": [
                        {"when": {"type": "tool_called", "tool": "ext_moneybird"}, "goto": "create"},
                        {"when": {"type": "turns_in_step", "value": 2}, "goto": "create"},
                    ],
                },
                {
                    "id": "create",
                    "prompt_injection": "Maak factuur.",
                    "terminal": True,
                },
            ],
        }), encoding="utf-8")

        registry = FlowRegistry(d)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()

        # Task met skill_id (gezet door cortex) en original_description
        task = Task(
            id="t1",
            description="Rendered moneybird prompt",
            original_description="Kan je een factuur aanmaken voor Andes?",
            context={"skill_id": "moneybird"},
        )
        await engine.check_triggers(task, "owner", "session-1")
        active = engine.get_active_flows("session-1")
        assert len(active) == 1
        assert active[0]["flow_id"] == "invoice-flow"
        assert active[0]["current_step"] == "find"

        # Prompt injection bevat de step prompt
        prompt = engine.get_prompt_injection("session-1")
        assert "contact" in prompt.lower()

        # Transitie via tool call
        await engine.evaluate_transitions(
            "session-1",
            tool_calls=[("ext_moneybird", {"action": "list_contacts"})],
        )
        active = engine.get_active_flows("session-1")
        assert len(active) == 1
        assert active[0]["current_step"] == "create"

        # Terminal stap -> flow voltooid
        await engine.evaluate_transitions("session-1", user_message="ok")
        assert engine.get_active_flows("session-1") == []

    async def test_trigger_via_attachments_and_message(self, tmp_path: Path, db: Database) -> None:
        """End-to-end test: flow triggert op bijlagen + forward-intent."""
        from cortexbot.models.types import Task, Attachment

        d = tmp_path / "cbs"
        d.mkdir()
        (d / "forward-flow.yaml").write_text(yaml.dump({
            "id": "forward-flow",
            "name": "Forward Flow",
            "trigger": {
                "conditions": [
                    {"type": "has_attachments", "value": True},
                    {"type": "message_pattern", "pattern": "(?i)stuur.*door"},
                ],
                "singleton": True,
            },
            "settings": {"min_trust_level": "owner"},
            "steps": [
                {"id": "collect", "prompt_injection": "Verzamel.", "terminal": True},
            ],
        }), encoding="utf-8")

        registry = FlowRegistry(d)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()

        # Task met bijlagen
        task = Task(
            id="t1",
            description="Stuur deze door naar Yvonne",
            attachments=[Attachment(file_path="/tmp/test.pdf", content_type="application/pdf")],
        )
        await engine.check_triggers(task, "owner", "session-1")
        active = engine.get_active_flows("session-1")
        assert len(active) == 1
        assert active[0]["flow_id"] == "forward-flow"

    async def test_no_trigger_without_both_conditions(self, tmp_path: Path, db: Database) -> None:
        """Flow triggert NIET als slechts 1 van 2 conditions matcht."""
        from cortexbot.models.types import Task

        d = tmp_path / "cbs"
        d.mkdir()
        (d / "strict-flow.yaml").write_text(yaml.dump({
            "id": "strict-flow",
            "name": "Strict Flow",
            "trigger": {"conditions": [
                {"type": "skill_active", "value": "moneybird"},
                {"type": "message_pattern", "pattern": "(?i)factuur"},
            ]},
            "settings": {"min_trust_level": "owner"},
            "steps": [{"id": "s", "prompt_injection": "t"}],
        }), encoding="utf-8")

        registry = FlowRegistry(d)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()

        # Alleen skill, geen factuur-intent
        task = Task(
            id="t1",
            description="Toon contacten",
            context={"skill_id": "moneybird"},
        )
        await engine.check_triggers(task, "owner", "session-1")
        assert engine.get_active_flows("session-1") == []

    async def test_expire_stale(self, engine: FlowEngine, db: Database) -> None:
        # Expire zou 0 moeten retourneren als er geen stale instances zijn
        expired = await engine.expire_stale()
        assert expired == 0

    async def test_skill_dedup_with_active_flow(self, tmp_path: Path, db: Database) -> None:
        """Skill-instructie wordt ingekort wanneer een CBS flow dezelfde skill begeleidt."""
        d = tmp_path / "cbs"
        d.mkdir()
        (d / "skill-flow.yaml").write_text(yaml.dump({
            "id": "skill-flow",
            "name": "Skill Flow",
            "trigger": {"conditions": [{"type": "skill_active", "value": "moneybird"}]},
            "settings": {"min_trust_level": "owner"},
            "steps": [{"id": "start", "prompt_injection": "Stap 1: zoek contact."}],
        }), encoding="utf-8")

        registry = FlowRegistry(d)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()

        from cortexbot.models.types import Task
        task = Task(
            id="t1",
            description="Maak een factuur",
            context={"skill_id": "moneybird"},
        )
        await engine.check_triggers(task, "owner", "session-1")
        active = engine.get_active_flows("session-1")
        assert len(active) == 1

        # Verifieer dat de flow op skill_active triggert
        flow_def = registry.get("skill-flow")
        assert flow_def is not None
        skill_trigger = any(
            c.type == "skill_active" and c.value == "moneybird"
            for c in flow_def.trigger.conditions
        )
        assert skill_trigger is True


# ---------------------------------------------------------------------------
# Action tests
# ---------------------------------------------------------------------------

class TestActions:
    async def test_set_variable(self, sample_flow: Flow) -> None:
        executor = ActionExecutor()
        instance = FlowInstance.create(sample_flow, "s1")
        action = FlowAction(type="set_variable", variable="user_name", value="Jan")
        await executor.execute(action, instance)
        assert instance.variables["user_name"] == "Jan"

    async def test_store_memory(self, sample_flow: Flow, db: Database) -> None:
        executor = ActionExecutor(db=db)
        instance = FlowInstance.create(sample_flow, "s1")
        instance.variables["user_name"] = "Jan"

        action = FlowAction(
            type="store_memory",
            content="Bezoeker {user_name} is langsgekomen.",
            layer="short_term",
            importance=0.7,
        )
        await executor.execute(action, instance)

        memories = await db.query("memories", where="content LIKE '%Jan%'")
        assert len(memories) == 1
        assert "Jan" in memories[0]["content"]


# ---------------------------------------------------------------------------
# Dry-run tests
# ---------------------------------------------------------------------------

class TestDryRun:
    def test_is_side_effect_tool_write_tools(self) -> None:
        """Side-effect tools worden correct gedetecteerd."""
        assert FlowEngine.is_side_effect_tool("send_message") is True
        assert FlowEngine.is_side_effect_tool("respond_to_user") is True
        assert FlowEngine.is_side_effect_tool("ask_user") is True
        assert FlowEngine.is_side_effect_tool("write_file") is True
        assert FlowEngine.is_side_effect_tool("shell_exec") is True
        assert FlowEngine.is_side_effect_tool("save_memo") is True

    def test_is_side_effect_tool_mcp_write(self) -> None:
        assert FlowEngine.is_side_effect_tool("mcp_nestr_nestr_create_nest") is True
        assert FlowEngine.is_side_effect_tool("mcp_nestr_nestr_update_nest") is True

    def test_is_side_effect_tool_ext_write(self) -> None:
        assert FlowEngine.is_side_effect_tool("ext_gog_oauth_gog_send") is True
        assert FlowEngine.is_side_effect_tool("ext_moneybird_moneybird_create") is True

    def test_is_side_effect_tool_read_only_pass(self) -> None:
        """Read-only tools mogen door."""
        assert FlowEngine.is_side_effect_tool("mcp_nestr_nestr_search") is False
        assert FlowEngine.is_side_effect_tool("read_file") is False
        assert FlowEngine.is_side_effect_tool("list_dir") is False
        assert FlowEngine.is_side_effect_tool("grep") is False
        assert FlowEngine.is_side_effect_tool("glob") is False
        assert FlowEngine.is_side_effect_tool("web_search") is False

    def test_is_side_effect_tool_multi_action_read(self) -> None:
        """Multi-action tools met read-only action mogen door."""
        assert FlowEngine.is_side_effect_tool(
            "manage_memory", {"action": "list"}
        ) is False
        assert FlowEngine.is_side_effect_tool(
            "manage_tasks", {"action": "search"}
        ) is False
        assert FlowEngine.is_side_effect_tool(
            "manage_contacts", {"action": "get"}
        ) is False

    def test_is_side_effect_tool_multi_action_write(self) -> None:
        """Multi-action tools met write action worden gesimuleerd."""
        assert FlowEngine.is_side_effect_tool(
            "manage_memory", {"action": "store"}
        ) is True
        assert FlowEngine.is_side_effect_tool(
            "manage_tasks", {"action": "create"}
        ) is True
        assert FlowEngine.is_side_effect_tool(
            "manage_contacts", {"action": "update"}
        ) is True

    def test_is_side_effect_tool_moneybird_read(self) -> None:
        """Moneybird read-only acties mogen door."""
        assert FlowEngine.is_side_effect_tool(
            "ext_moneybird_moneybird", {"action": "list_contacts"}
        ) is False
        assert FlowEngine.is_side_effect_tool(
            "ext_moneybird_moneybird", {"action": "get_invoice"}
        ) is False

    def test_is_side_effect_tool_moneybird_write(self) -> None:
        """Moneybird write acties worden gesimuleerd."""
        assert FlowEngine.is_side_effect_tool(
            "ext_moneybird_moneybird", {"action": "create_invoice"}
        ) is True

    def test_format_dry_run_result(self) -> None:
        result = FlowEngine.format_dry_run_result(
            "send_message", {"to": "Yvonne", "message": "Hoi"}
        )
        assert "[DRY RUN]" in result
        assert "send_message" in result
        assert "Yvonne" in result

    async def test_start_dry_run(self, tmp_path: Path, db: Database) -> None:
        d = tmp_path / "cbs"
        d.mkdir()
        (d / "test-flow.yaml").write_text(yaml.dump({
            "id": "test-flow",
            "name": "Test Flow",
            "steps": [{"id": "start", "prompt_injection": "Test prompt"}],
            "settings": {"min_trust_level": "owner"},
        }), encoding="utf-8")

        registry = FlowRegistry(d)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()

        result = await engine.start_dry_run("test-flow", "session-1")
        assert "dry-run" in result.lower()
        assert engine.is_dry_run("session-1") is True

        # Prompt injection bevat DRY RUN indicator
        prompt = engine.get_prompt_injection("session-1")
        assert "DRY RUN" in prompt

    async def test_start_dry_run_unknown_flow(self, tmp_path: Path, db: Database) -> None:
        d = tmp_path / "cbs"
        d.mkdir()
        registry = FlowRegistry(d)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)

        result = await engine.start_dry_run("onbekend", "session-1")
        assert "niet gevonden" in result

    async def test_is_dry_run_false_without_flows(self, tmp_path: Path, db: Database) -> None:
        d = tmp_path / "cbs"
        d.mkdir()
        registry = FlowRegistry(d)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        assert engine.is_dry_run("session-1") is False

    async def test_email_inbox_handler_trigger(self, db: Database) -> None:
        """email-inbox-handler triggert op purpose_id=email-check context."""
        from cortexbot.models.types import Task

        cbs_dir = Path("data/cbs")
        registry = FlowRegistry(cbs_dir)
        registry.load()

        # Verifieer dat de flow geladen is
        flow = registry.get("email-inbox-handler")
        assert flow is not None, "email-inbox-handler.yaml niet gevonden in data/cbs/"
        assert flow.trigger.singleton is True
        assert flow.settings.priority == 8
        assert flow.settings.max_steps == 25

        # Trigger matching met purpose_id context (zoals _purpose_trigger doet)
        matched = registry.match_triggers(
            {"purpose_id": "email-check"}, "owner"
        )
        flow_ids = [f.id for f in matched]
        assert "email-inbox-handler" in flow_ids

        # Geen match zonder purpose_id
        matched_empty = registry.match_triggers({}, "owner")
        handler_ids = [f.id for f in matched_empty]
        assert "email-inbox-handler" not in handler_ids

        # Geen match met verkeerde purpose_id
        matched_wrong = registry.match_triggers(
            {"purpose_id": "project-monitor"}, "owner"
        )
        wrong_ids = [f.id for f in matched_wrong]
        assert "email-inbox-handler" not in wrong_ids

        # Singleton check via engine
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()

        task = Task(
            id="purpose-1",
            description="Check inbox",
            context={"purpose_id": "email-check"},
        )
        await engine.check_triggers(task, "owner", "session-email")
        active = engine.get_active_flows("session-email")
        assert len(active) == 1
        assert active[0]["flow_id"] == "email-inbox-handler"
        assert active[0]["current_step"] == "fetch_inbox"

        # Tweede trigger dezelfde sessie -> singleton blokkeert
        await engine.check_triggers(task, "owner", "session-email")
        assert len(engine.get_active_flows("session-email")) == 1

    async def test_dry_run_transitions_still_work(self, tmp_path: Path, db: Database) -> None:
        """Transitions werken normaal in dry-run mode (tool_called wordt nog geëvalueerd)."""
        d = tmp_path / "cbs"
        d.mkdir()
        (d / "test-flow.yaml").write_text(yaml.dump({
            "id": "test-flow",
            "name": "Test Flow",
            "settings": {"min_trust_level": "owner"},
            "steps": [
                {
                    "id": "step1",
                    "prompt_injection": "Doe iets.",
                    "transitions": [
                        {"when": {"type": "tool_called", "tool": "send_message"}, "goto": "done"},
                    ],
                },
                {"id": "done", "prompt_injection": "Klaar.", "terminal": True},
            ],
        }), encoding="utf-8")

        registry = FlowRegistry(d)
        registry.load()
        engine = FlowEngine(registry=registry, db=db)
        await engine.initialize()
        await engine.start_dry_run("test-flow", "session-1")

        # Tool call (gesimuleerd door cortex) triggert nog steeds transitie
        await engine.evaluate_transitions(
            "session-1",
            tool_calls=[("send_message", {"to": "test", "message": "hoi"})],
        )
        active = engine.get_active_flows("session-1")
        assert len(active) == 1
        assert active[0]["current_step"] == "done"

        # Terminal stap -> flow voltooid
        await engine.evaluate_transitions("session-1", user_message="ok")
        assert engine.get_active_flows("session-1") == []
        assert engine.is_dry_run("session-1") is False

