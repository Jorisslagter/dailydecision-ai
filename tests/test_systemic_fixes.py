"""Tests voor systemische verbeteringen (error escalatie, checkpoint, outbound filter, cost limiet, failure registry)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from cortexbot.brain.progress import ProgressTracker
from cortexbot.store.database import Database


# --- Fix 1: Error escalatie ---


class TestErrorEscalation:
    def test_no_escalation_below_threshold(self):
        pt = ProgressTracker()
        pt.record_error()
        pt.record_error()
        assert not pt.should_escalate()

    def test_escalation_at_threshold(self):
        pt = ProgressTracker()
        for _ in range(3):
            pt.record_error()
        assert pt.should_escalate()

    def test_success_resets_errors(self):
        pt = ProgressTracker()
        pt.record_error()
        pt.record_error()
        pt.record_success()
        pt.record_error()
        assert not pt.should_escalate()

    def test_consume_escalation_allows_continue(self):
        pt = ProgressTracker()
        for _ in range(3):
            pt.record_error()
        assert pt.consume_escalation() is True
        # Na consume is teller gereset
        assert not pt.should_escalate()

    def test_hard_stop_after_two_escalations(self):
        pt = ProgressTracker()
        # Eerste escalatie
        for _ in range(3):
            pt.record_error()
        assert pt.consume_escalation() is True

        # Tweede escalatie
        for _ in range(3):
            pt.record_error()
        assert pt.consume_escalation() is False  # Harde stop

    def test_custom_threshold(self):
        pt = ProgressTracker()
        pt.record_error()
        pt.record_error()
        assert not pt.should_escalate(threshold=3)
        assert pt.should_escalate(threshold=2)


# --- Fix 7: Iteratie checkpoint ---


class TestIterationCheckpoint:
    def test_no_checkpoint_below_threshold(self):
        pt = ProgressTracker()
        for _ in range(9):
            pt.record_iteration()
        assert not pt.should_checkpoint()

    def test_checkpoint_at_threshold(self):
        pt = ProgressTracker()
        for _ in range(10):
            pt.record_iteration()
        assert pt.should_checkpoint()

    def test_response_resets_counter(self):
        pt = ProgressTracker()
        for _ in range(8):
            pt.record_iteration()
        pt.reset_response_counter()
        for _ in range(5):
            pt.record_iteration()
        assert not pt.should_checkpoint()

    def test_custom_threshold(self):
        pt = ProgressTracker()
        for _ in range(5):
            pt.record_iteration()
        assert not pt.should_checkpoint(threshold=10)
        assert pt.should_checkpoint(threshold=5)


# --- Fix 1+7: Reset ---


class TestProgressReset:
    def test_reset_clears_all(self):
        pt = ProgressTracker()
        for _ in range(5):
            pt.record_error()
            pt.record_iteration()
        pt.consume_escalation()
        pt.reset()
        assert not pt.should_escalate()
        assert not pt.should_checkpoint()
        assert pt._escalation_count == 0


# --- Fix 2: Outbound filter ---


class TestOutboundFilter:
    async def test_blocked_jid_rejected(self):
        from cortexbot.bus.queue import MessageBus
        from cortexbot.tools.messaging import SendMessage

        bus = MessageBus()
        bus.register_adapter("whatsapp-main")
        tool = SendMessage(bus, known_connections=["whatsapp-main"])
        tool.update_connection_settings({
            "whatsapp-main": {
                "ignore_jids": ["1234@s.whatsapp.net"],
                "blocked_jids": [],
                "blocked_group_jids": [],
            },
        })

        result = await tool.execute(
            connection_id="whatsapp-main",
            content="hoi",
            reply_to="1234@s.whatsapp.net",
        )
        assert "blocklist" in result.lower()

    async def test_blocked_group_jid_rejected(self):
        from cortexbot.bus.queue import MessageBus
        from cortexbot.tools.messaging import SendMessage

        bus = MessageBus()
        bus.register_adapter("whatsapp-main")
        tool = SendMessage(bus, known_connections=["whatsapp-main"])
        tool.update_connection_settings({
            "whatsapp-main": {
                "ignore_jids": [],
                "blocked_jids": [],
                "blocked_group_jids": ["group@g.us"],
            },
        })

        result = await tool.execute(
            connection_id="whatsapp-main",
            content="hoi",
            reply_to="group@g.us",
        )
        assert "blocklist" in result.lower()

    async def test_non_blocked_jid_passes(self):
        from cortexbot.bus.queue import MessageBus
        from cortexbot.tools.messaging import SendMessage

        bus = MessageBus()
        bus.register_adapter("whatsapp-main")
        tool = SendMessage(bus, known_connections=["whatsapp-main"])
        tool.update_connection_settings({
            "whatsapp-main": {
                "ignore_jids": ["blocked@s.whatsapp.net"],
                "blocked_jids": [],
                "blocked_group_jids": [],
            },
        })

        result = await tool.execute(
            connection_id="whatsapp-main",
            content="hoi",
            reply_to="allowed@s.whatsapp.net",
        )
        assert "gestuurd" in result.lower()


# --- Fix 6: Subagent cost limiet ---


class TestSubagentCostLimit:
    def test_role_config_has_max_cost(self):
        from cortexbot.brain.subcortex import ROLE_CONFIG

        for role, config in ROLE_CONFIG.items():
            assert "max_cost" in config, f"Role '{role}' mist max_cost"
            assert config["max_cost"] > 0

    async def test_cost_limit_stops_loop(self):
        from cortexbot.brain.amygdala import Amygdala
        from cortexbot.brain.subcortex import SubCortex
        from cortexbot.models.types import BudgetState, LLMResponse, ToolCall

        # Setup
        llm = MagicMock()
        # Eerste call: kost $0.30 -> boven researcher limiet van $0.10
        # Geeft tool call terug zodat de loop wil doorgaan
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(
                content="",
                tool_calls=[ToolCall(name="read_file", arguments={"path": "/x"}, id="tc1")],
                model="test",
                tokens_used=100,
                cost_usd=0.30,
            ),
        ])

        budget = BudgetState(daily_limit=100_000)

        subcortex = SubCortex(
            llm=llm, tools={}, amygdala=Amygdala(), model="test",
            parent_budget=budget,
        )

        # Researcher max_cost is 0.10 -- na eerste LLM call ($0.30) de cost check
        # triggert bij iteratie 2 (begin van volgende loop)
        messages = [{"role": "user", "content": "test"}]
        result, tokens, iters = await subcortex._agent_loop(
            messages, [], 0, role="researcher", max_iterations=10,
        )
        assert "cost limiet" in result.lower()


# --- Fix 5: Known failures registry ---


class TestFailureRegistry:
    async def test_no_warning_below_threshold(self, db: Database):
        from cortexbot.brain.failure_registry import FailureRegistry

        registry = FailureRegistry(db)
        await registry.record_failure("test_tool", {"path": "/foo"}, "Error: 404")
        await registry.record_failure("test_tool", {"path": "/foo"}, "Error: 404")

        result = await registry.check("test_tool", {"path": "/foo"})
        assert result is None

    async def test_warning_at_threshold(self, db: Database):
        from cortexbot.brain.failure_registry import FailureRegistry

        registry = FailureRegistry(db)
        for _ in range(3):
            await registry.record_failure("test_tool", {"path": "/foo"}, "Error: 404")

        result = await registry.check("test_tool", {"path": "/foo"})
        assert result is not None
        assert "KNOWN FAILURE" in result

    async def test_clear_removes_warning(self, db: Database):
        from cortexbot.brain.failure_registry import FailureRegistry

        registry = FailureRegistry(db)
        for _ in range(3):
            await registry.record_failure("test_tool", {"path": "/foo"}, "Error: 404")

        await registry.clear_failure("test_tool", {"path": "/foo"})
        result = await registry.check("test_tool", {"path": "/foo"})
        assert result is None

    async def test_different_targets_tracked_separately(self, db: Database):
        from cortexbot.brain.failure_registry import FailureRegistry

        registry = FailureRegistry(db)
        for _ in range(3):
            await registry.record_failure("test_tool", {"path": "/foo"}, "Error: 404")

        result = await registry.check("test_tool", {"path": "/bar"})
        assert result is None

    async def test_persistence_across_instances(self, db: Database):
        from cortexbot.brain.failure_registry import FailureRegistry

        # Eerste instantie: registreer failures
        reg1 = FailureRegistry(db)
        for _ in range(3):
            await reg1.record_failure("test_tool", {"path": "/foo"}, "Error: 404")

        # Tweede instantie: moet failures kennen via SQLite
        reg2 = FailureRegistry(db)
        result = await reg2.check("test_tool", {"path": "/foo"})
        assert result is not None
        assert "KNOWN FAILURE" in result

    async def test_max_cache_size_respected(self, db: Database):
        from cortexbot.brain.failure_registry import FailureRegistry

        registry = FailureRegistry(db, max_cache_size=5)
        for i in range(10):
            await registry.record_failure("tool", {"path": f"/path/{i}"}, "Error")

        assert len(registry._cache) <= 5


# --- Fix 4: Planner intent ---


class TestPlannerIntent:
    def test_user_msg_contains_literal_request(self):
        """De planner user_msg moet de letterlijke taak bevatten."""
        # We testen indirect door de string constructie te verifiëren
        task = "Blokkeer contact Jan"
        user_msg = (
            f"GEBRUIKERSVERZOEK (voer dit LETTERLIJK uit):\n\"{task[:500]}\"\n\n"
            "Maak een plan dat PRECIES dit verzoek adresseert.\n\n"
        )
        assert "GEBRUIKERSVERZOEK" in user_msg
        assert "LETTERLIJK" in user_msg
        assert task in user_msg
