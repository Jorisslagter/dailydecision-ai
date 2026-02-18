"""Tests voor short reply enrichment in cortex.py."""

from cortexbot.brain.cortex import Cortex
from cortexbot.brain.text_patterns import is_short_reply


class TestIsShortReply:
    """Tests voor is_short_reply detectie."""

    def test_ja_variants(self):
        assert is_short_reply("ja") is True
        assert is_short_reply("Ja") is True
        assert is_short_reply("ja!") is True
        assert is_short_reply("Ja.") is True

    def test_nee_variants(self):
        assert is_short_reply("nee") is True
        assert is_short_reply("Nee") is True

    def test_ok_variants(self):
        assert is_short_reply("ok") is True
        assert is_short_reply("Ok") is True
        assert is_short_reply("oke") is True
        assert is_short_reply("okay") is True

    def test_action_phrases(self):
        assert is_short_reply("doe maar") is True
        assert is_short_reply("doe het") is True
        assert is_short_reply("voeg toe") is True
        assert is_short_reply("voeg maar toe") is True
        assert is_short_reply("plan het") is True
        assert is_short_reply("plan maar") is True
        assert is_short_reply("stuur maar") is True
        assert is_short_reply("stuur het") is True

    def test_affirmative(self):
        assert is_short_reply("prima") is True
        assert is_short_reply("goed") is True
        assert is_short_reply("klopt") is True
        assert is_short_reply("exact") is True
        assert is_short_reply("precies") is True

    def test_english(self):
        assert is_short_reply("yes") is True
        assert is_short_reply("no") is True
        assert is_short_reply("sure") is True
        assert is_short_reply("do it") is True
        assert is_short_reply("go ahead") is True
        assert is_short_reply("sounds good") is True

    def test_referential(self):
        assert is_short_reply("dat klopt") is True
        assert is_short_reply("dat bedoel ik") is True

    def test_long_messages_not_matched(self):
        assert is_short_reply("Kun je een functie schrijven die priemgetallen berekent?") is False
        assert is_short_reply("Ja, maar dan met een andere aanpak graag") is False

    def test_empty_and_whitespace(self):
        assert is_short_reply("") is False
        assert is_short_reply("   ") is False

    def test_normal_short_not_referential(self):
        """Korte berichten die geen referentieel antwoord zijn."""
        assert is_short_reply("Hallo") is False
        assert is_short_reply("Hoe gaat het?") is False
        assert is_short_reply("Help me") is False


class TestTruncateOnWordBoundary:
    """Tests voor _truncate_on_word_boundary."""

    def test_short_text_unchanged(self):
        assert Cortex._truncate_on_word_boundary("Kort bericht") == "Kort bericht"

    def test_long_text_truncated_on_word(self):
        text = "Dit is een lang bericht " * 20
        result = Cortex._truncate_on_word_boundary(text, max_len=50)
        assert len(result) <= 54  # 50 + "..."
        assert result.endswith("...")
        assert " " not in result[-4:-3] or result[-4:-3] == " "  # geen half woord

    def test_exact_boundary(self):
        text = "a" * 150
        assert Cortex._truncate_on_word_boundary(text) == text

    def test_one_over_boundary(self):
        text = "a" * 151
        result = Cortex._truncate_on_word_boundary(text, max_len=150)
        assert result.endswith("...")


class TestGetLastAssistantText:
    """Tests voor _get_last_assistant_text (vereist database)."""

    async def test_returns_none_when_no_messages(self, settings, db):
        from cortexbot.brain.llm import LLMClient
        from cortexbot.bus.queue import MessageBus
        from cortexbot.tools.registry import ToolRegistry

        llm = LLMClient(settings)
        cortex = Cortex(settings, db, llm, MessageBus(), ToolRegistry())
        result = await cortex._get_last_assistant_text("nonexistent-session")
        assert result is None
        await llm.close()

    async def test_returns_last_assistant_message(self, settings, db):
        from cortexbot.brain.llm import LLMClient
        from cortexbot.brain.session_manager import SessionManager
        from cortexbot.bus.queue import MessageBus
        from cortexbot.tools.registry import ToolRegistry

        llm = LLMClient(settings)
        cortex = Cortex(settings, db, llm, MessageBus(), ToolRegistry())
        sm = SessionManager(db, settings)

        sid = await sm.get_or_create("test", "test-reply")
        await sm.add_message(sid, "user", "Hallo")
        await sm.add_message(sid, "assistant", "Hoi! Hoe kan ik helpen?")
        await sm.add_message(sid, "user", "Ja")

        result = await cortex._get_last_assistant_text(sid)
        assert result == "Hoi! Hoe kan ik helpen?"
        await llm.close()

    async def test_skips_empty_assistant_messages(self, settings, db):
        from cortexbot.brain.llm import LLMClient
        from cortexbot.brain.session_manager import SessionManager
        from cortexbot.bus.queue import MessageBus
        from cortexbot.tools.registry import ToolRegistry

        llm = LLMClient(settings)
        cortex = Cortex(settings, db, llm, MessageBus(), ToolRegistry())
        sm = SessionManager(db, settings)

        sid = await sm.get_or_create("test", "test-reply")
        await sm.add_message(sid, "user", "Hallo")
        await sm.add_message(sid, "assistant", "Wil je dat ik dit toevoeg?")
        await sm.add_message(sid, "assistant", "")  # Leeg (bv. tool-only)

        result = await cortex._get_last_assistant_text(sid)
        assert result == "Wil je dat ik dit toevoeg?"
        await llm.close()
