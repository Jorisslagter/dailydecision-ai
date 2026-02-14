"""Tests voor HookRegistry."""

from __future__ import annotations

import pytest

from cortexbot.brain.hooks import HookPoint, HookRegistry, HookResult


# --- Helper hooks ---

async def _noop_hook(**kwargs) -> HookResult:
    return HookResult()


async def _blocking_hook(**kwargs) -> HookResult:
    return HookResult(block=True, reason="test blokkade")


async def _modify_hook(**kwargs) -> HookResult:
    data = kwargs.get("data", "")
    return HookResult(modified=True, data=f"modified:{data}")


async def _error_hook(**kwargs) -> HookResult:
    raise RuntimeError("Hook kapot!")


async def _tracking_hook(order_log: list, label: str, **kwargs) -> HookResult:
    order_log.append(label)
    return HookResult()


# --- Tests ---


class TestHookRegistry:

    def test_register_and_emit(self):
        """Basis registratie en emit."""
        registry = HookRegistry()
        registry.register(HookPoint.POST_TASK, _noop_hook, "test_noop")

        hooks = registry.list_hooks(HookPoint.POST_TASK)
        assert len(hooks) == 1
        assert hooks[0].name == "test_noop"

    async def test_emit_returns_result(self):
        """Emit retourneert een HookResult."""
        registry = HookRegistry()
        registry.register(HookPoint.POST_TASK, _noop_hook, "noop")

        result = await registry.emit(HookPoint.POST_TASK, data="test")
        assert not result.modified
        assert not result.block

    async def test_hook_priority_ordering(self):
        """Priority 10 draait voor priority 90."""
        order = []

        async def _first(**kwargs) -> HookResult:
            order.append("first")
            return HookResult()

        async def _last(**kwargs) -> HookResult:
            order.append("last")
            return HookResult()

        registry = HookRegistry()
        registry.register(HookPoint.POST_TASK, _last, "last", priority=90)
        registry.register(HookPoint.POST_TASK, _first, "first", priority=10)

        await registry.emit(HookPoint.POST_TASK, data=None)
        assert order == ["first", "last"]

    async def test_hook_can_block(self):
        """block=True stopt de chain en retourneert block result."""
        registry = HookRegistry()
        registry.register(HookPoint.PRE_TOOL_CALL, _blocking_hook, "blocker")
        registry.register(HookPoint.PRE_TOOL_CALL, _noop_hook, "after_block")

        result = await registry.emit(HookPoint.PRE_TOOL_CALL, data="test")
        assert result.block
        assert result.reason == "test blokkade"

    async def test_hook_can_modify_data(self):
        """modified=True geeft data door aan volgende hook."""
        registry = HookRegistry()
        registry.register(HookPoint.POST_TOOL_CALL, _modify_hook, "modifier")

        result = await registry.emit(HookPoint.POST_TOOL_CALL, data="original")
        assert result.modified
        assert result.data == "modified:original"

    async def test_hook_chain_data_passing(self):
        """Meerdere modify hooks geven data door in volgorde."""
        registry = HookRegistry()
        registry.register(HookPoint.PRE_RESPONSE, _modify_hook, "mod1", priority=10)
        registry.register(HookPoint.PRE_RESPONSE, _modify_hook, "mod2", priority=20)

        result = await registry.emit(HookPoint.PRE_RESPONSE, data="start")
        assert result.data == "modified:modified:start"

    async def test_hook_error_continues(self):
        """Exception in een hook stopt de rest niet."""
        order = []

        async def _after(**kwargs) -> HookResult:
            order.append("after")
            return HookResult()

        registry = HookRegistry()
        registry.register(HookPoint.ON_ERROR, _error_hook, "broken", priority=10)
        registry.register(HookPoint.ON_ERROR, _after, "after", priority=20)

        result = await registry.emit(HookPoint.ON_ERROR, data="test")
        assert "after" in order  # _after draaide ondanks de error

    async def test_no_hooks_fast_path(self):
        """Geen hooks = geen overhead, retourneert lege HookResult."""
        registry = HookRegistry()
        result = await registry.emit(HookPoint.POST_TASK, data="test")
        assert not result.modified
        assert not result.block
        assert result.data is None

    def test_hook_disable_enable(self):
        """Disabled hooks worden overgeslagen bij emit."""
        registry = HookRegistry()
        registry.register(HookPoint.POST_TASK, _noop_hook, "toggle")

        assert registry.disable("toggle")
        hooks = registry.list_hooks(HookPoint.POST_TASK)
        assert not hooks[0].enabled

        assert registry.enable("toggle")
        hooks = registry.list_hooks(HookPoint.POST_TASK)
        assert hooks[0].enabled

    async def test_disabled_hook_skipped_in_emit(self):
        """Disabled hooks worden overgeslagen bij emit."""
        order = []

        async def _track(**kwargs) -> HookResult:
            order.append("ran")
            return HookResult()

        registry = HookRegistry()
        registry.register(HookPoint.POST_TASK, _track, "tracked")
        registry.disable("tracked")

        await registry.emit(HookPoint.POST_TASK, data=None)
        assert order == []

    def test_hook_unregister(self):
        """Hook verwijderen uit registry."""
        registry = HookRegistry()
        registry.register(HookPoint.POST_TASK, _noop_hook, "removable")

        assert registry.unregister(HookPoint.POST_TASK, "removable")
        assert len(registry.list_hooks(HookPoint.POST_TASK)) == 0

        # Onbekende hook retourneert False
        assert not registry.unregister(HookPoint.POST_TASK, "nonexistent")

    def test_unregister_by_extension(self):
        """Alle hooks van een extension verwijderen."""
        registry = HookRegistry()
        registry.register(HookPoint.POST_TASK, _noop_hook, "ext_a_1", extension_id="ext_a")
        registry.register(HookPoint.ON_ERROR, _noop_hook, "ext_a_2", extension_id="ext_a")
        registry.register(HookPoint.POST_TASK, _noop_hook, "ext_b_1", extension_id="ext_b")

        removed = registry.unregister_by_extension("ext_a")
        assert removed == 2
        assert len(registry.list_hooks()) == 1
        assert registry.list_hooks()[0].name == "ext_b_1"

    def test_list_hooks_all(self):
        """list_hooks zonder filter geeft alle hooks."""
        registry = HookRegistry()
        registry.register(HookPoint.POST_TASK, _noop_hook, "a")
        registry.register(HookPoint.ON_ERROR, _noop_hook, "b")

        all_hooks = registry.list_hooks()
        assert len(all_hooks) == 2
