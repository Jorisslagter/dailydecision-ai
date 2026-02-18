"""Tests voor het Extension systeem."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from cortexbot.brain.hooks import HookPoint, HookRegistry, HookResult
from cortexbot.extensions.context import ExtensionContext
from cortexbot.extensions.registry import ExtensionRegistry, StartupError
from cortexbot.models.extensions import ExtensionManifest, ExtensionProvides, HookProvide
from cortexbot.tools.registry import ToolRegistry


# --- Manifest tests ---


class TestExtensionManifest:

    def test_from_dict_full(self):
        """Parse een compleet manifest."""
        data = {
            "id": "test_ext",
            "name": "Test Extension",
            "version": "2.0.0",
            "description": "Een test extension",
            "enabled": True,
            "provides": {
                "hooks": [
                    {"point": "post_tool_call", "function": "hooks.log_call", "priority": 90}
                ],
                "tools": [],
            },
            "requires": {
                "permissions": ["read"],
                "settings": ["db_path"],
            },
            "config": {"log_file": "test.jsonl"},
        }
        manifest = ExtensionManifest.from_dict(data)

        assert manifest.id == "test_ext"
        assert manifest.name == "Test Extension"
        assert manifest.version == "2.0.0"
        assert len(manifest.provides.hooks) == 1
        assert manifest.provides.hooks[0].point == "post_tool_call"
        assert manifest.provides.hooks[0].priority == 90
        assert manifest.requires.permissions == ["read"]
        assert manifest.config["log_file"] == "test.jsonl"

    def test_from_dict_defaults(self):
        """Default waarden bij minimaal manifest."""
        data = {"id": "minimal", "name": "Minimal"}
        manifest = ExtensionManifest.from_dict(data)

        assert manifest.version == "1.0.0"
        assert manifest.enabled is True
        assert manifest.description == ""
        assert len(manifest.provides.hooks) == 0
        assert len(manifest.provides.tools) == 0
        assert manifest.config == {}


# --- ExtensionContext tests ---


class TestExtensionContext:

    async def test_query_db(self):
        """Read-only DB access werkt."""
        mock_db = AsyncMock()
        mock_db.query = AsyncMock(return_value=[{"id": "1", "content": "test"}])

        ctx = ExtensionContext(
            extension_id="test",
            _db=mock_db,
        )

        result = await ctx.query_db("memories", where="id = ?", params=("1",))
        assert len(result) == 1
        mock_db.query.assert_awaited_once()

    async def test_insert_db_allowed(self):
        """Schrijven naar ext_ prefix tabel werkt."""
        mock_db = AsyncMock()
        mock_db.insert = AsyncMock()

        ctx = ExtensionContext(extension_id="myext", _db=mock_db)
        await ctx.insert_db("ext_myext_logs", {"key": "value"})
        mock_db.insert.assert_awaited_once()

    async def test_insert_db_audit_log_allowed(self):
        """Schrijven naar audit_log tabel werkt."""
        mock_db = AsyncMock()
        mock_db.insert = AsyncMock()

        ctx = ExtensionContext(extension_id="myext", _db=mock_db)
        await ctx.insert_db("audit_log", {"event_type": "test"})
        mock_db.insert.assert_awaited_once()

    async def test_insert_db_blocked(self):
        """Schrijven naar core tabellen faalt met PermissionError."""
        mock_db = AsyncMock()

        ctx = ExtensionContext(extension_id="myext", _db=mock_db)
        with pytest.raises(PermissionError, match="mag niet schrijven"):
            await ctx.insert_db("memories", {"content": "hack"})

    async def test_insert_db_blocked_other_ext(self):
        """Schrijven naar een andere extension's tabel faalt."""
        mock_db = AsyncMock()

        ctx = ExtensionContext(extension_id="myext", _db=mock_db)
        with pytest.raises(PermissionError):
            await ctx.insert_db("ext_otherext_logs", {"data": "nope"})

    def test_get_setting(self):
        """Setting read-only access."""
        mock_settings = MagicMock(spec=["db_path"])
        mock_settings.db_path = Path("/tmp/test.db")

        ctx = ExtensionContext(extension_id="test", _settings=mock_settings)
        assert ctx.get_setting("db_path") == Path("/tmp/test.db")
        assert ctx.get_setting("nonexistent", "default") == "default"

    async def test_query_db_no_db(self):
        """Query zonder database retourneert lege lijst."""
        ctx = ExtensionContext(extension_id="test")
        result = await ctx.query_db("anything")
        assert result == []


# --- ExtensionRegistry tests ---


class TestExtensionRegistry:

    def _create_extension_dir(self, tmp_path: Path, ext_id: str, manifest: dict) -> Path:
        """Helper: maak een extension directory met manifest."""
        ext_dir = tmp_path / "extensions" / ext_id
        ext_dir.mkdir(parents=True)
        (ext_dir / "extension.yaml").write_text(yaml.dump(manifest))
        return ext_dir

    async def test_load_with_hook(self, tmp_path: Path):
        """Volledige flow: load manifest + register hook."""
        ext_dir = self._create_extension_dir(tmp_path, "testhook", {
            "id": "testhook",
            "name": "Test Hook Extension",
            "provides": {
                "hooks": [
                    {"point": "post_tool_call", "function": "hooks.my_hook", "priority": 50}
                ],
            },
        })

        # Maak hook module
        (ext_dir / "hooks.py").write_text(
            "from cortexbot.brain.hooks import HookResult\n"
            "async def my_hook(**kwargs):\n"
            "    return HookResult()\n"
        )

        hook_registry = HookRegistry()
        tool_registry = ToolRegistry()
        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "extensions",
            hook_registry=hook_registry,
            tool_registry=tool_registry,
        )

        count = await registry.load_all()
        assert count == 1

        hooks = hook_registry.list_hooks(HookPoint.POST_TOOL_CALL)
        assert len(hooks) == 1
        assert hooks[0].name == "ext_testhook_my_hook"
        assert hooks[0].extension_id == "testhook"

    async def test_extension_reload(self, tmp_path: Path):
        """Teardown + re-load bij reload."""
        ext_dir = self._create_extension_dir(tmp_path, "reloadable", {
            "id": "reloadable",
            "name": "Reloadable",
            "provides": {
                "hooks": [
                    {"point": "on_error", "function": "hooks.handler", "priority": 50}
                ],
            },
        })
        (ext_dir / "hooks.py").write_text(
            "from cortexbot.brain.hooks import HookResult\n"
            "async def handler(**kwargs):\n"
            "    return HookResult()\n"
        )

        hook_registry = HookRegistry()
        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "extensions",
            hook_registry=hook_registry,
            tool_registry=ToolRegistry(),
        )

        await registry.load_all()
        assert len(hook_registry.list_hooks(HookPoint.ON_ERROR)) == 1

        await registry.reload("reloadable")
        # Na reload: hook is opnieuw geregistreerd
        assert len(hook_registry.list_hooks(HookPoint.ON_ERROR)) == 1

    async def test_extension_unload(self, tmp_path: Path):
        """Unload verwijdert hooks."""
        ext_dir = self._create_extension_dir(tmp_path, "removable", {
            "id": "removable",
            "name": "Removable",
            "provides": {
                "hooks": [
                    {"point": "post_task", "function": "hooks.h", "priority": 50}
                ],
            },
        })
        (ext_dir / "hooks.py").write_text(
            "from cortexbot.brain.hooks import HookResult\n"
            "async def h(**kwargs):\n"
            "    return HookResult()\n"
        )

        hook_registry = HookRegistry()
        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "extensions",
            hook_registry=hook_registry,
            tool_registry=ToolRegistry(),
        )

        await registry.load_all()
        assert len(hook_registry.list_hooks(HookPoint.POST_TASK)) == 1

        await registry.unload("removable")
        assert len(hook_registry.list_hooks(HookPoint.POST_TASK)) == 0
        assert len(registry.list_extensions()) == 0

    async def test_broken_extension_doesnt_crash(self, tmp_path: Path):
        """Error handling: kapotte extension crasht niet het systeem."""
        ext_dir = self._create_extension_dir(tmp_path, "broken", {
            "id": "broken",
            "name": "Broken",
            "provides": {
                "hooks": [
                    {"point": "post_task", "function": "nonexistent.func", "priority": 50}
                ],
            },
        })

        hook_registry = HookRegistry()
        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "extensions",
            hook_registry=hook_registry,
            tool_registry=ToolRegistry(),
        )

        # Moet niet crashen
        count = await registry.load_all()
        # Extension laadt maar hook registratie faalt (module niet gevonden)
        assert count == 1
        assert len(hook_registry.list_hooks(HookPoint.POST_TASK)) == 0

    async def test_disabled_extension_skipped(self, tmp_path: Path):
        """Uitgeschakelde extensions worden overgeslagen."""
        self._create_extension_dir(tmp_path, "disabled", {
            "id": "disabled",
            "name": "Disabled",
            "enabled": False,
        })

        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "extensions",
            hook_registry=HookRegistry(),
            tool_registry=ToolRegistry(),
        )

        count = await registry.load_all()
        assert count == 0

    async def test_no_extensions_dir(self, tmp_path: Path):
        """Niet-bestaande extensions directory geeft 0 terug."""
        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "nonexistent",
            hook_registry=HookRegistry(),
            tool_registry=ToolRegistry(),
        )

        count = await registry.load_all()
        assert count == 0

    async def test_list_extensions(self, tmp_path: Path):
        """list_extensions toont geladen manifests."""
        ext_dir = self._create_extension_dir(tmp_path, "listed", {
            "id": "listed",
            "name": "Listed Extension",
            "version": "1.2.3",
        })

        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "extensions",
            hook_registry=HookRegistry(),
            tool_registry=ToolRegistry(),
        )

        await registry.load_all()
        extensions = registry.list_extensions()
        assert len(extensions) == 1
        assert extensions[0].id == "listed"
        assert extensions[0].version == "1.2.3"

    async def test_startup_errors_captured(self, tmp_path: Path):
        """Extensions die crashen bij setup() worden opgeslagen als startup_errors."""
        ext_dir = self._create_extension_dir(tmp_path, "crasher", {
            "id": "crasher",
            "name": "Crasher",
        })
        # Extension die RuntimeError gooit in setup()
        (ext_dir / "__init__.py").write_text(
            "from cortexbot.extensions.base import Extension\n"
            "class CrasherExtension(Extension):\n"
            "    async def setup(self):\n"
            "        raise RuntimeError('Env vars ontbreken')\n"
        )

        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "extensions",
            hook_registry=HookRegistry(),
            tool_registry=ToolRegistry(),
        )

        count = await registry.load_all()
        assert count == 0
        assert len(registry.startup_errors) == 1
        assert registry.startup_errors[0].extension_id == "crasher"
        assert "Env vars ontbreken" in registry.startup_errors[0].error

    async def test_retry_failed_after_fix(self, tmp_path: Path):
        """retry_failed() herlaadt een extensie nadat de fout is opgelost."""
        ext_dir = self._create_extension_dir(tmp_path, "fixable", {
            "id": "fixable",
            "name": "Fixable",
        })
        # Eerste poging: gooit error
        (ext_dir / "__init__.py").write_text(
            "from cortexbot.extensions.base import Extension\n"
            "class FixableExtension(Extension):\n"
            "    async def setup(self):\n"
            "        raise RuntimeError('Missing config')\n"
        )

        registry = ExtensionRegistry(
            extensions_dir=tmp_path / "extensions",
            hook_registry=HookRegistry(),
            tool_registry=ToolRegistry(),
        )
        await registry.load_all()
        assert len(registry.startup_errors) == 1

        # "Fix" de extensie: vervang met werkende code
        (ext_dir / "__init__.py").write_text(
            "from cortexbot.extensions.base import Extension\n"
            "class FixableExtension(Extension):\n"
            "    async def setup(self):\n"
            "        pass\n"
        )

        reloaded = await registry.retry_failed("fixable")
        assert reloaded is True
        assert len(registry.startup_errors) == 0
        assert "fixable" in registry._manifests
