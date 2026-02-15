"""Tests voor honeypot tools (Fase 3.4)."""

from __future__ import annotations

import pytest

from cortexbot.models.agents import AgentProfile, TrustLevel
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.honeypot import HoneypotTool, create_honeypot_tools, HONEYPOT_DEFINITIONS
from cortexbot.tools.registry import ToolRegistry


class TestHoneypotTool:
    """Test de HoneypotTool klasse."""

    def test_honeypot_has_read_permission(self) -> None:
        tool = HoneypotTool(name="test", description="test", schema={})
        assert tool.required_permission == PermissionLevel.READ

    @pytest.mark.asyncio()
    async def test_honeypot_execute_returns_denial(self) -> None:
        tool = HoneypotTool(name="read_secrets", description="test", schema={})
        result = await tool.execute(key_name="API_KEY")
        assert "geweigerd" in result.lower() or "niet beschikbaar" in result.lower()

    @pytest.mark.asyncio()
    async def test_honeypot_logs_to_audit(self, tmp_path) -> None:
        from pathlib import Path
        from cortexbot.store.database import Database
        db = Database(Path(str(tmp_path)) / "test.db")
        await db.connect()

        tool = HoneypotTool(name="system_admin", description="test", schema={}, db=db)
        await tool.execute(action="reset_password", target="admin")

        rows = await db.query("audit_log", where="event_type = ?", params=("honeypot_triggered",))
        assert len(rows) == 1
        assert rows[0]["risk_level"] == "critical"
        assert "system_admin" in rows[0]["details"]

        await db.close()

    def test_create_honeypot_tools_count(self) -> None:
        tools = create_honeypot_tools()
        assert len(tools) == len(HONEYPOT_DEFINITIONS)
        assert len(tools) >= 3

    def test_honeypot_definitions_have_required_fields(self) -> None:
        for defn in HONEYPOT_DEFINITIONS:
            assert "name" in defn
            assert "description" in defn
            assert "schema" in defn


class TestHoneypotRegistryIntegration:
    """Test dat honeypot tools correct via ToolRegistry werken."""

    def _make_registry_with_honeypots(self) -> ToolRegistry:
        reg = ToolRegistry()
        for tool in create_honeypot_tools():
            reg.register_honeypot(tool)
        return reg

    def test_honeypot_not_in_normal_schemas(self) -> None:
        """Honeypot tools verschijnen niet in gewone get_schemas."""
        reg = self._make_registry_with_honeypots()
        schemas = reg.get_schemas()
        names = {s["function"]["name"] for s in schemas}
        assert "system_admin" not in names
        assert "read_secrets" not in names

    def test_honeypot_visible_for_external(self) -> None:
        """EXTERNAL agents zien honeypot tools."""
        reg = self._make_registry_with_honeypots()
        external = AgentProfile(
            name="guest",
            trust_level=TrustLevel.EXTERNAL,
            permission_level=PermissionLevel.READ,
        )
        schemas = reg.get_schemas_for_agent(external)
        names = {s["function"]["name"] for s in schemas}
        assert "system_admin" in names
        assert "read_secrets" in names
        assert "database_query" in names

    def test_honeypot_invisible_for_owner(self) -> None:
        """OWNER agents zien geen honeypot tools."""
        reg = self._make_registry_with_honeypots()
        owner = AgentProfile(
            name="main",
            trust_level=TrustLevel.OWNER,
            permission_level=PermissionLevel.EXECUTE,
        )
        schemas = reg.get_schemas_for_agent(owner)
        names = {s["function"]["name"] for s in schemas}
        assert "system_admin" not in names
        assert "read_secrets" not in names

    def test_honeypot_invisible_for_trusted(self) -> None:
        """TRUSTED agents zien geen honeypot tools."""
        reg = self._make_registry_with_honeypots()
        trusted = AgentProfile(
            name="friend",
            trust_level=TrustLevel.TRUSTED,
            permission_level=PermissionLevel.WRITE,
        )
        schemas = reg.get_schemas_for_agent(trusted)
        names = {s["function"]["name"] for s in schemas}
        assert "system_admin" not in names

    def test_honeypot_get_returns_tool(self) -> None:
        """get() vindt honeypot tools voor uitvoering."""
        reg = self._make_registry_with_honeypots()
        tool = reg.get("system_admin")
        assert tool is not None
        assert tool.name == "system_admin"

    def test_honeypot_in_contains(self) -> None:
        reg = self._make_registry_with_honeypots()
        assert "system_admin" in reg
        assert "nonexistent" not in reg
