"""Tests voor models/agents.py en agent-based permissions."""

from cortexbot.models.agents import (
    AgentProfile,
    ConnectionConfig,
    ConnectionPermissions,
    ConnectionScope,
    TrustLevel,
)
from cortexbot.models.types import PermissionLevel, PermissionRequest, RiskLevel
from cortexbot.security.permissions import check_permission


def test_trust_level_enum():
    assert TrustLevel.OWNER.value == "owner"
    assert TrustLevel.TRUSTED.value == "trusted"
    assert TrustLevel.EXTERNAL.value == "external"


def test_agent_profile_defaults():
    profile = AgentProfile(name="test")
    assert profile.trust_level == TrustLevel.OWNER
    assert profile.permission_level == PermissionLevel.EXECUTE
    assert profile.allowed_tools is None
    assert profile.blocked_tools == []
    assert profile.max_iterations == 25


def test_connection_config():
    config = ConnectionConfig(id="test-1", adapter_type="discord", agent="main")
    assert config.enabled is True
    assert config.scope == ConnectionScope.ALL
    assert config.permissions.read is True
    assert config.settings == {}


def test_permission_check_with_agent_blacklist():
    """Test dat geblokkeerde tools geweigerd worden."""
    agent = AgentProfile(
        name="public",
        trust_level=TrustLevel.EXTERNAL,
        permission_level=PermissionLevel.READ,
        blocked_tools=["shell_exec", "write_file"],
    )
    request = PermissionRequest(
        tool_name="shell_exec",
        arguments={},
        required_level=PermissionLevel.EXECUTE,
    )
    assert not check_permission(request, agent=agent)


def test_permission_check_with_agent_whitelist():
    """Test dat alleen whitelisted tools toegestaan zijn."""
    agent = AgentProfile(
        name="limited",
        trust_level=TrustLevel.TRUSTED,
        permission_level=PermissionLevel.EXECUTE,
        allowed_tools=["read_file", "list_dir"],
    )
    # Toegestane tool
    request_ok = PermissionRequest(
        tool_name="read_file",
        arguments={},
        required_level=PermissionLevel.READ,
    )
    assert check_permission(request_ok, agent=agent)

    # Niet-whitelisted tool
    request_denied = PermissionRequest(
        tool_name="write_file",
        arguments={},
        required_level=PermissionLevel.WRITE,
    )
    assert not check_permission(request_denied, agent=agent)


def test_permission_check_agent_level():
    """Test dat het permission level uit het agent profile wordt gebruikt."""
    agent = AgentProfile(
        name="read-only",
        trust_level=TrustLevel.EXTERNAL,
        permission_level=PermissionLevel.READ,
    )
    # WRITE vereist maar agent heeft alleen READ
    request = PermissionRequest(
        tool_name="write_file",
        arguments={},
        required_level=PermissionLevel.WRITE,
    )
    assert not check_permission(request, agent=agent)


def test_permission_check_admin_for_critical():
    """Test dat CRITICAL risk altijd ADMIN vereist."""
    agent = AgentProfile(
        name="exec-user",
        trust_level=TrustLevel.TRUSTED,
        permission_level=PermissionLevel.EXECUTE,
    )
    request = PermissionRequest(
        tool_name="some_tool",
        arguments={},
        required_level=PermissionLevel.EXECUTE,
        risk_level=RiskLevel.CRITICAL,
    )
    assert not check_permission(request, agent=agent)

    admin_agent = AgentProfile(
        name="admin-user",
        trust_level=TrustLevel.OWNER,
        permission_level=PermissionLevel.ADMIN,
    )
    assert check_permission(request, agent=admin_agent)


def test_permission_check_without_agent_uses_global():
    """Test dat zonder agent profile de globale level wordt gebruikt."""
    from cortexbot.security.permissions import set_permission_level, get_permission_level

    original = get_permission_level()
    try:
        set_permission_level(PermissionLevel.EXECUTE)
        request = PermissionRequest(
            tool_name="shell_exec",
            arguments={},
            required_level=PermissionLevel.EXECUTE,
        )
        assert check_permission(request)
    finally:
        set_permission_level(original)


def test_empty_whitelist_blocks_all_tools():
    """Test dat een lege whitelist (niet None) alle tools blokkeert."""
    agent = AgentProfile(
        name="no-tools",
        trust_level=TrustLevel.EXTERNAL,
        permission_level=PermissionLevel.READ,
        allowed_tools=[],  # Lege lijst = niets toegestaan
    )
    request = PermissionRequest(
        tool_name="read_file",
        arguments={},
        required_level=PermissionLevel.READ,
    )
    assert not check_permission(request, agent=agent)


def test_none_whitelist_allows_all_tools():
    """Test dat None whitelist alle tools toestaat (afhankelijk van level)."""
    agent = AgentProfile(
        name="full-access",
        trust_level=TrustLevel.OWNER,
        permission_level=PermissionLevel.ADMIN,
        allowed_tools=None,
    )
    request = PermissionRequest(
        tool_name="any_tool",
        arguments={},
        required_level=PermissionLevel.EXECUTE,
    )
    assert check_permission(request, agent=agent)
