"""Permission level checks voor tool executie."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cortexbot.models.types import PermissionLevel, PermissionRequest, RiskLevel

if TYPE_CHECKING:
    from cortexbot.models.agents import AgentProfile

# Hogere index = meer rechten
_LEVEL_ORDER = [PermissionLevel.READ, PermissionLevel.WRITE, PermissionLevel.EXECUTE, PermissionLevel.ADMIN]

# Huidige sessie-permissie (fallback als geen agent profile beschikbaar)
_current_level = PermissionLevel.EXECUTE


def set_permission_level(level: PermissionLevel) -> None:
    global _current_level
    _current_level = level


def get_permission_level() -> PermissionLevel:
    return _current_level


def has_permission(required: PermissionLevel, level: PermissionLevel | None = None) -> bool:
    effective = level or _current_level
    current_idx = _LEVEL_ORDER.index(effective)
    required_idx = _LEVEL_ORDER.index(required)
    return current_idx >= required_idx


def check_permission(
    request: PermissionRequest, agent: AgentProfile | None = None
) -> bool:
    """Check permissie op basis van agent profile of globale sessie level.

    Check volgorde (strengste wint):
    1. Tool blacklist -- altijd geblokkeerd
    2. Tool whitelist -- alleen toegestaan als gespecificeerd
    3. CRITICAL risk vereist ADMIN
    4. Permission level hiërarchie
    """
    if agent:
        # Blacklist: altijd gecontroleerd
        if agent.blocked_tools and request.tool_name in agent.blocked_tools:
            return False
        # Whitelist: als gespecificeerd, moet de tool erin staan
        if agent.allowed_tools is not None and request.tool_name not in agent.allowed_tools:
            return False
        # Gebruik permission level uit agent profile
        level = agent.permission_level
    else:
        level = _current_level

    if request.risk_level == RiskLevel.CRITICAL:
        return level == PermissionLevel.ADMIN

    return has_permission(request.required_level, level)
