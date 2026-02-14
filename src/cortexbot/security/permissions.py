"""Permission level checks voor tool executie."""

from __future__ import annotations

from cortexbot.models.types import PermissionLevel, PermissionRequest, RiskLevel

# Hogere index = meer rechten
_LEVEL_ORDER = [PermissionLevel.READ, PermissionLevel.WRITE, PermissionLevel.EXECUTE, PermissionLevel.ADMIN]

# Huidige sessie-permissie (kan later per-user worden)
_current_level = PermissionLevel.EXECUTE


def set_permission_level(level: PermissionLevel) -> None:
    global _current_level
    _current_level = level


def get_permission_level() -> PermissionLevel:
    return _current_level


def has_permission(required: PermissionLevel) -> bool:
    current_idx = _LEVEL_ORDER.index(_current_level)
    required_idx = _LEVEL_ORDER.index(required)
    return current_idx >= required_idx


def check_permission(request: PermissionRequest) -> bool:
    """Check of de huidige sessie de gevraagde permissie heeft."""
    if request.risk_level == RiskLevel.CRITICAL:
        return _current_level == PermissionLevel.ADMIN
    return has_permission(request.required_level)
