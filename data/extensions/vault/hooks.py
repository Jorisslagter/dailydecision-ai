"""Vault hooks -- audit logging en secret redactie."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from cortexbot.brain.hooks import HookResult

# Cache voor bekende secret values (voor redactie)
_secret_cache: list[str] = []
_cache_timestamp: float = 0.0
_CACHE_TTL_SECONDS = 60.0

# Referenties gezet door VaultExtension.setup()
_context = None
_backend = None


def invalidate_cache() -> None:
    """Invalideer de secret cache (aangeroepen na set/delete)."""
    global _cache_timestamp
    _cache_timestamp = 0.0


async def _refresh_cache() -> None:
    """Ververs de secret cache als de TTL verlopen is."""
    global _secret_cache, _cache_timestamp
    now = time.monotonic()
    if now - _cache_timestamp < _CACHE_TTL_SECONDS:
        return

    if not _backend:
        _secret_cache = []
        _cache_timestamp = now
        return

    try:
        keys = await _backend.list_keys()
        values = []
        for key_path in keys:
            parts = key_path.split("/", 1)
            if len(parts) == 2:
                category, key = parts
            else:
                category, key = "default", parts[0]
            val = await _backend.get(key, category)
            if val and len(val) >= 8:  # Skip te korte waarden (false positives)
                values.append(val)
        _secret_cache = values
        _cache_timestamp = now
    except Exception as e:
        logger.debug("Vault secret cache refresh mislukt: {}", e)
        _secret_cache = []
        _cache_timestamp = now


async def audit_vault_access(
    data: Any = None,
    tool_name: str = "",
    arguments: dict[str, Any] | None = None,
    result: str = "",
    **kwargs: Any,
) -> HookResult:
    """POST_TOOL_CALL hook: log vault operaties naar audit_log."""
    if not tool_name.startswith("ext_vault_vault_"):
        return HookResult()

    if not _context:
        return HookResult()

    args = arguments or {}
    try:
        await _context.insert_db("audit_log", {
            "event_type": f"vault.{tool_name.removeprefix('ext_vault_')}",
            "task_id": kwargs.get("task_id", ""),
            "details": str({
                "key": args.get("key", ""),
                "category": args.get("category", "default"),
                # Nooit waarden loggen
            }),
        })
    except Exception as e:
        logger.debug("Vault audit log mislukt: {}", e)

    # Invalideer cache bij mutaties
    if any(op in tool_name for op in ("set", "delete")):
        invalidate_cache()

    return HookResult()


async def redact_vault_secrets(
    data: Any = None,
    **kwargs: Any,
) -> HookResult:
    """PRE_RESPONSE hook: vervang bekende secret values door [VAULT:REDACTED]."""
    if not isinstance(data, str) or not data:
        return HookResult()

    await _refresh_cache()
    if not _secret_cache:
        return HookResult()

    modified = data
    for secret in _secret_cache:
        if secret in modified:
            modified = modified.replace(secret, "[VAULT:REDACTED]")

    if modified != data:
        return HookResult(modified=True, data=modified)
    return HookResult()
