"""Hook die tool calls logt naar een JSONL bestand."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cortexbot.brain.hooks import HookResult


async def log_call(
    data: Any = None,
    tool_name: str = "",
    arguments: dict[str, Any] | None = None,
    result: str = "",
    **kwargs: Any,
) -> HookResult:
    """Log een tool call naar een JSONL bestand."""
    log_dir = Path("data/extensions/tool_logger/data")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "tool_calls.jsonl"

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": tool_name,
        "arguments": arguments or {},
        "result_preview": str(result)[:200],
        "success": not str(result).startswith(("Error", "GEBLOKKEERD")),
    }

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return HookResult()
