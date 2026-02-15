"""ManageMemos tool -- owner beheer van memo's uit het receptionist systeem."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.store.database import Database
from cortexbot.tools.base import Tool

_MEMO_LIST_LIMIT = 10
_SNOOZE_RE = re.compile(r"(\d+)\s*(uur|uren|dag|dagen|d|h|u)", re.IGNORECASE)


def _parse_snooze_duration(text: str) -> timedelta | None:
    """Parse '2 dagen', '4 uur', etc. naar een timedelta."""
    match = _SNOOZE_RE.search(text)
    if not match:
        return None
    amount = int(match.group(1))
    unit = match.group(2).lower()
    if unit in ("dag", "dagen", "d"):
        return timedelta(days=amount)
    if unit in ("uur", "uren", "h", "u"):
        return timedelta(hours=amount)
    return None


class ManageMemos(Tool):
    """Beheer memo's als owner: bekijk, snooze, markeer als afgehandeld."""

    name = "manage_memos"
    description = (
        "Beheer memo's die binnengekomen zijn via het receptionist systeem. "
        "Acties: list (openstaande memo's), view (detail + markeer als gezien), "
        "snooze (stel herinnering uit), act (markeer als afgehandeld), "
        "stats (overzicht van memo aantallen)."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(self, db: Database) -> None:
        self._db = db

    active_agent_profile: Any = None

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "list": self._list,
            "view": self._view,
            "snooze": self._snooze,
            "act": self._act,
            "stats": self._stats,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return await actions[action](**kwargs)

    async def _list(self, limit: int = _MEMO_LIST_LIMIT, **_: Any) -> str:
        limit = min(limit, 25)
        memos = await self._db.query(
            "memos",
            where="status NOT IN ('acted', 'expired')",
            order_by=(
                "CASE urgency "
                "WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 "
                "WHEN 'normal' THEN 2 WHEN 'low' THEN 3 END, "
                "created_at DESC"
            ),
            limit=limit,
        )

        if not memos:
            return "Geen openstaande memo's."

        lines = []
        for m in memos:
            urgency_tag = ""
            if m["urgency"] in ("urgent", "high"):
                urgency_tag = f" [{m['urgency'].upper()}]"
            status_tag = f" ({m['status']})" if m["status"] != "notified" else ""
            lines.append(
                f"- [{m['id']}]{urgency_tag} {m['subject']} "
                f"-- van {m['sender_name']} ({m['created_at'][:16]}){status_tag}"
            )
        return "\n".join(lines)

    async def _view(self, memo_id: str = "", **_: Any) -> str:
        if not memo_id:
            return "Parameter 'memo_id' is vereist."

        memo = await self._db.fetch_one(
            "SELECT * FROM memos WHERE id = ?", (memo_id,)
        )
        if not memo:
            return f"Memo '{memo_id}' niet gevonden."

        # Markeer als gezien als het nog notified was
        if memo["status"] == "notified":
            await self._db.execute(
                "UPDATE memos SET status = 'seen', seen_at = datetime('now') WHERE id = ? AND status = 'notified'",
                (memo_id,),
            )

        return json.dumps({
            "id": memo["id"],
            "subject": memo["subject"],
            "body": memo["body"],
            "urgency": memo["urgency"],
            "status": memo["status"],
            "sender": memo["sender_name"],
            "platform": memo["sender_platform"],
            "created_at": memo["created_at"],
            "snoozed_until": memo.get("snoozed_until"),
            "reminder_count": memo["reminder_count"],
        }, indent=2, ensure_ascii=False)

    async def _snooze(self, memo_id: str = "", duration: str = "", **_: Any) -> str:
        if not memo_id:
            return "Parameter 'memo_id' is vereist."
        if not duration:
            return "Parameter 'duration' is vereist (bijv. '2 dagen', '4 uur')."

        delta = _parse_snooze_duration(duration)
        if not delta:
            return f"Kan '{duration}' niet interpreteren. Gebruik bijv. '2 dagen' of '4 uur'."

        memo = await self._db.fetch_one(
            "SELECT id, status FROM memos WHERE id = ?", (memo_id,)
        )
        if not memo:
            return f"Memo '{memo_id}' niet gevonden."

        snoozed_until = (datetime.now() + delta).isoformat()
        await self._db.execute(
            "UPDATE memos SET status = 'snoozed', snoozed_until = ? WHERE id = ?",
            (snoozed_until, memo_id),
        )
        logger.info("Memo {} gesnoozed tot {}", memo_id, snoozed_until[:16])
        return f"Memo gesnoozed tot {snoozed_until[:16]}."

    async def _act(self, memo_id: str = "", note: str = "", **_: Any) -> str:
        if not memo_id:
            return "Parameter 'memo_id' is vereist."

        memo = await self._db.fetch_one(
            "SELECT id, subject, status FROM memos WHERE id = ?", (memo_id,)
        )
        if not memo:
            return f"Memo '{memo_id}' niet gevonden."

        metadata = {}
        if note:
            metadata["action_note"] = note[:500]

        await self._db.execute(
            "UPDATE memos SET status = 'acted', acted_at = datetime('now'), "
            "metadata = ? WHERE id = ?",
            (json.dumps(metadata), memo_id),
        )
        logger.info("Memo {} afgehandeld: {}", memo_id, memo["subject"][:40])
        return f"Memo '{memo['subject']}' gemarkeerd als afgehandeld."

    async def _stats(self, **_: Any) -> str:
        counts = {}
        for status in ("notified", "seen", "snoozed", "acted", "expired"):
            counts[status] = await self._db.count(
                "memos", where="status = ?", params=(status,)
            )

        total_open = counts["notified"] + counts["seen"] + counts["snoozed"]
        return (
            f"Memo's overzicht:\n"
            f"  Openstaand: {total_open} "
            f"(nieuw: {counts['notified']}, gezien: {counts['seen']}, gesnoozed: {counts['snoozed']})\n"
            f"  Afgehandeld: {counts['acted']}\n"
            f"  Verlopen: {counts['expired']}"
        )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "view", "snooze", "act", "stats"],
                    "description": "De actie om uit te voeren.",
                },
                "memo_id": {
                    "type": "string",
                    "description": "ID van de memo (voor view/snooze/act).",
                },
                "duration": {
                    "type": "string",
                    "description": "Snooze duur (bijv. '2 dagen', '4 uur'). Alleen voor snooze actie.",
                },
                "note": {
                    "type": "string",
                    "description": "Optionele notitie bij het afhandelen (voor act actie).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max aantal memo's bij list (default 10, max 25).",
                },
            },
            "required": ["action"],
        }
