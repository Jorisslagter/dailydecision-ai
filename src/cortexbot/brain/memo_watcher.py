"""MemoWatcher -- achtergrond pulse loop voor memo reminders en expiry."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from cortexbot.bus.queue import MessageBus
    from cortexbot.config import Settings
    from cortexbot.store.database import Database


class MemoWatcher:
    """Bewaakt openstaande memo's en stuurt reminders naar de owner.

    Reminder schema (configureerbaar via CORTEX_MEMO_REMINDER_HOURS):
    - Na 4 uur: eerste reminder
    - Na 24 uur: tweede reminder
    - Na 48 uur: derde reminder
    - Na 168 uur (1 week): markeer als expired

    Snoozed memo's worden teruggezet naar 'notified' als snoozed_until verstreken is.
    """

    def __init__(
        self,
        db: Database,
        bus: MessageBus,
        settings: Settings,
        owner_connection_id: str = "",
        owner_recipient_id: str = "",
    ) -> None:
        self._db = db
        self._bus = bus
        self._settings = settings
        self._owner_connection_id = owner_connection_id
        self._owner_recipient_id = owner_recipient_id
        self._pulse_task: asyncio.Task | None = None

        # Parse reminder thresholds
        hours_str = getattr(settings, "memo_reminder_hours", "4,24,48,168")
        self._reminder_hours = [int(h.strip()) for h in hours_str.split(",")]
        self._expiry_hours = getattr(settings, "memo_expiry_hours", 168)
        self._interval = getattr(settings, "memo_check_interval", 300)

    def start(self) -> None:
        """Start de achtergrond pulse loop."""
        if self._pulse_task and not self._pulse_task.done():
            return
        self._pulse_task = asyncio.create_task(self._pulse_loop())
        logger.info(
            "MemoWatcher gestart (interval={}s, reminders={}h)",
            self._interval,
            self._reminder_hours,
        )

    async def stop(self) -> None:
        """Stop de pulse loop."""
        if self._pulse_task and not self._pulse_task.done():
            self._pulse_task.cancel()
            try:
                await self._pulse_task
            except asyncio.CancelledError:
                pass
        logger.info("MemoWatcher gestopt")

    async def _pulse_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._interval)
                try:
                    await self._pulse()
                except Exception as e:
                    logger.error("MemoWatcher pulse fout: {}", e)
        except asyncio.CancelledError:
            logger.info("MemoWatcher pulse loop gestopt")

    async def _pulse(self) -> None:
        """Check en verwerk openstaande memo's."""
        now = datetime.now()

        # 1. Reset gesnoozde memo's waarvan snoozed_until verstreken is
        await self._unsnoooze_expired(now)

        # 2. Stuur reminders voor ongelezen memo's
        await self._send_reminders(now)

        # 3. Markeer verlopen memo's
        await self._expire_old_memos(now)

    async def _unsnoooze_expired(self, now: datetime) -> None:
        """Reset gesnoozde memo's terug naar 'notified'."""
        now_iso = now.isoformat()
        await self._db.execute(
            "UPDATE memos SET status = 'notified', snoozed_until = NULL "
            "WHERE status = 'snoozed' AND snoozed_until <= ?",
            (now_iso,),
        )

    async def _send_reminders(self, now: datetime) -> None:
        """Stuur reminders voor memo's die te lang ongelezen zijn."""
        if not self._owner_connection_id:
            return

        max_reminders = len(self._reminder_hours)

        # Haal memo's op die een reminder nodig hebben
        memos = await self._db.query(
            "memos",
            where="status IN ('notified', 'seen') AND reminder_count < ?",
            params=(max_reminders,),
            order_by="created_at ASC",
        )

        from cortexbot.bus.events import OutboundMessage

        for memo in memos:
            created_at = datetime.fromisoformat(memo["created_at"])
            current_count = memo["reminder_count"]

            # Bepaal het volgende reminder moment
            if current_count >= len(self._reminder_hours):
                continue
            next_threshold_hours = self._reminder_hours[current_count]
            next_reminder_at = created_at + timedelta(hours=next_threshold_hours)

            if now < next_reminder_at:
                continue

            # Atomaire update: alleen als reminder_count nog hetzelfde is
            await self._db.execute(
                "UPDATE memos SET reminder_count = ?, notified_at = datetime('now') "
                "WHERE id = ? AND reminder_count = ?",
                (current_count + 1, memo["id"], current_count),
            )

            urgency_prefix = ""
            if memo["urgency"] in ("urgent", "high"):
                urgency_prefix = f"[{memo['urgency'].upper()}] "

            reminder_num = current_count + 1
            content = (
                f"{urgency_prefix}[reminder {reminder_num}/{max_reminders}] "
                f"Ongelezen memo van {memo['sender_name']}: {memo['subject']}"
            )

            metadata = {}
            if self._owner_recipient_id:
                metadata["recipient_id"] = self._owner_recipient_id

            msg = OutboundMessage(
                content=content,
                source=self._owner_connection_id,
                notification_type="memo_reminder",
                metadata=metadata,
            )
            await self._bus.publish_outbound(msg)
            logger.info(
                "Memo reminder {}/{} voor {}: {}",
                reminder_num, max_reminders, memo["id"], memo["subject"][:40],
            )

    async def _expire_old_memos(self, now: datetime) -> None:
        """Markeer memo's die ouder zijn dan de expiry threshold als expired."""
        cutoff = (now - timedelta(hours=self._expiry_hours)).isoformat()
        result = await self._db.execute(
            "UPDATE memos SET status = 'expired' "
            "WHERE status IN ('notified', 'seen') AND created_at <= ?",
            (cutoff,),
        )
