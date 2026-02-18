"""FollowUpWatcher -- achtergrond pulse loop voor follow-up tracking op uitgaande berichten."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Callable, Coroutine

from loguru import logger

if TYPE_CHECKING:
    from cortexbot.config import Settings
    from cortexbot.store.database import Database

# Type alias voor de callback die een follow-up taak triggert
FollowUpCallback = Callable[..., Coroutine[Any, Any, None]]


class FollowUpWatcher:
    """Bewaakt uitgaande berichten en stuurt follow-ups als er geen reactie komt.

    Volgt het MemoWatcher-patroon: async pulse loop die periodiek de database
    checkt op pending follow-ups.

    Statussen:
    - awaiting_reply: wacht op reactie van de ontvanger
    - sending: follow-up wordt momenteel gegenereerd (lock tegen race conditions)
    - replied: ontvanger heeft gereageerd
    - expired: max follow-ups bereikt of verlopen na X dagen
    - escalated: doorgestuurd naar owner na max follow-ups
    """

    def __init__(
        self,
        db: Database,
        settings: Settings,
        on_followup: FollowUpCallback | None = None,
        on_escalate: FollowUpCallback | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._on_followup = on_followup
        self._on_escalate = on_escalate
        self._pulse_task: asyncio.Task | None = None
        self._interval = settings.followup_check_interval
        self._expire_days = settings.followup_expire_after_days

    def start(self) -> None:
        """Start de achtergrond pulse loop."""
        if self._pulse_task and not self._pulse_task.done():
            return
        self._pulse_task = asyncio.create_task(self._pulse_loop())
        logger.info(
            "FollowUpWatcher gestart (interval={}s, expire={}d)",
            self._interval,
            self._expire_days,
        )

    async def stop(self) -> None:
        """Stop de pulse loop."""
        if self._pulse_task and not self._pulse_task.done():
            self._pulse_task.cancel()
            try:
                await self._pulse_task
            except asyncio.CancelledError:
                pass
        logger.info("FollowUpWatcher gestopt")

    async def register_followup(
        self,
        connection_id: str,
        reply_to: str,
        recipient: str,
        recipient_platform_id: str,
        platform: str,
        original_content: str,
        original_task_id: str = "",
        follow_up_after_hours: float | None = None,
        max_follow_ups: int | None = None,
        escalate_to_owner: bool = False,
        follow_up_style: str = "friendly",
        custom_instruction: str = "",
        session_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Registreer een nieuw follow-up tracking item.

        Returns: het follow-up ID.
        """
        hours = follow_up_after_hours or self._settings.followup_default_hours
        max_fu = max_follow_ups if max_follow_ups is not None else self._settings.followup_max_default
        followup_id = uuid.uuid4().hex[:12]
        now = datetime.now()
        next_check = now + timedelta(hours=hours)

        await self._db.insert("followups", {
            "id": followup_id,
            "connection_id": connection_id,
            "reply_to": reply_to,
            "recipient": recipient,
            "recipient_platform_id": recipient_platform_id,
            "platform": platform,
            "original_content": original_content[:500],  # Privacy: beperk opgeslagen content
            "original_task_id": original_task_id,
            "follow_up_after_hours": hours,
            "max_follow_ups": max_fu,
            "escalate_to_owner": 1 if escalate_to_owner else 0,
            "follow_up_style": follow_up_style if follow_up_style in ("friendly", "formal", "urgent") else "friendly",
            "custom_instruction": custom_instruction[:500],
            "status": "awaiting_reply",
            "follow_up_count": 0,
            "next_check_at": next_check.isoformat(),
            "session_id": session_id,
            "metadata": str(metadata or {}),
        })

        logger.info(
            "Follow-up geregistreerd: id={}, recipient={}, platform={}, check_at={}",
            followup_id, recipient or recipient_platform_id, platform,
            next_check.strftime("%Y-%m-%d %H:%M"),
        )
        return followup_id

    async def check_reply(
        self,
        sender_platform_id: str,
        platform: str,
        reply_to: str = "",
    ) -> int:
        """Markeer matchende follow-ups als replied.

        Matcht op recipient_platform_id + platform. Voor DMs is dit voldoende.
        Voor groepen wordt ook op reply_to gematched.

        Returns: aantal gesloten follow-ups.
        """
        if not sender_platform_id or not platform:
            return 0

        # Atomaire update: alleen als status nog awaiting_reply of sending is
        if reply_to:
            # Groepsgesprek: match op reply_to (channel/thread)
            sql = (
                "UPDATE followups SET status = 'replied', replied_at = datetime('now') "
                "WHERE status IN ('awaiting_reply', 'sending') "
                "AND recipient_platform_id = ? AND platform = ? AND reply_to = ?"
            )
            params = (sender_platform_id, platform, reply_to)
        else:
            # DM: match op platform_id + platform
            sql = (
                "UPDATE followups SET status = 'replied', replied_at = datetime('now') "
                "WHERE status IN ('awaiting_reply', 'sending') "
                "AND recipient_platform_id = ? AND platform = ?"
            )
            params = (sender_platform_id, platform)

        cursor = await self._db.db.execute(sql, params)
        count = cursor.rowcount
        await self._db.db.commit()

        if count > 0:
            logger.info(
                "Follow-up(s) gesloten door reply: {} van {} op {}",
                count, sender_platform_id, platform,
            )
        return count

    async def get_active_followups(self, limit: int = 50) -> list[dict[str, Any]]:
        """Haal actieve follow-ups op (voor status/debug)."""
        return await self._db.query(
            "followups",
            where="status IN ('awaiting_reply', 'sending')",
            order_by="next_check_at ASC",
            limit=limit,
        )

    async def _pulse_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._interval)
                try:
                    await self._pulse()
                except Exception as e:
                    logger.error("FollowUpWatcher pulse fout: {}", e)
        except asyncio.CancelledError:
            logger.info("FollowUpWatcher pulse loop gestopt")

    async def _pulse(self) -> None:
        """Check en verwerk pending follow-ups."""
        now = datetime.now()

        # 1. Expire oude follow-ups
        await self._expire_old(now)

        # 2. Reset stuck 'sending' status (> 5 min oud)
        stuck_cutoff = (now - timedelta(minutes=5)).isoformat()
        await self._db.execute(
            "UPDATE followups SET status = 'awaiting_reply' "
            "WHERE status = 'sending' AND next_check_at < ?",
            (stuck_cutoff,),
        )

        # 3. Check follow-ups die een actie nodig hebben
        now_iso = now.isoformat()
        pending = await self._db.query(
            "followups",
            where="status = 'awaiting_reply' AND next_check_at <= ?",
            params=(now_iso,),
            order_by="next_check_at ASC",
            limit=10,
        )

        for fu in pending:
            await self._handle_pending(fu, now)

    async def _handle_pending(self, fu: dict[str, Any], now: datetime) -> None:
        """Verwerk een enkele pending follow-up."""
        fu_id = fu["id"]
        count = fu["follow_up_count"]
        max_fu = fu["max_follow_ups"]

        if count >= max_fu:
            # Max bereikt
            if fu["escalate_to_owner"]:
                await self._escalate(fu)
            else:
                await self._db.execute(
                    "UPDATE followups SET status = 'expired' WHERE id = ? AND status = 'awaiting_reply'",
                    (fu_id,),
                )
                logger.info("Follow-up {} verlopen (max {} bereikt)", fu_id, max_fu)
            return

        # Lock: zet status naar 'sending' (race condition bescherming)
        cursor = await self._db.db.execute(
            "UPDATE followups SET status = 'sending' "
            "WHERE id = ? AND status = 'awaiting_reply'",
            (fu_id,),
        )
        await self._db.db.commit()
        if cursor.rowcount == 0:
            # Al gewijzigd door check_reply of andere pulse
            return

        # Laatste check: is er intussen een reply binnengekomen?
        current = await self._db.fetch_one(
            "SELECT status FROM followups WHERE id = ?", (fu_id,)
        )
        if not current or current["status"] != "sending":
            return

        # Bereken next_check met exponentieel backoff
        hours = fu["follow_up_after_hours"]
        next_count = count + 1
        backoff_hours = hours * (next_count + 1)
        next_check = now + timedelta(hours=backoff_hours)

        # Trigger follow-up via callback
        if self._on_followup:
            try:
                await self._on_followup(
                    followup_id=fu_id,
                    connection_id=fu["connection_id"],
                    reply_to=fu["reply_to"],
                    recipient=fu["recipient"],
                    recipient_platform_id=fu["recipient_platform_id"],
                    platform=fu["platform"],
                    original_content=fu["original_content"],
                    follow_up_count=next_count,
                    max_follow_ups=max_fu,
                    follow_up_style=fu["follow_up_style"],
                    custom_instruction=fu["custom_instruction"],
                    session_id=fu["session_id"],
                )
            except Exception as e:
                logger.error("Follow-up callback mislukt voor {}: {}", fu_id, e)
                # Reset naar awaiting zodat het opnieuw geprobeerd wordt
                await self._db.execute(
                    "UPDATE followups SET status = 'awaiting_reply' WHERE id = ?",
                    (fu_id,),
                )
                return

        # Update tellers en next_check
        await self._db.execute(
            "UPDATE followups SET "
            "status = 'awaiting_reply', "
            "follow_up_count = ?, "
            "last_follow_up_at = datetime('now'), "
            "next_check_at = ? "
            "WHERE id = ?",
            (next_count, next_check.isoformat(), fu_id),
        )
        logger.info(
            "Follow-up #{}/{} verstuurd voor {}, volgende check: {}",
            next_count, max_fu, fu_id, next_check.strftime("%Y-%m-%d %H:%M"),
        )

    async def _escalate(self, fu: dict[str, Any]) -> None:
        """Escaleer naar owner na max follow-ups."""
        fu_id = fu["id"]

        if self._on_escalate:
            try:
                await self._on_escalate(
                    followup_id=fu_id,
                    connection_id=fu["connection_id"],
                    recipient=fu["recipient"],
                    recipient_platform_id=fu["recipient_platform_id"],
                    platform=fu["platform"],
                    original_content=fu["original_content"],
                    follow_up_count=fu["follow_up_count"],
                )
            except Exception as e:
                logger.error("Escalatie callback mislukt voor {}: {}", fu_id, e)

        await self._db.execute(
            "UPDATE followups SET status = 'escalated' WHERE id = ? AND status IN ('awaiting_reply', 'sending')",
            (fu_id,),
        )
        logger.info("Follow-up {} geescaleerd naar owner", fu_id)

    async def _expire_old(self, now: datetime) -> None:
        """Markeer follow-ups die ouder zijn dan expire_days als expired."""
        cutoff = (now - timedelta(days=self._expire_days)).isoformat()
        await self._db.execute(
            "UPDATE followups SET status = 'expired' "
            "WHERE status IN ('awaiting_reply', 'sending') AND sent_at <= ?",
            (cutoff,),
        )
