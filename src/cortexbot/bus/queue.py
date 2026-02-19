"""Async message bus op basis van asyncio.Queue met debounce/batching."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Callable, Coroutine

from loguru import logger

from cortexbot.bus.events import Interrupt, InboundMessage, OutboundMessage
from cortexbot.models.types import Task

# Type alias voor batch key
BatchKey = tuple[str, str, str]  # (source, reply_to, session_id)


class MessageBus:
    # Maximaal aantal concurrent sessie-handlers
    MAX_CONCURRENT_SESSIONS = 10

    def __init__(self) -> None:
        self._inbound: asyncio.Queue[InboundMessage] = asyncio.Queue()
        self._outbound: asyncio.Queue[OutboundMessage] = asyncio.Queue()
        self._adapter_queues: dict[str, asyncio.Queue[OutboundMessage]] = {}
        self._handlers: list[Callable[[InboundMessage], Coroutine[Any, Any, None]]] = []
        # Reply waiters: correlation_id -> Future[str]
        self._reply_waiters: dict[str, asyncio.Future[str]] = {}

        # --- Debounce / batching state ---
        self._debounce_windows: dict[str, float] = {}  # source -> seconds
        self._default_debounce: float = 1.5
        self._max_wait: float = 5.0
        self._bypass_sources: set[str] = set()
        # Interrupt handler: callback geregistreerd door Cortex
        self._interrupt_handler: Callable | None = None
        self._pending_batches: dict[BatchKey, list[InboundMessage]] = {}
        self._batch_first_arrival: dict[BatchKey, float] = {}  # monotonic timestamp
        self._debounce_timers: dict[BatchKey, asyncio.Task[None]] = {}
        self._ready_batches: asyncio.Queue[list[InboundMessage]] = asyncio.Queue()
        self._processing_keys: set[BatchKey] = set()
        self._busy_buffers: dict[BatchKey, list[InboundMessage]] = {}
        self._debounce_enabled: bool = False
        self._background_tasks: list[asyncio.Task[None]] = []
        # Concurrent session handling
        self._active_tasks: set[asyncio.Task[None]] = set()
        self._concurrency_sem = asyncio.Semaphore(self.MAX_CONCURRENT_SESSIONS)
        self._shutting_down: bool = False

    def configure_debounce(
        self,
        default_seconds: float = 1.5,
        overrides: dict[str, float] | None = None,
        bypass_sources: set[str] | None = None,
        max_wait_seconds: float = 5.0,
    ) -> None:
        """Configureer debounce timing per adapter."""
        self._default_debounce = default_seconds
        self._debounce_windows = overrides or {}
        self._bypass_sources = bypass_sources or set()
        self._max_wait = max_wait_seconds
        self._debounce_enabled = True

    def register_adapter(self, adapter_id: str) -> None:
        """Registreer een adapter met een dedicated outbound queue."""
        if adapter_id not in self._adapter_queues:
            self._adapter_queues[adapter_id] = asyncio.Queue()

    async def publish_inbound(self, message: InboundMessage) -> None:
        # Geen nieuwe berichten accepteren tijdens shutdown
        if self._shutting_down:
            logger.debug("Bericht geweigerd tijdens shutdown: {}", message.source)
            return
        # Short-circuit: resolve reply waiters direct bij publicatie.
        # Dit voorkomt deadlocks: de handler die op de reply wacht blokkeert
        # de dispatcher, waardoor de reply nooit verwerkt zou worden.
        if message.correlation_id and self.has_reply_waiter(message.correlation_id):
            self.resolve_reply(message.correlation_id, message.task.description)
            return
        await self._inbound.put(message)

    async def publish_outbound(self, message: OutboundMessage) -> None:
        """Publiceer naar de adapter-specifieke queue, of de globale fallback."""
        if message.source and message.source in self._adapter_queues:
            await self._adapter_queues[message.source].put(message)
        else:
            await self._outbound.put(message)

    async def get_inbound(self, timeout: float | None = None) -> InboundMessage:
        if timeout:
            return await asyncio.wait_for(self._inbound.get(), timeout=timeout)
        return await self._inbound.get()

    async def get_outbound(
        self, timeout: float | None = None, adapter_id: str | None = None
    ) -> OutboundMessage:
        """Haal een outbound bericht op. Met adapter_id uit de adapter-specifieke queue."""
        queue = self._adapter_queues.get(adapter_id) if adapter_id else None
        queue = queue or self._outbound
        if timeout:
            return await asyncio.wait_for(queue.get(), timeout=timeout)
        return await queue.get()

    def on_inbound(self, handler: Callable[[InboundMessage], Coroutine[Any, Any, None]]) -> None:
        self._handlers.append(handler)

    async def dispatch_inbound(self) -> None:
        """Luister continu op inbound berichten en dispatch naar handlers.

        Als debounce is geconfigureerd, worden berichten eerst gegroepeerd
        voordat ze naar handlers gaan. Anders: direct dispatch (legacy).
        """
        if not self._debounce_enabled:
            # Legacy: direct dispatch zonder batching
            await self._dispatch_direct()
            return

        # Start feeder + processor als parallelle tasks
        feeder = asyncio.create_task(self._debounce_feeder())
        processor = asyncio.create_task(self._batch_processor())
        self._background_tasks.extend([feeder, processor])

        try:
            await asyncio.gather(feeder, processor)
        except asyncio.CancelledError:
            feeder.cancel()
            processor.cancel()
            self._cleanup_timers()

    async def _dispatch_direct(self) -> None:
        """Legacy dispatch: elk bericht direct naar handlers."""
        while True:
            message = await self._inbound.get()
            # Reply waiters direct resolven om deadlock te voorkomen:
            # handler wacht op reply future, maar reply kan pas verwerkt
            # worden als handler klaar is → deadlock.
            if message.correlation_id and self.has_reply_waiter(message.correlation_id):
                self.resolve_reply(message.correlation_id, message.task.description)
                continue
            for handler in self._handlers:
                await handler(message)

    # --- Debounce feeder ---

    def _batch_key(self, message: InboundMessage) -> BatchKey:
        """Bepaal de batch key voor een bericht."""
        return (message.source, message.reply_to, message.session_id)

    def _get_debounce_delay(self, source: str) -> float:
        """Haal debounce delay op voor een bron."""
        return self._debounce_windows.get(source, self._default_debounce)

    async def _debounce_feeder(self) -> None:
        """Leest van inbound queue, groepeert berichten per batch key."""
        while True:
            message = await self._inbound.get()

            # Reply waiters direct resolven om deadlock te voorkomen:
            # _batch_processor wacht op handler, handler wacht op reply future,
            # reply zit op _ready_batches maar wordt niet gelezen → deadlock.
            if message.correlation_id and self.has_reply_waiter(message.correlation_id):
                self.resolve_reply(message.correlation_id, message.task.description)
                continue

            # Bypass sources (bijv. hypothalamus) gaan direct door
            if message.source in self._bypass_sources:
                await self._ready_batches.put([message])
                continue

            # bypass_debounce flag: agent-to-agent berichten nooit bufferen
            if message.bypass_debounce:
                await self._ready_batches.put([message])
                continue

            key = self._batch_key(message)

            # Als deze key al verwerkt wordt: injecteer als follow-up interrupt
            # zodat de lopende agent-loop het bericht direct meepakt.
            # Niet toevoegen aan busy buffer: de interrupt IS het bericht.
            # Bij falen valt _inject_followup_interrupt terug op de inbound queue.
            if key in self._processing_keys:
                if self._interrupt_handler and message.task.description.strip():
                    asyncio.create_task(self._inject_followup_interrupt(message))
                else:
                    self._busy_buffers.setdefault(key, []).append(message)
                    logger.debug("Bericht gebufferd (busy, geen interrupt handler): key={}", key)
                continue

            # Voeg toe aan pending batch
            if key not in self._pending_batches:
                self._pending_batches[key] = []
                self._batch_first_arrival[key] = time.monotonic()
            self._pending_batches[key].append(message)

            # Cancel bestaande timer en start een nieuwe
            old_timer = self._debounce_timers.pop(key, None)
            if old_timer and not old_timer.done():
                old_timer.cancel()

            # Check max_wait: als de batch al lang genoeg wacht, flush direct
            elapsed = time.monotonic() - self._batch_first_arrival[key]
            if elapsed >= self._max_wait:
                logger.debug("Max wait bereikt voor key={}, direct flushen", key)
                await self._flush_batch(key)
            else:
                # Start timer met resterende debounce delay
                delay = self._get_debounce_delay(message.source)
                remaining_max = self._max_wait - elapsed
                effective_delay = min(delay, remaining_max)
                timer = asyncio.create_task(self._debounce_flush(key, effective_delay))
                self._debounce_timers[key] = timer

    def _should_bypass(self, message: InboundMessage) -> bool:
        """Bepaal of een bericht de debounce moet bypassen."""
        # Reply waiter berichten: direct doorsturen
        if message.correlation_id and self.has_reply_waiter(message.correlation_id):
            return True
        # Bypass sources (bijv. hypothalamus)
        if message.source in self._bypass_sources:
            return True
        return False

    async def _debounce_flush(self, key: BatchKey, delay: float) -> None:
        """Timer die na delay de pending batch naar de ready queue flusht."""
        try:
            await asyncio.sleep(delay)
            await self._flush_batch(key)
        except asyncio.CancelledError:
            pass  # Timer geannuleerd door nieuw bericht -- dat is normaal

    async def _flush_batch(self, key: BatchKey) -> None:
        """Verplaats een pending batch naar de ready queue.

        Markeert de key direct als processing om race conditions te voorkomen:
        zonder dit kan de feeder een nieuw bericht oppikken voor dezelfde key
        voordat de batch_processor de key aan processing_keys toevoegt.
        """
        # Cleanup timer referentie
        self._debounce_timers.pop(key, None)
        self._batch_first_arrival.pop(key, None)

        messages = self._pending_batches.pop(key, [])
        if messages:
            self._processing_keys.add(key)
            await self._ready_batches.put(messages)

    # --- Batch processor ---

    async def _batch_processor(self) -> None:
        """Verwerkt ready batches concurrent per sessie.

        Per batch key wordt maar 1 taak tegelijk verwerkt (via _processing_keys).
        Verschillende sessies draaien concurrent via asyncio.create_task().
        Een semaphore beperkt het totaal aantal gelijktijdige handlers.
        """
        while True:
            batch = await self._ready_batches.get()
            if not batch:
                continue

            # Merge tot 1 bericht
            merged = self._merge_batch(batch)

            key = self._batch_key(merged)
            # Key is al in processing_keys (gezet door _flush_batch).
            # Voor bypass berichten die direct in ready_batches gaan, alsnog toevoegen.
            self._processing_keys.add(key)

            # Dispatch als concurrent task -- verschillende sessies lopen parallel
            task = asyncio.create_task(self._handle_batch(key, merged))
            self._active_tasks.add(task)
            task.add_done_callback(self._active_tasks.discard)

    async def _handle_batch(self, key: BatchKey, merged: InboundMessage) -> None:
        """Verwerk een batch onder semaphore met error handling en busy buffer check."""
        async with self._concurrency_sem:
            try:
                for handler in self._handlers:
                    await handler(merged)
            except Exception:
                logger.exception("Fout bij verwerking batch key={}", key)
            finally:
                # Check busy buffer: als er berichten binnenkwamen tijdens verwerking
                buffered = self._busy_buffers.pop(key, None)
                if buffered:
                    # Houd key in processing_keys zodat nieuwe berichten
                    # ook gebufferd worden terwijl we de buffer verwerken
                    logger.debug(
                        "{} gebufferde berichten voor key={}, opnieuw batchen",
                        len(buffered),
                        key,
                    )
                    await self._ready_batches.put(buffered)
                else:
                    self._processing_keys.discard(key)

    @staticmethod
    def _merge_batch(messages: list[InboundMessage]) -> InboundMessage:
        """Voeg meerdere berichten samen tot 1 InboundMessage."""
        if len(messages) == 1:
            return messages[0]

        # Descriptions samenvoegen
        descriptions = [m.task.description for m in messages]
        merged_description = "\n".join(descriptions)

        # Context mergen (laatste overschrijft)
        merged_context: dict[str, Any] = {}
        for m in messages:
            merged_context.update(m.task.context)

        # Bewaar originele correlation_ids voor traceerbaarheid
        original_ids = [m.correlation_id for m in messages]

        # Metadata van het laatste bericht
        last = messages[-1]

        merged_task = Task(
            description=merged_description,
            context=merged_context,
        )

        return InboundMessage(
            task=merged_task,
            session_id=last.session_id,
            source=last.source,
            reply_to=last.reply_to,
            correlation_id=original_ids[0],  # Eerste ID als hoofd-ID
            agent_profile=last.agent_profile,
            timestamp=messages[0].timestamp,  # Tijdstip van eerste bericht
        )

    # --- Cleanup ---

    def _cleanup_timers(self) -> None:
        """Annuleer alle lopende debounce timers."""
        for timer in self._debounce_timers.values():
            if not timer.done():
                timer.cancel()
        self._debounce_timers.clear()
        self._pending_batches.clear()
        self._batch_first_arrival.clear()
        self._busy_buffers.clear()

    async def shutdown(self, drain_timeout: float = 5.0) -> None:
        """Graceful shutdown: stop nieuwe berichten, drain lopende handlers, dan cleanup.

        1. Stop nieuwe inbound berichten
        2. Annuleer debounce timers en flush pending batches
        3. Wacht tot lopende handlers klaar zijn (met timeout)
        4. Cancel alleen wat na de timeout nog draait
        """
        self._shutting_down = True
        self._cleanup_timers()

        # Stop feeder/processor background tasks (die lezen van queues)
        for task in self._background_tasks:
            if not task.done():
                task.cancel()
        self._background_tasks.clear()

        # Wacht tot lopende batch handlers klaar zijn
        active = [t for t in self._active_tasks if not t.done()]
        if active:
            logger.info("Wacht op {} lopende handler(s) (max {}s)...", len(active), drain_timeout)
            _done, pending = await asyncio.wait(active, timeout=drain_timeout)
            if pending:
                logger.warning("{} handler(s) niet klaar na {}s, forceer cancel", len(pending), drain_timeout)
                for task in pending:
                    task.cancel()
                # Wacht kort op cancel completion
                await asyncio.wait(pending, timeout=1.0)
        self._active_tasks.clear()

    # --- Typing indicator / follow-up debounce ---

    async def extend_debounce_for_source(self, source: str) -> int:
        """Verleng alle lopende debounce-timers voor een source (bijv. bij typing indicator).

        Roep dit aan vanuit een Discord/WhatsApp on_typing event handler.
        Returns het aantal verlengde timers (0 als er geen pending batch was).
        """
        extended = 0
        for key in list(self._pending_batches.keys()):
            if key[0] != source:
                continue

            elapsed = time.monotonic() - self._batch_first_arrival.get(key, time.monotonic())
            if elapsed >= self._max_wait:
                continue  # Max wait bereikt, niet meer verlengen

            old_timer = self._debounce_timers.pop(key, None)
            if old_timer and not old_timer.done():
                old_timer.cancel()

            delay = self._get_debounce_delay(source)
            remaining_max = self._max_wait - elapsed
            effective_delay = min(delay, remaining_max)
            timer = asyncio.create_task(self._debounce_flush(key, effective_delay))
            self._debounce_timers[key] = timer
            logger.debug("Debounce verlengd voor source='{}' key={} ({:.1f}s)", source, key, effective_delay)
            extended += 1

        return extended

    async def _inject_followup_interrupt(self, message: InboundMessage) -> None:
        """Injecteer een follow-up bericht als interrupt tijdens lopende verwerking.

        persist=False: geen DB-opslag en geen outbound notificatie — de aanvulling
        is ephemeer en alleen bedoeld voor de lopende agent-loop iteratie.
        Bij falen wordt het bericht teruggeplaatst in de inbound queue als fallback.
        """
        interrupt = Interrupt(
            content=f"[aanvulling van gebruiker]: {message.task.description}",
            source=message.source or "unknown",
            urgency="low",
            persist=False,
        )
        try:
            await self._interrupt_handler(interrupt)
        except Exception as e:
            logger.warning(
                "Follow-up interrupt injectie mislukt (source={}), bericht teruggeplaatst: {}",
                message.source, e,
            )
            await self._inbound.put(message)

    # --- Interrupt mechanisme (voor agent-to-agent notificaties) ---

    def register_interrupt_handler(self, handler: Callable) -> None:
        """Registreer de callback die Interrupt objecten verwerkt (normaal Cortex.inject_interrupt_obj)."""
        self._interrupt_handler = handler

    async def publish_interrupt(self, interrupt: Interrupt) -> None:
        """Publiceer een Interrupt naar de geregistreerde handler."""
        if self._interrupt_handler:
            await self._interrupt_handler(interrupt)
        else:
            logger.warning("Geen interrupt handler geregistreerd op de bus, interrupt genegeerd van {}", interrupt.source)

    # --- Reply waiter mechanisme (voor AskUser) ---

    def register_reply_waiter(self, correlation_id: str | None = None) -> tuple[str, asyncio.Future[str]]:
        """Registreer een waiter die wacht op een reply. Retourneert (correlation_id, future)."""
        cid = correlation_id or uuid.uuid4().hex[:12]
        future: asyncio.Future[str] = asyncio.get_event_loop().create_future()
        self._reply_waiters[cid] = future
        return cid, future

    def resolve_reply(self, correlation_id: str, content: str) -> bool:
        """Los een reply-waiter op. Retourneert True als de waiter bestond."""
        future = self._reply_waiters.pop(correlation_id, None)
        if future and not future.done():
            future.set_result(content)
            return True
        return False

    def cancel_reply_waiter(self, correlation_id: str) -> None:
        """Annuleer een reply-waiter (bij timeout)."""
        future = self._reply_waiters.pop(correlation_id, None)
        if future and not future.done():
            future.cancel()

    def has_reply_waiter(self, correlation_id: str) -> bool:
        """Check of er een actieve reply-waiter is voor deze correlation_id."""
        return correlation_id in self._reply_waiters

    @property
    def inbound_empty(self) -> bool:
        return self._inbound.empty()

    @property
    def outbound_empty(self) -> bool:
        return self._outbound.empty()
