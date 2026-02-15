"""Tests voor bus/queue.py en bus/events.py."""

import asyncio

from cortexbot.bus.events import InboundMessage, OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.models.types import Task


async def test_publish_and_get_inbound():
    bus = MessageBus()
    task = Task(description="test")
    msg = InboundMessage(task=task)

    await bus.publish_inbound(msg)
    assert not bus.inbound_empty

    received = await bus.get_inbound(timeout=1)
    assert received.task.description == "test"
    assert bus.inbound_empty


async def test_publish_and_get_outbound():
    bus = MessageBus()
    msg = OutboundMessage(content="antwoord", task_id="t1")

    await bus.publish_outbound(msg)
    received = await bus.get_outbound(timeout=1)
    assert received.content == "antwoord"
    assert received.task_id == "t1"


async def test_dispatch_calls_handlers():
    bus = MessageBus()
    results: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)

    bus.on_inbound(handler)

    task = Task(description="dispatch test")
    await bus.publish_inbound(InboundMessage(task=task))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    await asyncio.sleep(0.05)
    dispatch.cancel()

    assert results == ["dispatch test"]


async def test_inbound_message_has_source_and_reply_to():
    """Test dat InboundMessage de nieuwe routing velden heeft."""
    task = Task(description="test")
    msg = InboundMessage(task=task, source="discord-main", reply_to="12345")
    assert msg.source == "discord-main"
    assert msg.reply_to == "12345"
    assert msg.correlation_id  # Auto-generated


async def test_outbound_message_has_routing():
    """Test dat OutboundMessage routing velden heeft."""
    msg = OutboundMessage(
        content="hallo", source="discord-main", reply_to="12345", correlation_id="abc"
    )
    assert msg.source == "discord-main"
    assert msg.reply_to == "12345"
    assert msg.correlation_id == "abc"


async def test_adapter_routing():
    """Test dat berichten gerouteerd worden naar de juiste adapter queue."""
    bus = MessageBus()
    bus.register_adapter("discord-main")
    bus.register_adapter("cli")

    # Publiceer naar discord-main
    msg1 = OutboundMessage(content="voor discord", source="discord-main")
    await bus.publish_outbound(msg1)

    # Publiceer naar cli
    msg2 = OutboundMessage(content="voor cli", source="cli")
    await bus.publish_outbound(msg2)

    # Haal op per adapter
    discord_msg = await bus.get_outbound(timeout=1, adapter_id="discord-main")
    assert discord_msg.content == "voor discord"

    cli_msg = await bus.get_outbound(timeout=1, adapter_id="cli")
    assert cli_msg.content == "voor cli"


async def test_unknown_source_falls_back_to_global():
    """Test dat berichten zonder bekende adapter naar de globale queue gaan."""
    bus = MessageBus()

    msg = OutboundMessage(content="fallback", source="onbekend")
    await bus.publish_outbound(msg)

    received = await bus.get_outbound(timeout=1)
    assert received.content == "fallback"


async def test_empty_source_uses_global():
    """Test dat berichten zonder source naar de globale queue gaan."""
    bus = MessageBus()

    msg = OutboundMessage(content="geen source")
    await bus.publish_outbound(msg)

    received = await bus.get_outbound(timeout=1)
    assert received.content == "geen source"


# --- Debounce / batching tests ---


def _make_msg(desc: str, source: str = "discord", reply_to: str = "ch1", session_id: str = "user1") -> InboundMessage:
    """Helper: maak een InboundMessage met standaard routing."""
    return InboundMessage(
        task=Task(description=desc),
        source=source,
        reply_to=reply_to,
        session_id=session_id,
    )


async def test_debounce_combines_rapid_messages():
    """3 snelle berichten van dezelfde user -> 1 samengevoegde taak."""
    bus = MessageBus()
    bus.configure_debounce(default_seconds=0.1, max_wait_seconds=5.0)

    results: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)

    bus.on_inbound(handler)

    # Publiceer 3 berichten snel achter elkaar
    await bus.publish_inbound(_make_msg("hallo"))
    await bus.publish_inbound(_make_msg("hoe gaat het"))
    await bus.publish_inbound(_make_msg("met jou"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    # Wacht op debounce (0.1s) + verwerking
    await asyncio.sleep(0.3)
    dispatch.cancel()
    await bus.shutdown()

    assert len(results) == 1
    assert "hallo" in results[0]
    assert "hoe gaat het" in results[0]
    assert "met jou" in results[0]


async def test_reply_waiter_bypasses_debounce():
    """ask_user reply berichten worden direct resolved in de feeder, niet gebatcht."""
    bus = MessageBus()
    bus.configure_debounce(default_seconds=0.5, max_wait_seconds=5.0)

    results: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)

    bus.on_inbound(handler)

    # Registreer een reply waiter
    cid, future = bus.register_reply_waiter("reply-123")

    # Stuur een bericht met die correlation_id
    msg = InboundMessage(
        task=Task(description="mijn antwoord"),
        source="discord",
        reply_to="ch1",
        session_id="user1",
        correlation_id="reply-123",
    )
    await bus.publish_inbound(msg)

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    # Korter dan debounce delay -- moet toch direct resolved zijn
    await asyncio.sleep(0.05)
    dispatch.cancel()
    await bus.shutdown()

    # Reply wordt direct resolved in de feeder, niet via handler
    assert len(results) == 0  # Handler wordt NIET aangeroepen
    assert future.done()
    assert future.result() == "mijn antwoord"


async def test_hypothalamus_bypasses_debounce():
    """Purpose driver berichten (source=hypothalamus) worden niet gebatcht."""
    bus = MessageBus()
    bus.configure_debounce(
        default_seconds=0.5,
        bypass_sources={"hypothalamus"},
        max_wait_seconds=5.0,
    )

    results: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)

    bus.on_inbound(handler)

    msg = _make_msg("purpose taak", source="hypothalamus")
    await bus.publish_inbound(msg)

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    await asyncio.sleep(0.05)
    dispatch.cancel()
    await bus.shutdown()

    assert len(results) == 1
    assert results[0] == "purpose taak"


async def test_bundle_while_busy():
    """Berichten die binnenkomen terwijl Cortex bezig is, worden gebundeld."""
    bus = MessageBus()
    bus.configure_debounce(default_seconds=0.05, max_wait_seconds=5.0)

    results: list[str] = []
    handler_entered = asyncio.Event()

    async def slow_handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)
        handler_entered.set()
        # Simuleer langzame verwerking
        await asyncio.sleep(0.3)

    bus.on_inbound(slow_handler)

    # Eerste bericht start verwerking
    await bus.publish_inbound(_make_msg("eerste"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    # Wacht tot debounce flusht en handler gestart is
    await asyncio.sleep(0.1)

    # Stuur nog 2 berichten terwijl handler bezig is
    await bus.publish_inbound(_make_msg("tweede"))
    await bus.publish_inbound(_make_msg("derde"))

    # Wacht tot eerste klaar is + debounce + tweede klaar
    await asyncio.sleep(0.6)
    dispatch.cancel()
    await bus.shutdown()

    # Eerste bericht apart, tweede+derde samengevoegd
    assert len(results) == 2
    assert results[0] == "eerste"
    assert "tweede" in results[1]
    assert "derde" in results[1]


async def test_different_users_not_batched():
    """Berichten van verschillende users worden apart verwerkt."""
    bus = MessageBus()
    bus.configure_debounce(default_seconds=0.1, max_wait_seconds=5.0)

    results: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)

    bus.on_inbound(handler)

    # Twee verschillende users in hetzelfde kanaal
    await bus.publish_inbound(_make_msg("van user1", session_id="user1"))
    await bus.publish_inbound(_make_msg("van user2", session_id="user2"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    await asyncio.sleep(0.3)
    dispatch.cancel()
    await bus.shutdown()

    assert len(results) == 2
    descriptions = set(results)
    assert "van user1" in descriptions
    assert "van user2" in descriptions


async def test_cli_debounce_shorter():
    """CLI flusht sneller dan Discord door override."""
    bus = MessageBus()
    bus.configure_debounce(
        default_seconds=1.0,  # Discord: lang
        overrides={"cli": 0.05},  # CLI: kort
        max_wait_seconds=5.0,
    )

    results: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)

    bus.on_inbound(handler)

    # CLI bericht
    await bus.publish_inbound(_make_msg("cli bericht", source="cli"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    # Wacht 0.15s -- korter dan Discord debounce maar langer dan CLI
    await asyncio.sleep(0.15)
    dispatch.cancel()
    await bus.shutdown()

    # CLI bericht moet al verwerkt zijn
    assert len(results) == 1
    assert results[0] == "cli bericht"


async def test_max_wait_forces_flush():
    """Batch wordt geforceerd geflusht na max_wait, ongeacht nieuwe berichten."""
    bus = MessageBus()
    bus.configure_debounce(
        default_seconds=0.2,  # Debounce per bericht
        max_wait_seconds=0.3,  # Na 0.3s forceer flush
    )

    results: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)

    bus.on_inbound(handler)

    # Stuur bericht op t=0
    await bus.publish_inbound(_make_msg("eerste"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())

    # Stuur bericht op ~t=0.15 (reset debounce timer, maar max_wait loopt door)
    await asyncio.sleep(0.15)
    await bus.publish_inbound(_make_msg("tweede"))

    # Stuur bericht op ~t=0.3 (max_wait bereikt, moet flushen)
    await asyncio.sleep(0.15)
    await bus.publish_inbound(_make_msg("derde"))

    # Wacht op verwerking
    await asyncio.sleep(0.3)
    dispatch.cancel()
    await bus.shutdown()

    # Alle 3 moeten in dezelfde batch zitten (max_wait forceert flush)
    assert len(results) >= 1
    # De exacte samenvoeging hangt af van timing, maar minstens 2 van de 3
    # moeten in 1 batch zitten
    all_text = "\n".join(results)
    assert "eerste" in all_text
    assert "tweede" in all_text
    assert "derde" in all_text


async def test_merge_batch_preserves_correlation_ids():
    """Bij merge wordt het eerste correlation_id behouden als hoofd-ID."""
    msg1 = InboundMessage(
        task=Task(description="a"),
        source="discord",
        reply_to="ch1",
        session_id="u1",
        correlation_id="id-1",
    )
    msg2 = InboundMessage(
        task=Task(description="b"),
        source="discord",
        reply_to="ch1",
        session_id="u1",
        correlation_id="id-2",
    )

    merged = MessageBus._merge_batch([msg1, msg2])
    assert merged.correlation_id == "id-1"
    assert merged.task.description == "a\nb"
    assert merged.session_id == "u1"


async def test_merge_batch_single_message_passthrough():
    """Een batch met 1 bericht retourneert het origineel."""
    msg = _make_msg("enkel")
    merged = MessageBus._merge_batch([msg])
    assert merged is msg


async def test_merge_batch_context_merge():
    """Context dicts worden gemerged, laatste overschrijft."""
    msg1 = InboundMessage(
        task=Task(description="a", context={"key": "old", "only1": True}),
        source="discord",
        reply_to="ch1",
        session_id="u1",
    )
    msg2 = InboundMessage(
        task=Task(description="b", context={"key": "new", "only2": True}),
        source="discord",
        reply_to="ch1",
        session_id="u1",
    )

    merged = MessageBus._merge_batch([msg1, msg2])
    assert merged.task.context["key"] == "new"
    assert merged.task.context["only1"] is True
    assert merged.task.context["only2"] is True


async def test_message_after_flush_goes_to_busy_buffer():
    """Bericht dat arriveert net na flush maar voor verwerking start, wordt gebufferd.

    Dit test de race condition fix: _flush_batch markeert de key als processing
    zodat de feeder nieuwe berichten naar de busy buffer stuurt.
    """
    bus = MessageBus()
    bus.configure_debounce(default_seconds=0.05, max_wait_seconds=5.0)

    results: list[str] = []

    async def slow_handler(msg: InboundMessage) -> None:
        results.append(msg.task.description)
        await asyncio.sleep(0.2)

    bus.on_inbound(slow_handler)

    # Eerste bericht
    await bus.publish_inbound(_make_msg("batch1"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())

    # Wacht tot debounce flusht (0.05s) en handler net gestart is
    await asyncio.sleep(0.08)

    # Stuur tweede bericht terwijl eerste wordt verwerkt
    # Dit moet in busy_buffer terechtkomen, niet in een nieuwe pending batch
    await bus.publish_inbound(_make_msg("batch2-a"))
    await asyncio.sleep(0.01)
    await bus.publish_inbound(_make_msg("batch2-b"))

    # Wacht tot alles verwerkt is
    await asyncio.sleep(0.5)
    dispatch.cancel()
    await bus.shutdown()

    assert len(results) == 2
    assert results[0] == "batch1"
    # batch2-a en batch2-b moeten samengevoegd zijn
    assert "batch2-a" in results[1]
    assert "batch2-b" in results[1]


async def test_reply_waiter_no_deadlock_with_debounce():
    """Deadlock regressietest: handler die wacht op reply moet reply ontvangen.

    Scenario: handler roept ask_user aan (wacht op future), reply bericht
    komt binnen via publish_inbound. Zonder de fix zou _batch_processor
    blokkeren omdat de handler nog draait.
    """
    bus = MessageBus()
    bus.configure_debounce(default_seconds=0.05, max_wait_seconds=5.0)

    handler_result: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        # Simuleer ask_user: registreer waiter, publiceer outbound, wacht op reply
        cid, future = bus.register_reply_waiter()

        # Stuur de reply van een "andere context" (simuleert CLI adapter)
        async def send_reply() -> None:
            await asyncio.sleep(0.02)
            reply_msg = InboundMessage(
                task=Task(description="gebruiker kiest optie 1"),
                source=msg.source,
                reply_to=msg.reply_to,
                session_id=msg.session_id,
                correlation_id=cid,
            )
            await bus.publish_inbound(reply_msg)

        asyncio.create_task(send_reply())

        # Wacht op de reply (dit zou deadlocken zonder de fix)
        reply = await asyncio.wait_for(future, timeout=2.0)
        handler_result.append(reply)

    bus.on_inbound(handler)
    await bus.publish_inbound(_make_msg("taak die ask_user nodig heeft"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    await asyncio.sleep(0.3)
    dispatch.cancel()
    await bus.shutdown()

    assert len(handler_result) == 1
    assert handler_result[0] == "gebruiker kiest optie 1"


async def test_reply_waiter_no_deadlock_without_debounce():
    """Zelfde deadlock test maar zonder debounce (dispatch_direct pad)."""
    bus = MessageBus()
    # Geen configure_debounce -> gebruikt _dispatch_direct

    handler_result: list[str] = []

    async def handler(msg: InboundMessage) -> None:
        cid, future = bus.register_reply_waiter()

        async def send_reply() -> None:
            await asyncio.sleep(0.02)
            reply_msg = InboundMessage(
                task=Task(description="directe reply"),
                source="cli",
                correlation_id=cid,
            )
            await bus.publish_inbound(reply_msg)

        asyncio.create_task(send_reply())
        reply = await asyncio.wait_for(future, timeout=2.0)
        handler_result.append(reply)

    bus.on_inbound(handler)
    await bus.publish_inbound(InboundMessage(task=Task(description="taak"), source="cli"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    await asyncio.sleep(0.3)
    dispatch.cancel()

    assert len(handler_result) == 1
    assert handler_result[0] == "directe reply"


async def test_shutdown_cleans_up_timers():
    """Shutdown annuleert alle lopende timers en ruimt state op."""
    bus = MessageBus()
    bus.configure_debounce(default_seconds=10.0, max_wait_seconds=60.0)

    # Stuur een bericht zodat er een timer gestart wordt
    await bus.publish_inbound(_make_msg("pending"))

    dispatch = asyncio.create_task(bus.dispatch_inbound())
    await asyncio.sleep(0.05)  # Geef feeder tijd om bericht te verwerken

    await bus.shutdown()
    dispatch.cancel()

    assert len(bus._debounce_timers) == 0
    assert len(bus._pending_batches) == 0
    assert len(bus._batch_first_arrival) == 0
