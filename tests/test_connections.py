"""Tests voor connection adapters."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock

from cortexbot.connections.discord import DiscordAdapter
from cortexbot.models.agents import AgentProfile, ConnectionConfig, ConnectionPermissions, ConnectionScope
from cortexbot.models.context import ExecutionContext, set_current_context


def test_discord_chunk_short_message():
    """Test dat korte berichten niet gesplitst worden."""
    chunks = DiscordAdapter._chunk_message("Kort bericht")
    assert chunks == ["Kort bericht"]


def test_discord_chunk_long_message():
    """Test dat lange berichten gesplitst worden op newlines."""
    lines = [f"Regel {i}" for i in range(500)]
    long_msg = "\n".join(lines)
    chunks = DiscordAdapter._chunk_message(long_msg)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 2000


def test_discord_chunk_no_newlines():
    """Test chunking van tekst zonder newlines."""
    long_text = "x " * 1500  # 3000 tekens
    chunks = DiscordAdapter._chunk_message(long_text)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 2000


# --- Discord _should_respond tests ---


def _make_discord_adapter(scope: str = "all", settings: dict | None = None) -> DiscordAdapter:
    """Maak een DiscordAdapter met gemockte afhankelijkheden voor _should_respond tests."""
    config = ConnectionConfig(
        id="test-discord",
        adapter_type="discord",
        agent="main",
        scope=ConnectionScope(scope),
        settings=settings or {},
    )
    bus = MagicMock()
    bus.register_adapter = MagicMock()
    agent = AgentProfile(name="main")

    # Monkey-patch: skip discord.Client init
    original_init = DiscordAdapter.__init__

    def patched_init(self, config, bus, agent_profile):
        # Minimale init zonder discord.Client
        self.adapter_id = config.id
        self.adapter_type = config.adapter_type
        self.config = config
        self.agent_profile = agent_profile
        self._bus = bus
        self._outbound_task = None
        self._scope = config.scope
        self._client = MagicMock()
        self._client.user = MagicMock()
        self._client.user.id = 999999
        self._ready = MagicMock()

    DiscordAdapter.__init__ = patched_init
    try:
        adapter = DiscordAdapter(config, bus, agent)
    finally:
        DiscordAdapter.__init__ = original_init
    return adapter


def _make_mock_message(author_id: int = 12345, role_ids: list[int] | None = None, is_dm: bool = True) -> MagicMock:
    """Maak een mock Discord message."""
    msg = MagicMock()
    msg.author = MagicMock()
    msg.author.id = author_id

    if role_ids:
        roles = []
        for rid in role_ids:
            role = MagicMock()
            role.id = rid
            roles.append(role)
        msg.author.roles = roles
    else:
        msg.author.roles = []

    if is_dm:
        import discord
        msg.channel = MagicMock(spec=discord.DMChannel)
    else:
        msg.channel = MagicMock()
        msg.channel.name = "test-channel"
        msg.channel.id = 55555

    return msg


def test_should_respond_allowed_user_ids_pass():
    adapter = _make_discord_adapter(settings={"allowed_user_ids": ["12345", "67890"]})
    msg = _make_mock_message(author_id=12345)
    assert adapter._should_respond(msg) is True


def test_should_respond_allowed_user_ids_block():
    adapter = _make_discord_adapter(settings={"allowed_user_ids": ["67890"]})
    msg = _make_mock_message(author_id=12345)
    assert adapter._should_respond(msg) is False


def test_should_respond_allowed_role_ids_pass():
    adapter = _make_discord_adapter(settings={"allowed_role_ids": ["100", "200"]})
    msg = _make_mock_message(author_id=12345, role_ids=[200, 300])
    assert adapter._should_respond(msg) is True


def test_should_respond_allowed_role_ids_block():
    adapter = _make_discord_adapter(settings={"allowed_role_ids": ["100"]})
    msg = _make_mock_message(author_id=12345, role_ids=[200, 300])
    assert adapter._should_respond(msg) is False


def test_should_respond_no_filters_allows_all():
    adapter = _make_discord_adapter()
    msg = _make_mock_message(author_id=99999)
    assert adapter._should_respond(msg) is True


def test_should_respond_owner_id_overrides():
    """owner_id check komt voor allowed_user_ids."""
    adapter = _make_discord_adapter(settings={
        "owner_id": "12345",
        "allowed_user_ids": ["12345", "67890"],
    })
    # Owner mag door
    msg = _make_mock_message(author_id=12345)
    assert adapter._should_respond(msg) is True
    # Niet-owner wordt geblokkeerd door owner_id check (komt eerst)
    msg2 = _make_mock_message(author_id=67890)
    assert adapter._should_respond(msg2) is False


# --- SendMessage contact control tests ---


async def test_send_message_contact_allowed():
    """Agent met can_contact=["main"] mag naar een 'main' connection sturen."""
    from cortexbot.tools.messaging import SendMessage

    bus = MagicMock()
    bus.publish_outbound = MagicMock(return_value=None)
    # Make publish_outbound awaitable
    import asyncio
    bus.publish_outbound = lambda msg: asyncio.sleep(0)

    tool = SendMessage(bus, known_connections=["discord-main"])
    tool.update_connection_agent_map({"discord-main": "main"})
    tool.active_agent_profile = AgentProfile(name="helper", can_contact=["main"])

    result = await tool.execute(connection_id="discord-main", content="hoi")
    assert "gestuurd" in result


async def test_send_message_contact_blocked():
    """Agent met can_contact=["main"] mag NIET naar een 'public' connection sturen."""
    from cortexbot.tools.messaging import SendMessage

    bus = MagicMock()
    tool = SendMessage(bus, known_connections=["discord-public"])
    tool.update_connection_agent_map({"discord-public": "public"})
    tool.active_agent_profile = AgentProfile(name="helper", can_contact=["main"])

    result = await tool.execute(connection_id="discord-public", content="hoi")
    assert "mag agent" in result
    assert "niet contacteren" in result


async def test_send_message_contact_null_allows_all():
    """Agent met can_contact=None mag naar iedereen sturen."""
    from cortexbot.tools.messaging import SendMessage
    import asyncio

    bus = MagicMock()
    bus.publish_outbound = lambda msg: asyncio.sleep(0)

    tool = SendMessage(bus, known_connections=["discord-public"])
    tool.update_connection_agent_map({"discord-public": "public"})
    tool.active_agent_profile = AgentProfile(name="main", can_contact=None)

    result = await tool.execute(connection_id="discord-public", content="hoi")
    assert "gestuurd" in result


async def test_send_message_contact_empty_blocks_all():
    """Agent met can_contact=[] mag naar niemand sturen."""
    from cortexbot.tools.messaging import SendMessage

    bus = MagicMock()
    tool = SendMessage(bus, known_connections=["discord-main"])
    tool.update_connection_agent_map({"discord-main": "main"})
    tool.active_agent_profile = AgentProfile(name="isolated", can_contact=[])

    result = await tool.execute(connection_id="discord-main", content="hoi")
    assert "niet contacteren" in result


# --- SendMessage recipient lookup tests ---


async def test_send_message_recipient_lookup(tmp_path: Path):
    """Contact wordt opgezocht in de database en recipient_id meegegeven als metadata."""
    from cortexbot.tools.messaging import SendMessage
    from cortexbot.store.database import Database
    import asyncio

    db = Database(tmp_path / "test.db")
    await db.connect()

    # Voeg een contact toe
    await db.insert("contacts", {
        "id": "c1",
        "platform_id": "123456789",
        "platform": "discord",
        "display_name": "Joris",
        "agent_profile": "main",
    })

    bus = MagicMock()
    captured_msg = {}

    async def capture_outbound(msg):
        captured_msg["msg"] = msg

    bus.publish_outbound = capture_outbound

    tool = SendMessage(bus, known_connections=["discord-main"], db=db)
    result = await tool.execute(
        connection_id="discord-main", content="hoi", recipient="Joris"
    )

    assert "gestuurd" in result
    assert captured_msg["msg"].metadata.get("recipient_id") == "123456789"
    assert captured_msg["msg"].reply_to == ""  # Geen reply_to, adapter maakt DM

    await db.close()


async def test_send_message_recipient_not_found(tmp_path: Path):
    """Contact niet gevonden geeft duidelijke foutmelding."""
    from cortexbot.tools.messaging import SendMessage
    from cortexbot.store.database import Database

    db = Database(tmp_path / "test.db")
    await db.connect()

    bus = MagicMock()
    tool = SendMessage(bus, known_connections=["discord-main"], db=db)
    result = await tool.execute(
        connection_id="discord-main", content="hoi", recipient="Onbekend"
    )

    assert "niet gevonden" in result
    assert "manage_contacts" in result

    await db.close()


async def test_send_message_recipient_invalid_name():
    """Ongeldige recipient naam wordt afgewezen (input validatie)."""
    from cortexbot.tools.messaging import SendMessage

    bus = MagicMock()
    tool = SendMessage(bus, known_connections=["discord-main"])
    result = await tool.execute(
        connection_id="discord-main", content="hoi", recipient="'; DROP TABLE contacts;--"
    )

    assert "Ongeldige recipient" in result


async def test_send_message_recipient_no_db():
    """Recipient lookup zonder database geeft foutmelding."""
    from cortexbot.tools.messaging import SendMessage

    bus = MagicMock()
    tool = SendMessage(bus, known_connections=["discord-main"])  # geen db
    result = await tool.execute(
        connection_id="discord-main", content="hoi", recipient="Joris"
    )

    assert "database" in result.lower()


async def test_send_message_active_reply_to_fallback():
    """Als connection_id == active_source, gebruik active_reply_to als fallback."""
    from cortexbot.tools.messaging import SendMessage
    import asyncio

    bus = MagicMock()
    captured_msg = {}

    async def capture_outbound(msg):
        captured_msg["msg"] = msg

    bus.publish_outbound = capture_outbound

    tool = SendMessage(bus, known_connections=["discord-main"])
    set_current_context(ExecutionContext(
        session_id="test", source="discord-main", reply_to="channel-42",
    ))

    result = await tool.execute(connection_id="discord-main", content="hoi")

    assert "gestuurd" in result
    assert captured_msg["msg"].reply_to == "channel-42"


async def test_send_message_active_reply_to_not_used_cross_connection():
    """active_reply_to wordt NIET gebruikt als connection_id != active_source."""
    from cortexbot.tools.messaging import SendMessage
    import asyncio

    bus = MagicMock()
    captured_msg = {}

    async def capture_outbound(msg):
        captured_msg["msg"] = msg

    bus.publish_outbound = capture_outbound

    tool = SendMessage(bus, known_connections=["discord-main", "discord-public"])
    set_current_context(ExecutionContext(
        session_id="test", source="discord-main", reply_to="channel-42",
    ))

    result = await tool.execute(connection_id="discord-public", content="hoi")

    assert "gestuurd" in result
    assert captured_msg["msg"].reply_to == ""  # Niet overgenomen


def test_send_message_guess_platform():
    """Test platform detectie uit connection_id."""
    from cortexbot.tools.messaging import SendMessage
    assert SendMessage._guess_platform("discord-main") == "discord"
    assert SendMessage._guess_platform("discord-public") == "discord"
    assert SendMessage._guess_platform("cli") == "cli"
    assert SendMessage._guess_platform("whatsapp-joris") == "whatsapp"
    assert SendMessage._guess_platform("telegram-bot") == "telegram"


# --- Discord send_response recipient_id tests ---


async def test_discord_send_response_with_recipient_id():
    """Discord adapter maakt DM aan via recipient_id in metadata."""
    import asyncio
    from cortexbot.bus.events import OutboundMessage

    adapter = _make_discord_adapter()
    adapter._dm_cache = {}

    # Mock fetch_user en create_dm
    mock_user = MagicMock()
    mock_dm = MagicMock()

    async def mock_fetch_user(user_id):
        return mock_user

    async def mock_create_dm():
        return mock_dm

    async def mock_send(content):
        pass

    adapter._client.fetch_user = mock_fetch_user
    mock_user.create_dm = mock_create_dm
    mock_dm.send = mock_send

    msg = OutboundMessage(
        content="Hoi vanuit CLI",
        source="discord-main",
        reply_to="",
        metadata={"recipient_id": "123456"},
    )

    await adapter.send_response(msg)

    # Verify: DM kanaal is gecached
    assert 123456 in adapter._dm_cache


async def test_discord_dm_cache_reuse():
    """DM kanaal wordt hergebruikt uit cache bij tweede bericht."""
    import asyncio
    from cortexbot.bus.events import OutboundMessage

    adapter = _make_discord_adapter()

    mock_dm = MagicMock()
    sent_messages = []

    async def mock_send(content):
        sent_messages.append(content)

    mock_dm.send = mock_send

    # Pre-fill cache
    adapter._dm_cache = {123456: mock_dm}

    msg = OutboundMessage(
        content="Tweede bericht",
        source="discord-main",
        reply_to="",
        metadata={"recipient_id": "123456"},
    )

    await adapter.send_response(msg)

    # fetch_user zou NIET aangeroepen moeten worden (cache hit)
    adapter._client.fetch_user.assert_not_called()
    assert "Tweede bericht" in sent_messages


# --- WhatsApp write permission guard tests ---


def _make_whatsapp_adapter(write: bool = True, auth_dir: str | None = None) -> "WhatsAppAdapter":
    """Maak een WhatsAppAdapter met gemockte afhankelijkheden."""
    from cortexbot.connections.whatsapp import WhatsAppAdapter

    settings: dict = {
        "bridge_port": 7199,
        "bridge_dir": "bridges/whatsapp-baileys",
    }
    if auth_dir:
        settings["auth_dir"] = auth_dir

    config = ConnectionConfig(
        id="test-whatsapp",
        adapter_type="whatsapp",
        agent="guest",
        scope=ConnectionScope.DM,
        permissions=ConnectionPermissions(read=True, write=write),
        settings=settings,
    )
    bus = MagicMock()
    bus.register_adapter = MagicMock()
    agent = AgentProfile(name="guest")

    original_init = WhatsAppAdapter.__init__

    def patched_init(self, config, bus, agent_profile):
        self.adapter_id = config.id
        self.adapter_type = config.adapter_type
        self.config = config
        self.agent_profile = agent_profile
        self._bus = bus
        self._outbound_task = None
        self._scope = config.scope
        self._settings = config.settings or {}
        self._bridge_port = self._settings.get("bridge_port", 7100)
        self._bridge_dir = self._settings.get("bridge_dir", "bridges/whatsapp-baileys")
        self._auth_dir = self._settings.get("auth_dir")
        self._ws = None
        self._send_queue = MagicMock()
        self._typing_jids = set()
        self._pending_acks = {}

    WhatsAppAdapter.__init__ = patched_init
    try:
        adapter = WhatsAppAdapter(config, bus, agent)
    finally:
        WhatsAppAdapter.__init__ = original_init
    return adapter


async def test_whatsapp_write_disabled_skips_send():
    """WhatsApp adapter met write=false stuurt geen berichten."""
    from cortexbot.bus.events import OutboundMessage
    from cortexbot.connections.whatsapp import WhatsAppAdapter

    adapter = _make_whatsapp_adapter(write=False)
    msg = OutboundMessage(
        content="Dit mag niet verstuurd worden",
        source="test-whatsapp",
        reply_to="31612345678@s.whatsapp.net",
    )

    await adapter.send_response(msg)

    # send_queue.put mag NIET aangeroepen zijn
    adapter._send_queue.put.assert_not_called()


async def test_whatsapp_write_enabled_sends():
    """WhatsApp adapter met write=true stuurt wel berichten."""
    import asyncio
    from cortexbot.bus.events import OutboundMessage
    from cortexbot.connections.whatsapp import WhatsAppAdapter

    adapter = _make_whatsapp_adapter(write=True)
    adapter._send_queue = asyncio.Queue()

    msg = OutboundMessage(
        content="Dit wordt verstuurd",
        source="test-whatsapp",
        reply_to="31612345678@s.whatsapp.net",
    )

    await adapter.send_response(msg)

    assert not adapter._send_queue.empty()


def test_connections_json_valid(tmp_path: Path):
    """Test dat de default connections.json geldig is."""
    config_path = Path("data/connections.json")
    if not config_path.exists():
        return  # Skip als het bestand niet bestaat (CI)

    data = json.loads(config_path.read_text(encoding="utf-8"))

    assert "agents" in data
    assert "connections" in data
    assert "main" in data["agents"]

    for conn in data["connections"]:
        assert "id" in conn
        assert "adapter_type" in conn
        assert "agent" in conn
        assert conn["agent"] in data["agents"]

    # Check unieke bridge_port per WhatsApp connection
    wa_ports = [
        conn["settings"]["bridge_port"]
        for conn in data["connections"]
        if conn["adapter_type"] == "whatsapp" and conn.get("enabled", True)
    ]
    assert len(wa_ports) == len(set(wa_ports)), f"Dubbele WhatsApp bridge poorten: {wa_ports}"


# --- Outbound error callback tests ---


async def test_listen_outbound_calls_error_callback():
    """Exception in send_response triggert on_outbound_error callback."""
    import asyncio
    from unittest.mock import AsyncMock
    from cortexbot.bus.events import OutboundMessage
    from cortexbot.connections.base import ConnectionAdapter

    # Concrete subclass voor test
    class FakeAdapter(ConnectionAdapter):
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        async def send_response(self, message: OutboundMessage) -> None:
            raise ValueError("int() mislukt")

    config = ConnectionConfig(
        id="test-adapter",
        adapter_type="cli",
        agent="main",
        scope=ConnectionScope.ALL,
    )
    bus = MagicMock()
    bus.register_adapter = MagicMock()
    agent = AgentProfile(name="main")

    adapter = FakeAdapter(config, bus, agent)

    # Track callback aanroepen
    callback_calls: list[tuple] = []

    async def mock_callback(error, task_id, adapter_id):
        callback_calls.append((error, task_id, adapter_id))

    adapter.on_outbound_error = mock_callback

    # Mock get_outbound: eerst een bericht, dan CancelledError om te stoppen
    msg = OutboundMessage(content="test", task_id="task-123", source="test-adapter")
    call_count = 0

    async def mock_get_outbound(adapter_id):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return msg
        raise asyncio.CancelledError()

    bus.get_outbound = mock_get_outbound

    await adapter.listen_outbound()

    assert len(callback_calls) == 1
    error, task_id, adapter_id = callback_calls[0]
    assert isinstance(error, ValueError)
    assert task_id == "task-123"
    assert adapter_id == "test-adapter"


async def test_listen_outbound_no_callback_still_works():
    """Zonder on_outbound_error callback moet listen_outbound gewoon doordraaien."""
    import asyncio
    from cortexbot.bus.events import OutboundMessage
    from cortexbot.connections.base import ConnectionAdapter

    class FakeAdapter(ConnectionAdapter):
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        async def send_response(self, message: OutboundMessage) -> None:
            raise RuntimeError("boom")

    config = ConnectionConfig(
        id="test-adapter",
        adapter_type="cli",
        agent="main",
        scope=ConnectionScope.ALL,
    )
    bus = MagicMock()
    bus.register_adapter = MagicMock()
    agent = AgentProfile(name="main")

    adapter = FakeAdapter(config, bus, agent)
    # Geen callback gezet -- moet gewoon doordraaien

    msg = OutboundMessage(content="test", source="test-adapter")
    call_count = 0

    async def mock_get_outbound(adapter_id):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return msg
        raise asyncio.CancelledError()

    bus.get_outbound = mock_get_outbound

    # Mag niet crashen
    await adapter.listen_outbound()
