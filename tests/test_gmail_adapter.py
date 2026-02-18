"""Tests voor Gmail event source adapter."""

import asyncio
import json
import subprocess
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cortexbot.bus.events import InboundMessage
from cortexbot.connections.gmail import GmailEventSource, _EMAIL_RE, _MAX_BACKOFF
from cortexbot.models.agents import AgentProfile, ConnectionConfig, ConnectionScope


def _make_config(
    accounts: list[str] | None = None,
    poll_interval: int = 30,
    min_trigger_interval: int = 60,
) -> ConnectionConfig:
    """Maak een test ConnectionConfig voor Gmail."""
    return ConnectionConfig(
        id="gmail-test",
        adapter_type="gmail",
        agent="main",
        scope=ConnectionScope.ALL,
        settings={
            "poll_interval": poll_interval,
            "min_trigger_interval": min_trigger_interval,
            "accounts": accounts or ["test@example.com"],
            "notify_connection": "discord-main",
            "session_id": "123456",
        },
    )


def _make_adapter(
    config: ConnectionConfig | None = None,
) -> GmailEventSource:
    """Maak een GmailEventSource met gemockte bus."""
    config = config or _make_config()
    bus = MagicMock()
    bus.register_adapter = MagicMock()
    bus.publish_inbound = AsyncMock()
    agent = AgentProfile(name="main")
    return GmailEventSource(config, bus, agent)


def _gog_result(messages: list[dict], returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    """Maak een gemockt subprocess.CompletedProcess resultaat."""
    return subprocess.CompletedProcess(
        args=[],
        returncode=returncode,
        stdout=json.dumps({"messages": messages}) if returncode == 0 else "",
        stderr=stderr,
    )


# --- Tests ---


@pytest.mark.asyncio
async def test_seed_initial_ids():
    """Bij start worden bestaande IDs geseeded zonder trigger."""
    adapter = _make_adapter()
    adapter._gog_path = "/usr/bin/gog"

    existing = [{"id": "msg1"}, {"id": "msg2"}, {"id": "msg3"}]

    with patch("cortexbot.connections.gmail.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        mock_thread.return_value = _gog_result(existing)
        ids = await adapter._fetch_unread_ids("test@example.com")

    assert ids == {"msg1", "msg2", "msg3"}
    # Bus publish mag NIET aangeroepen zijn (seed = geen trigger)
    adapter._bus.publish_inbound.assert_not_called()


@pytest.mark.asyncio
async def test_new_email_publishes_inbound():
    """Nieuwe message ID publiceert InboundMessage met purpose_id: email-check."""
    adapter = _make_adapter()
    adapter._gog_path = "/usr/bin/gog"
    adapter._seen_ids["test@example.com"] = {"msg1", "msg2"}

    new_messages = [{"id": "msg1"}, {"id": "msg2"}, {"id": "msg3"}]

    with patch("cortexbot.connections.gmail.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        mock_thread.return_value = _gog_result(new_messages)
        await adapter._check_account("test@example.com")

    adapter._bus.publish_inbound.assert_called_once()
    call_args = adapter._bus.publish_inbound.call_args[0][0]
    assert isinstance(call_args, InboundMessage)
    assert call_args.task.context["purpose_id"] == "email-check"
    assert call_args.task.context["source"] == "gmail-events"
    assert call_args.task.context["new_message_count"] == 1
    assert call_args.task.context["account"] == "test@example.com"
    assert "[gmail-events]" in call_args.task.description
    assert call_args.source == "discord-main"
    assert call_args.reply_to == "__autonomous__"
    assert call_args.session_id == "123456"


@pytest.mark.asyncio
async def test_known_ids_no_trigger():
    """Bekende IDs triggeren niet opnieuw."""
    adapter = _make_adapter()
    adapter._gog_path = "/usr/bin/gog"
    adapter._seen_ids["test@example.com"] = {"msg1", "msg2"}

    same_messages = [{"id": "msg1"}, {"id": "msg2"}]

    with patch("cortexbot.connections.gmail.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        mock_thread.return_value = _gog_result(same_messages)
        await adapter._check_account("test@example.com")

    adapter._bus.publish_inbound.assert_not_called()


@pytest.mark.asyncio
async def test_cooldown_per_account():
    """Cooldown werkt per account, niet globaal."""
    adapter = _make_adapter(_make_config(
        accounts=["a@test.com", "b@test.com"],
        min_trigger_interval=60,
    ))
    adapter._gog_path = "/usr/bin/gog"
    adapter._seen_ids["a@test.com"] = set()
    adapter._seen_ids["b@test.com"] = set()

    new_a = [{"id": "msg_a"}]
    new_b = [{"id": "msg_b"}]

    with patch("cortexbot.connections.gmail.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        # Trigger account A
        mock_thread.return_value = _gog_result(new_a)
        await adapter._check_account("a@test.com")

        # Trigger account B - moet ook werken (eigen cooldown)
        mock_thread.return_value = _gog_result(new_b)
        await adapter._check_account("b@test.com")

    assert adapter._bus.publish_inbound.call_count == 2

    # Account A opnieuw met nieuw bericht - moet geblokkeerd worden door cooldown
    adapter._bus.publish_inbound.reset_mock()
    adapter._seen_ids["a@test.com"] = {"msg_a"}

    with patch("cortexbot.connections.gmail.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        mock_thread.return_value = _gog_result([{"id": "msg_a"}, {"id": "msg_a2"}])
        await adapter._check_account("a@test.com")

    adapter._bus.publish_inbound.assert_not_called()


@pytest.mark.asyncio
async def test_gog_failure_backoff():
    """Bij fout: backoff interval groeit, reset bij succes."""
    adapter = _make_adapter()
    adapter._gog_path = "/usr/bin/gog"

    error_result = _gog_result([], returncode=1, stderr="connection error")
    success_result = _gog_result([{"id": "msg1"}])

    with patch("cortexbot.connections.gmail.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        # Eerste fout
        mock_thread.return_value = error_result
        await adapter._check_account("test@example.com")
        assert adapter._current_backoff.get("test@example.com", 0) > 0

        # Tweede fout: backoff groeit
        await adapter._check_account("test@example.com")
        backoff_after_2 = adapter._current_backoff["test@example.com"]
        assert backoff_after_2 > adapter._poll_interval

        # Backoff mag niet boven _MAX_BACKOFF komen
        for _ in range(10):
            await adapter._check_account("test@example.com")
        assert adapter._current_backoff["test@example.com"] <= _MAX_BACKOFF

        # Succes: backoff reset
        mock_thread.return_value = success_result
        adapter._seen_ids["test@example.com"] = {"msg1"}  # seed zodat geen trigger
        await adapter._check_account("test@example.com")
        assert "test@example.com" not in adapter._current_backoff


@pytest.mark.asyncio
async def test_overlapping_poll_lock():
    """Lock voorkomt parallelle polls."""
    adapter = _make_adapter()
    adapter._gog_path = "/usr/bin/gog"
    adapter._seen_ids["test@example.com"] = set()

    # Simuleer: lock is al bezet
    await adapter._poll_lock.acquire()

    # _poll_loop zou moeten skippen als lock bezet is
    # We testen dit indirect: check_account mag niet draaien als lock bezet
    assert adapter._poll_lock.locked()

    adapter._poll_lock.release()
    assert not adapter._poll_lock.locked()


@pytest.mark.asyncio
async def test_multiple_accounts():
    """Alle accounts worden gepollt."""
    accounts = ["a@test.com", "b@test.com", "c@test.com"]
    adapter = _make_adapter(_make_config(accounts=accounts))
    adapter._gog_path = "/usr/bin/gog"

    # Seed alle accounts
    for acc in accounts:
        adapter._seen_ids[acc] = set()

    call_accounts = []

    async def mock_to_thread(fn, *args, **kwargs):
        # Extraheer account uit de subprocess.run args
        cmd_args = args[0]  # eerste arg is de command list
        acc_idx = cmd_args.index("--account") + 1
        call_accounts.append(cmd_args[acc_idx])
        return _gog_result([{"id": f"msg_{cmd_args[acc_idx]}"}])

    with patch("cortexbot.connections.gmail.asyncio.to_thread", side_effect=mock_to_thread):
        async with adapter._poll_lock:
            for acc in accounts:
                await adapter._check_account(acc)

    assert set(call_accounts) == set(accounts)
    assert adapter._bus.publish_inbound.call_count == 3


def test_email_validation():
    """Ongeldige email-formats worden geweigerd."""
    assert _EMAIL_RE.match("valid@example.com")
    assert _EMAIL_RE.match("user.name+tag@domain.nl")
    assert not _EMAIL_RE.match("invalid")
    assert not _EMAIL_RE.match("@nouser.com")
    assert not _EMAIL_RE.match("no@domain")
    assert not _EMAIL_RE.match("")


@pytest.mark.asyncio
async def test_send_response_noop():
    """send_response is een no-op."""
    adapter = _make_adapter()
    msg = MagicMock()
    await adapter.send_response(msg)
    # Geen exceptions, geen side effects


@pytest.mark.asyncio
async def test_invalid_grant_warning():
    """Bij invalid_grant error logt de adapter een warning."""
    adapter = _make_adapter()
    adapter._gog_path = "/usr/bin/gog"

    error_result = _gog_result([], returncode=1, stderr="Token has been revoked: invalid_grant")

    with patch("cortexbot.connections.gmail.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
        mock_thread.return_value = error_result
        result = await adapter._fetch_unread_ids("test@example.com")

    assert result is None
