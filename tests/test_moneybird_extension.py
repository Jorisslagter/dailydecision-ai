"""Tests voor de Moneybird extension -- client, tool, en extension setup."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from cortexbot.extensions.context import ExtensionContext

# Laad moneybird modules zonder de generieke 'client'/'tools' namen in sys.modules
# te vervuilen (die worden ook door gog_oauth gebruikt).
_ext_dir = Path(__file__).resolve().parent.parent / "data" / "extensions" / "moneybird"
_ext_dir_str = str(_ext_dir)

# Bewaar eventueel bestaande 'client'/'tools' modules
_saved = {k: sys.modules.pop(k) for k in ("client", "tools") if k in sys.modules}

sys.path.insert(0, _ext_dir_str)
import client as mb_client  # noqa: E402
import tools as mb_tools  # noqa: E402
sys.path.remove(_ext_dir_str)

# Bewaar moneybird modules onder unieke namen
_mb_client_mod = sys.modules.pop("client", None)
_mb_tools_mod = sys.modules.pop("tools", None)

# Restore originele modules
sys.modules.update(_saved)

# Laad __init__ (MoneybirdExtension) via importlib.
# Zet client tijdelijk terug zodat __init__.py's `import client` dezelfde instantie pakt.
sys.modules["client"] = _mb_client_mod
_init_spec = importlib.util.spec_from_file_location("mb_init", _ext_dir / "__init__.py")
_mb_init = importlib.util.module_from_spec(_init_spec)
_init_spec.loader.exec_module(_mb_init)
MoneybirdExtension = _mb_init.MoneybirdExtension

# Opruimen: verwijder generieke naam, restore originals
sys.modules.pop("client", None)
sys.modules.update(_saved)


# --- Fixtures ---


@pytest.fixture(autouse=True)
async def _reset_client():
    """Reset client state voor en na elke test."""
    await mb_client.close()
    yield
    await mb_client.close()


@pytest.fixture
async def single_admin():
    """Init met 1 administratie."""
    await mb_client.init(
        [{"id": "test", "api_token": "tok-test", "administration_id": "123"}],
        api_url="https://moneybird.test/api/v2",
    )


@pytest.fixture
async def multi_admin():
    """Init met 2 administraties."""
    await mb_client.init(
        [
            {"id": "persoonlijk", "api_token": "tok-p", "administration_id": "111"},
            {"id": "bedrijf", "api_token": "tok-b", "administration_id": "222"},
        ],
        api_url="https://moneybird.test/api/v2",
    )


# --- Client tests ---


class TestClientLifecycle:
    async def test_init_single_admin(self, single_admin):
        assert mb_client.admin_count() == 1
        assert mb_client.get_default_admin_id() == "test"

    async def test_init_multi_admin(self, multi_admin):
        assert mb_client.admin_count() == 2
        assert mb_client.get_default_admin_id() == "persoonlijk"

    async def test_get_client_default(self, single_admin):
        client = mb_client.get_client()
        assert isinstance(client, httpx.AsyncClient)

    async def test_get_client_by_id(self, multi_admin):
        client = mb_client.get_client("bedrijf")
        assert isinstance(client, httpx.AsyncClient)
        assert "222" in str(client.base_url)

    async def test_get_client_unknown_raises(self, single_admin):
        with pytest.raises(ValueError, match="niet gevonden"):
            mb_client.get_client("onbekend")

    async def test_get_client_not_initialized_raises(self):
        with pytest.raises(RuntimeError, match="niet geinitialiseerd"):
            mb_client.get_client()

    async def test_list_administrations(self, multi_admin):
        admins = mb_client.list_administrations()
        assert len(admins) == 2
        assert admins[0]["id"] == "persoonlijk"
        assert admins[1]["id"] == "bedrijf"

    async def test_close_clears_state(self, single_admin):
        await mb_client.close()
        assert mb_client.admin_count() == 0
        assert mb_client.get_default_admin_id() is None


class TestClientRequests:
    async def test_list_contacts(self, single_admin, httpx_mock):
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/123/contacts.json",
            json=[{"id": "1", "company_name": "Test BV"}],
        )
        result = await mb_client.list_contacts()
        assert len(result) == 1
        assert result[0]["company_name"] == "Test BV"

    async def test_list_contacts_with_query(self, single_admin, httpx_mock):
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/123/contacts.json?query=Test",
            json=[{"id": "1"}],
        )
        result = await mb_client.list_contacts(query="Test")
        assert len(result) == 1

    async def test_get_contact(self, single_admin, httpx_mock):
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/123/contacts/42.json",
            json={"id": "42", "company_name": "Acme"},
        )
        result = await mb_client.get_contact(contact_id="42")
        assert result["id"] == "42"

    async def test_multi_admin_routing(self, multi_admin, httpx_mock):
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/222/contacts.json",
            json=[{"id": "99"}],
        )
        result = await mb_client.list_contacts("bedrijf")
        assert result[0]["id"] == "99"

    async def test_rate_limit_retry(self, single_admin, httpx_mock):
        httpx_mock.add_response(status_code=429, headers={"Retry-After": "0"})
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/123/contacts.json",
            json=[],
        )
        result = await mb_client.list_contacts()
        assert result == []

    async def test_error_mapping_401(self, single_admin, httpx_mock):
        httpx_mock.add_response(status_code=401)
        with pytest.raises(RuntimeError, match="API token ongeldig"):
            await mb_client.list_contacts()

    async def test_error_mapping_422(self, single_admin, httpx_mock):
        httpx_mock.add_response(status_code=422, json={"error": "bad input"})
        with pytest.raises(RuntimeError, match="validatiefout"):
            await mb_client.list_contacts()

    async def test_create_time_entry(self, single_admin, httpx_mock):
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/123/time_entries.json",
            json={"id": "5"},
        )
        result = await mb_client.create_time_entry(
            contact_id="1", description="Dev werk", hours=2.5
        )
        assert result["id"] == "5"

    async def test_create_invoice(self, single_admin, httpx_mock):
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/123/sales_invoices.json",
            json={"id": "10"},
        )
        result = await mb_client.create_invoice(
            contact_id="1",
            line_items=[{"description": "Werk", "price": 100.0}],
        )
        assert result["id"] == "10"


# --- Extension setup tests ---


class TestExtensionSetup:
    async def test_setup_loads_single_admin(self):
        ctx = ExtensionContext(
            extension_id="moneybird",
            config={
                "api_url": "https://moneybird.test/api/v2",
                "default_hourly_rate": 85.0,
                "administrations": [
                    {
                        "id": "test",
                        "api_token_env": "MB_TOKEN_TEST",
                        "administration_id_env": "MB_ADMIN_TEST",
                    }
                ],
            },
        )
        with patch.dict("os.environ", {"MB_TOKEN_TEST": "tok", "MB_ADMIN_TEST": "123"}):
            ext = MoneybirdExtension(ctx)
            await ext.setup()
            assert mb_client.admin_count() == 1
            await ext.teardown()

    async def test_setup_skips_missing_env(self):
        ctx = ExtensionContext(
            extension_id="moneybird",
            config={
                "administrations": [
                    {
                        "id": "has_env",
                        "api_token_env": "MB_T1",
                        "administration_id_env": "MB_A1",
                    },
                    {
                        "id": "no_env",
                        "api_token_env": "MB_T2",
                        "administration_id_env": "MB_A2",
                    },
                ],
            },
        )
        with patch.dict("os.environ", {"MB_T1": "tok", "MB_A1": "111"}, clear=False):
            ext = MoneybirdExtension(ctx)
            # Verwijder env vars voor de tweede admin
            import os
            os.environ.pop("MB_T2", None)
            os.environ.pop("MB_A2", None)
            await ext.setup()
            assert mb_client.admin_count() == 1
            assert mb_client.get_default_admin_id() == "has_env"
            await ext.teardown()

    async def test_setup_fails_without_any_env(self):
        ctx = ExtensionContext(
            extension_id="moneybird",
            config={
                "administrations": [
                    {
                        "id": "test",
                        "api_token_env": "MB_MISSING_1",
                        "administration_id_env": "MB_MISSING_2",
                    },
                ],
            },
        )
        with patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("MB_MISSING_1", None)
            os.environ.pop("MB_MISSING_2", None)
            ext = MoneybirdExtension(ctx)
            with pytest.raises(RuntimeError, match="Geen enkele Moneybird"):
                await ext.setup()

    async def test_setup_fails_without_administrations_config(self):
        ctx = ExtensionContext(
            extension_id="moneybird",
            config={"administrations": []},
        )
        ext = MoneybirdExtension(ctx)
        with pytest.raises(RuntimeError, match="Geen administraties"):
            await ext.setup()


# --- Tool tests ---


class TestMoneybirdTool:
    @pytest.fixture
    def tool(self):
        return mb_tools.MoneybirdTool()

    async def test_action_required(self, tool):
        result = await tool.execute()
        assert "Error" in result
        assert "action" in result

    async def test_unknown_action(self, tool):
        result = await tool.execute(action="blah")
        assert "Error" in result
        assert "onbekende action" in result

    async def test_list_administrations(self, tool, multi_admin):
        result = await tool.execute(action="list_administrations")
        assert "persoonlijk" in result
        assert "bedrijf" in result

    async def test_multi_admin_requires_administration(self, tool, multi_admin):
        result = await tool.execute(action="list_contacts")
        assert "Error" in result
        assert "meerdere administraties" in result

    async def test_single_admin_no_administration_needed(self, tool, single_admin, httpx_mock):
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/123/contacts.json",
            json=[],
        )
        result = await tool.execute(action="list_contacts")
        assert "Error" not in result

    async def test_list_contacts_with_admin(self, tool, multi_admin, httpx_mock):
        httpx_mock.add_response(
            url="https://moneybird.test/api/v2/111/contacts.json",
            json=[{"id": "1"}],
        )
        result = await tool.execute(action="list_contacts", administration="persoonlijk")
        assert '"id": "1"' in result

    async def test_get_contact_validates_id(self, tool, single_admin):
        result = await tool.execute(action="get_contact", contact_id="abc")
        assert "Error" in result
        assert "numeriek" in result

    async def test_get_contact_requires_id(self, tool, single_admin):
        result = await tool.execute(action="get_contact")
        assert "Error" in result
        assert "verplicht" in result

    async def test_create_time_entry_validates_hours(self, tool, single_admin):
        result = await tool.execute(
            action="create_time_entry",
            contact_id="1",
            description="test",
            hours=-1,
        )
        assert "Error" in result
        assert "groter dan 0" in result

    async def test_send_invoice_validates_method(self, tool, single_admin):
        result = await tool.execute(
            action="send_invoice",
            invoice_id="1",
            method="pigeon",
        )
        assert "Error" in result
        assert "Ongeldige method" in result

    async def test_link_booking_validates_type(self, tool, single_admin):
        result = await tool.execute(
            action="link_booking",
            financial_mutation_id="1",
            booking_type="InvalidType",
            booking_id="2",
        )
        assert "Error" in result
        assert "Ongeldige booking_type" in result

    async def test_parameters_schema(self, tool):
        schema = tool.parameters_schema()
        assert schema["type"] == "object"
        assert "action" in schema["properties"]
        assert schema["required"] == ["action"]
        assert "administration" in schema["properties"]
