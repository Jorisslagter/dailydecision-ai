"""Moneybird API client -- async httpx wrapper met multi-administratie support."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx
from loguru import logger

# Module-level state, gezet door MoneybirdExtension.setup()
_clients: dict[str, httpx.AsyncClient] = {}
_configs: dict[str, _AdminConfig] = {}
_admin_order: list[str] = []  # volgorde van registratie (eerste = default)


@dataclass
class _AdminConfig:
    id: str
    api_token: str
    administration_id: str
    api_url: str
    default_hourly_rate: float


# -- Lifecycle ---------------------------------------------------------------


async def init(
    administrations: list[dict[str, str]],
    *,
    api_url: str = "https://moneybird.com/api/v2",
    default_hourly_rate: float = 85.0,
) -> None:
    """Initialiseer clients voor meerdere administraties.

    administrations: [{"id": "persoonlijk", "api_token": "...", "administration_id": "..."}]
    """
    global _clients, _configs, _admin_order

    for admin in administrations:
        admin_id = admin["id"]
        config = _AdminConfig(
            id=admin_id,
            api_token=admin["api_token"],
            administration_id=admin["administration_id"],
            api_url=api_url.rstrip("/"),
            default_hourly_rate=default_hourly_rate,
        )
        _configs[admin_id] = config
        _clients[admin_id] = httpx.AsyncClient(
            base_url=f"{config.api_url}/{config.administration_id}",
            headers={
                "Authorization": f"Bearer {config.api_token}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
        )
        _admin_order.append(admin_id)


async def close() -> None:
    global _clients, _configs, _admin_order
    for client in _clients.values():
        await client.aclose()
    _clients.clear()
    _configs.clear()
    _admin_order.clear()


def get_client(admin_id: str | None = None) -> httpx.AsyncClient:
    """Haal de httpx client voor een administratie. None = eerste/default."""
    if not _clients:
        raise RuntimeError("Moneybird client niet geinitialiseerd")

    if admin_id is None:
        admin_id = _admin_order[0]

    if admin_id not in _clients:
        available = ", ".join(_admin_order)
        raise ValueError(
            f"Administratie '{admin_id}' niet gevonden. Beschikbaar: {available}"
        )
    return _clients[admin_id]


def list_administrations() -> list[dict[str, str]]:
    """Geef overzicht van geconfigureerde administraties."""
    return [
        {"id": cfg.id, "administration_id": cfg.administration_id}
        for cfg in (_configs[aid] for aid in _admin_order)
    ]


def get_default_admin_id() -> str | None:
    """Geef de default administratie ID, of None als er geen zijn."""
    return _admin_order[0] if _admin_order else None


def admin_count() -> int:
    return len(_admin_order)


# -- Base request ------------------------------------------------------------

_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 1.0  # seconden

_ERROR_MAP = {
    401: "API token ongeldig of verlopen. Controleer de API token voor deze administratie.",
    403: "Geen toegang. Controleer de API token scopes.",
    404: "Niet gevonden in Moneybird.",
    500: "Moneybird server error. Probeer later opnieuw.",
}


async def _request(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    **kwargs: Any,
) -> Any:
    """Base request met error mapping en retry voor 429."""
    last_error: Exception | None = None

    for attempt in range(_MAX_RETRIES):
        try:
            resp = await client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            logger.error("Moneybird HTTP fout: {}", exc)
            raise RuntimeError(f"Moneybird verbindingsfout: {exc}") from exc

        # Rate limit: retry met exponential backoff
        if resp.status_code == 429:
            delay = _RETRY_BASE_DELAY * (2**attempt)
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    delay = float(retry_after)
                except ValueError:
                    pass
            logger.warning(
                "Moneybird rate limit (429), retry {} na {}s",
                attempt + 1,
                delay,
            )
            last_error = RuntimeError(f"Rate limit bereikt (poging {attempt + 1})")
            await asyncio.sleep(delay)
            continue

        # Bekende foutcodes
        if resp.status_code in _ERROR_MAP:
            msg = _ERROR_MAP[resp.status_code]
            logger.error("Moneybird {} {}: {}", method, path, msg)
            raise RuntimeError(msg)

        # Validatie errors (422)
        if resp.status_code == 422:
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text
            logger.error("Moneybird validatiefout: {}", detail)
            raise RuntimeError(f"Moneybird validatiefout: {detail}")

        # Overige foutcodes
        if resp.status_code >= 400:
            logger.error(
                "Moneybird onverwachte fout {}: {}",
                resp.status_code,
                resp.text[:500],
            )
            raise RuntimeError(
                f"Moneybird fout {resp.status_code}: {resp.text[:500]}"
            )

        # Succes
        if resp.status_code == 204:
            return None
        return resp.json()

    # Alle retries gefaald (alleen bij 429)
    raise last_error or RuntimeError("Moneybird request mislukt na retries")


# -- Contacts ----------------------------------------------------------------


async def list_contacts(admin_id: str | None = None, query: str | None = None) -> list[dict]:
    """Zoek contacten. Zonder query: alle contacten."""
    client = get_client(admin_id)
    params = {}
    if query:
        params["query"] = query
    return await _request(client, "GET", "/contacts.json", params=params)


async def get_contact(admin_id: str | None = None, *, contact_id: str) -> dict:
    client = get_client(admin_id)
    return await _request(client, "GET", f"/contacts/{contact_id}.json")


# -- Time entries ------------------------------------------------------------


async def list_time_entries(
    admin_id: str | None = None,
    *,
    contact_id: str | None = None,
    state: str | None = None,
) -> list[dict]:
    """Haal uren op, optioneel gefilterd op contact en state (open/billed/all)."""
    client = get_client(admin_id)
    params: dict[str, str] = {}
    if contact_id:
        params["filter"] = f"contact_id:{contact_id}"
    result: list[dict] = await _request(
        client, "GET", "/time_entries.json", params=params
    )
    if state and state != "all":
        if state == "open":
            result = [e for e in result if not e.get("billable", True) or not e.get("sales_invoice_id")]
        elif state == "billed":
            result = [e for e in result if e.get("sales_invoice_id")]
    return result


async def create_time_entry(
    admin_id: str | None = None,
    *,
    contact_id: str,
    description: str,
    hours: float,
    started_at: str | None = None,
    project_id: str | None = None,
) -> dict:
    """Registreer uren. started_at formaat: 2024-01-15."""
    client = get_client(admin_id)
    total_minutes = int(hours * 60)

    data: dict[str, Any] = {
        "time_entry": {
            "contact_id": contact_id,
            "description": description,
            "started_at": started_at or "",
            "ended_at": "",
            "paused_duration": 0,
        }
    }

    if started_at:
        data["time_entry"]["started_at"] = f"{started_at} 09:00"
        h, m = divmod(total_minutes, 60)
        data["time_entry"]["ended_at"] = f"{started_at} {9 + h:02d}:{m:02d}"
    else:
        data["time_entry"]["started_at"] = ""
        data["time_entry"]["ended_at"] = ""

    if project_id:
        data["time_entry"]["project_id"] = project_id

    return await _request(client, "POST", "/time_entries.json", json=data)


# -- Invoices ----------------------------------------------------------------


async def list_invoices(
    admin_id: str | None = None,
    *,
    state: str | None = None,
    period: str | None = None,
) -> list[dict]:
    """Haal facturen op. state: draft/open/paid/all. period: this_month, prev_month, etc."""
    client = get_client(admin_id)
    params: dict[str, str] = {}
    filter_parts: list[str] = []
    if state and state != "all":
        filter_parts.append(f"state:{state}")
    if period:
        filter_parts.append(f"period:{period}")
    if filter_parts:
        params["filter"] = ",".join(filter_parts)
    return await _request(client, "GET", "/sales_invoices.json", params=params)


async def create_invoice(
    admin_id: str | None = None,
    *,
    contact_id: str,
    line_items: list[dict],
    reference: str | None = None,
) -> dict:
    """Maak een factuur aan.

    line_items: [{"description": "...", "price": 100.0, "amount": "1 x", "tax_rate_id": "..."}]
    """
    client = get_client(admin_id)
    data: dict[str, Any] = {
        "sales_invoice": {
            "contact_id": contact_id,
            "details_attributes": line_items,
        }
    }
    if reference:
        data["sales_invoice"]["reference"] = reference
    return await _request(client, "POST", "/sales_invoices.json", json=data)


async def send_invoice(
    admin_id: str | None = None,
    *,
    invoice_id: str,
    method: str = "email",
) -> dict:
    """Verstuur een factuur. method: email, hand, post."""
    client = get_client(admin_id)
    data = {
        "sales_invoice_sending": {
            "delivery_method": method,
        }
    }
    return await _request(
        client,
        "PATCH",
        f"/sales_invoices/{invoice_id}/send_invoice.json",
        json=data,
    )


# -- Purchase invoices -------------------------------------------------------


async def list_purchase_invoices(
    admin_id: str | None = None,
    *,
    state: str | None = None,
) -> list[dict]:
    client = get_client(admin_id)
    params: dict[str, str] = {}
    if state and state != "all":
        params["filter"] = f"state:{state}"
    return await _request(client, "GET", "/documents/purchase_invoices.json", params=params)


async def create_purchase_invoice(
    admin_id: str | None = None,
    *,
    contact_id: str,
    reference: str,
    date_str: str,
    line_items: list[dict],
) -> dict:
    """Maak een inkoopfactuur aan.

    line_items: [{"description": "...", "price": 100.0, "tax_rate_id": "..."}]
    """
    client = get_client(admin_id)
    data = {
        "purchase_invoice": {
            "contact_id": contact_id,
            "reference": reference,
            "date": date_str,
            "details_attributes": line_items,
        }
    }
    return await _request(client, "POST", "/documents/purchase_invoices.json", json=data)


# -- Financial accounts & mutations ------------------------------------------


async def list_financial_accounts(admin_id: str | None = None) -> list[dict]:
    client = get_client(admin_id)
    return await _request(client, "GET", "/financial_accounts.json")


async def list_financial_mutations(
    admin_id: str | None = None,
    *,
    financial_account_id: str,
    period: str | None = None,
) -> list[dict]:
    client = get_client(admin_id)
    params: dict[str, str] = {}
    if period:
        params["filter"] = f"period:{period}"
    return await _request(
        client,
        "GET",
        f"/financial_accounts/{financial_account_id}/financial_mutations.json",
        params=params,
    )


async def link_booking_to_mutation(
    admin_id: str | None = None,
    *,
    financial_mutation_id: str,
    booking_type: str,
    booking_id: str,
    price: float | None = None,
) -> dict:
    """Koppel een boeking aan een bank-transactie.

    booking_type: SalesInvoice, PurchaseInvoice, etc.
    """
    client = get_client(admin_id)
    data: dict[str, Any] = {
        "booking_type": booking_type,
        "booking_id": booking_id,
    }
    if price is not None:
        data["price_base"] = str(price)
    return await _request(
        client,
        "PATCH",
        f"/financial_mutations/{financial_mutation_id}/link_booking.json",
        json=data,
    )
