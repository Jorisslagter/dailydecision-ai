"""Moneybird tool -- action-based dispatch voor alle Moneybird API operaties."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

# Voeg extensie-directory toe aan sys.path zodat sibling imports werken
_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

import client as mb_client

# Regex voor ID validatie (Moneybird IDs zijn numeriek)
_ID_PATTERN = re.compile(r"^\d+$")

# Geldige states per resource
_INVOICE_STATES = {"draft", "open", "paid", "late", "all"}
_TIME_ENTRY_STATES = {"open", "billed", "all"}
_PURCHASE_STATES = {"new", "open", "paid", "late", "all"}
_SEND_METHODS = {"email", "hand", "post"}
_BOOKING_TYPES = {"SalesInvoice", "PurchaseInvoice", "LedgerAccount", "PaymentTransaction"}

# Alle ondersteunde acties
_ACTIONS = [
    "list_contacts",
    "get_contact",
    "list_time_entries",
    "create_time_entry",
    "list_invoices",
    "create_invoice",
    "send_invoice",
    "list_purchase_invoices",
    "create_purchase_invoice",
    "list_financial_accounts",
    "list_financial_mutations",
    "link_booking",
    "list_administrations",
]


def _validate_id(value: Any, name: str) -> str | None:
    """Valideer dat een ID een numerieke string is. Retourneert foutmelding of None."""
    if not value or not isinstance(value, str):
        return f"'{name}' is verplicht en moet een string zijn"
    if not _ID_PATTERN.match(value):
        return f"'{name}' moet een numeriek Moneybird ID zijn, kreeg: {value}"
    return None


def _require(kwargs: dict, key: str, label: str | None = None) -> tuple[str | None, str | None]:
    """Haal verplichte string parameter op. Retourneert (waarde, foutmelding)."""
    val = kwargs.get(key, "")
    if isinstance(val, str):
        val = val.strip()
    if not val:
        return None, f"'{label or key}' is verplicht"
    return val, None


def _format_result(data: Any, max_items: int = 50) -> str:
    """Formatteer API resultaat leesbaar."""
    if data is None:
        return "OK (geen data)"

    if isinstance(data, list):
        total = len(data)
        if total > max_items:
            data = data[:max_items]
            suffix = f"\n... ({total - max_items} items niet getoond)"
        else:
            suffix = ""
        return json.dumps(data, indent=2, ensure_ascii=False, default=str) + suffix

    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


class MoneybirdTool(Tool):
    name = "moneybird"
    description = (
        "Moneybird boekhouding: contacten, uren, facturen, inkoopfacturen en bankzaken. "
        "Gebruik 'action' om de gewenste operatie te kiezen. "
        "Bij meerdere administraties: geef 'administration' mee."
    )
    required_permission = PermissionLevel.EXECUTE

    async def execute(self, **kwargs: Any) -> str:
        action = kwargs.get("action", "").strip()
        if not action:
            return f"Error: 'action' is verplicht. Keuze uit: {', '.join(_ACTIONS)}"
        if action not in _ACTIONS:
            return f"Error: onbekende action '{action}'. Keuze uit: {', '.join(_ACTIONS)}"

        # Administratie selectie
        admin_id = kwargs.get("administration", "").strip() or None

        # Bij meerdere administraties: verplicht administration parameter
        if mb_client.admin_count() > 1 and admin_id is None and action != "list_administrations":
            admins = mb_client.list_administrations()
            names = [a["id"] for a in admins]
            return (
                f"Error: meerdere administraties geconfigureerd ({', '.join(names)}). "
                f"Geef 'administration' mee om aan te geven welke je wilt gebruiken. "
                f"Gebruik action='list_administrations' voor een overzicht."
            )

        try:
            result = await self._dispatch(action, admin_id, kwargs)
            return _format_result(result)
        except (RuntimeError, ValueError) as exc:
            return f"Error: {exc}"

    async def _dispatch(self, action: str, admin_id: str | None, kwargs: dict) -> Any:
        """Dispatch naar de juiste client functie met validatie."""

        if action == "list_administrations":
            return mb_client.list_administrations()

        if action == "list_contacts":
            query = kwargs.get("query", "").strip() or None
            return await mb_client.list_contacts(admin_id, query=query)

        if action == "get_contact":
            cid, err = _require(kwargs, "contact_id")
            if err:
                raise ValueError(err)
            err = _validate_id(cid, "contact_id")
            if err:
                raise ValueError(err)
            return await mb_client.get_contact(admin_id, contact_id=cid)

        if action == "list_time_entries":
            contact_id = kwargs.get("contact_id", "").strip() or None
            if contact_id:
                err = _validate_id(contact_id, "contact_id")
                if err:
                    raise ValueError(err)
            state = kwargs.get("state", "").strip() or None
            if state and state not in _TIME_ENTRY_STATES:
                raise ValueError(f"Ongeldige state '{state}'. Keuze uit: {', '.join(_TIME_ENTRY_STATES)}")
            return await mb_client.list_time_entries(admin_id, contact_id=contact_id, state=state)

        if action == "create_time_entry":
            cid, err = _require(kwargs, "contact_id")
            if err:
                raise ValueError(err)
            err = _validate_id(cid, "contact_id")
            if err:
                raise ValueError(err)
            desc, err = _require(kwargs, "description")
            if err:
                raise ValueError(err)
            hours = kwargs.get("hours")
            if hours is None:
                raise ValueError("'hours' is verplicht")
            try:
                hours = float(hours)
            except (ValueError, TypeError):
                raise ValueError(f"'hours' moet een getal zijn, kreeg: {hours}")
            if hours <= 0:
                raise ValueError("'hours' moet groter dan 0 zijn")
            started_at = kwargs.get("started_at", "").strip() or None
            project_id = kwargs.get("project_id", "").strip() or None
            if project_id:
                err = _validate_id(project_id, "project_id")
                if err:
                    raise ValueError(err)
            return await mb_client.create_time_entry(
                admin_id,
                contact_id=cid,
                description=desc,
                hours=hours,
                started_at=started_at,
                project_id=project_id,
            )

        if action == "list_invoices":
            state = kwargs.get("state", "").strip() or None
            if state and state not in _INVOICE_STATES:
                raise ValueError(f"Ongeldige state '{state}'. Keuze uit: {', '.join(_INVOICE_STATES)}")
            period = kwargs.get("period", "").strip() or None
            return await mb_client.list_invoices(admin_id, state=state, period=period)

        if action == "create_invoice":
            cid, err = _require(kwargs, "contact_id")
            if err:
                raise ValueError(err)
            err = _validate_id(cid, "contact_id")
            if err:
                raise ValueError(err)
            line_items = kwargs.get("line_items")
            if not line_items or not isinstance(line_items, list):
                raise ValueError("'line_items' is verplicht en moet een lijst zijn")
            reference = kwargs.get("reference", "").strip() or None
            return await mb_client.create_invoice(
                admin_id, contact_id=cid, line_items=line_items, reference=reference
            )

        if action == "send_invoice":
            iid, err = _require(kwargs, "invoice_id")
            if err:
                raise ValueError(err)
            err = _validate_id(iid, "invoice_id")
            if err:
                raise ValueError(err)
            method = kwargs.get("method", "email").strip()
            if method not in _SEND_METHODS:
                raise ValueError(f"Ongeldige method '{method}'. Keuze uit: {', '.join(_SEND_METHODS)}")
            return await mb_client.send_invoice(admin_id, invoice_id=iid, method=method)

        if action == "list_purchase_invoices":
            state = kwargs.get("state", "").strip() or None
            if state and state not in _PURCHASE_STATES:
                raise ValueError(f"Ongeldige state '{state}'. Keuze uit: {', '.join(_PURCHASE_STATES)}")
            return await mb_client.list_purchase_invoices(admin_id, state=state)

        if action == "create_purchase_invoice":
            cid, err = _require(kwargs, "contact_id")
            if err:
                raise ValueError(err)
            err = _validate_id(cid, "contact_id")
            if err:
                raise ValueError(err)
            ref, err = _require(kwargs, "reference")
            if err:
                raise ValueError(err)
            date_str, err = _require(kwargs, "date")
            if err:
                raise ValueError(err)
            line_items = kwargs.get("line_items")
            if not line_items or not isinstance(line_items, list):
                raise ValueError("'line_items' is verplicht en moet een lijst zijn")
            return await mb_client.create_purchase_invoice(
                admin_id,
                contact_id=cid,
                reference=ref,
                date_str=date_str,
                line_items=line_items,
            )

        if action == "list_financial_accounts":
            return await mb_client.list_financial_accounts(admin_id)

        if action == "list_financial_mutations":
            faid, err = _require(kwargs, "financial_account_id")
            if err:
                raise ValueError(err)
            err = _validate_id(faid, "financial_account_id")
            if err:
                raise ValueError(err)
            period = kwargs.get("period", "").strip() or None
            return await mb_client.list_financial_mutations(
                admin_id, financial_account_id=faid, period=period
            )

        if action == "link_booking":
            fmid, err = _require(kwargs, "financial_mutation_id")
            if err:
                raise ValueError(err)
            err = _validate_id(fmid, "financial_mutation_id")
            if err:
                raise ValueError(err)
            btype, err = _require(kwargs, "booking_type")
            if err:
                raise ValueError(err)
            if btype not in _BOOKING_TYPES:
                raise ValueError(
                    f"Ongeldige booking_type '{btype}'. Keuze uit: {', '.join(_BOOKING_TYPES)}"
                )
            bid, err = _require(kwargs, "booking_id")
            if err:
                raise ValueError(err)
            err = _validate_id(bid, "booking_id")
            if err:
                raise ValueError(err)
            price = kwargs.get("price")
            if price is not None:
                try:
                    price = float(price)
                except (ValueError, TypeError):
                    raise ValueError(f"'price' moet een getal zijn, kreeg: {price}")
            return await mb_client.link_booking_to_mutation(
                admin_id,
                financial_mutation_id=fmid,
                booking_type=btype,
                booking_id=bid,
                price=price,
            )

        raise ValueError(f"Onbekende action: {action}")

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "De Moneybird operatie om uit te voeren",
                    "enum": _ACTIONS,
                },
                "administration": {
                    "type": "string",
                    "description": (
                        "Administratie ID (bijv. 'persoonlijk', 'bedrijf'). "
                        "Verplicht bij meerdere administraties. "
                        "Gebruik action='list_administrations' voor een overzicht."
                    ),
                },
                "contact_id": {
                    "type": "string",
                    "description": "Moneybird contact ID (numeriek)",
                },
                "query": {
                    "type": "string",
                    "description": "Zoekterm voor contacten",
                },
                "description": {
                    "type": "string",
                    "description": "Beschrijving (voor uren of factuurregels)",
                },
                "hours": {
                    "type": "number",
                    "description": "Aantal uren (voor create_time_entry)",
                },
                "started_at": {
                    "type": "string",
                    "description": "Startdatum (formaat: 2024-01-15)",
                },
                "project_id": {
                    "type": "string",
                    "description": "Project ID (numeriek, optioneel)",
                },
                "state": {
                    "type": "string",
                    "description": "Filter op status (bijv. draft, open, paid, all)",
                },
                "period": {
                    "type": "string",
                    "description": "Periode filter (bijv. this_month, prev_month, this_year)",
                },
                "line_items": {
                    "type": "array",
                    "description": "Factuurregels: [{description, price, amount?, tax_rate_id?}]",
                    "items": {"type": "object"},
                },
                "reference": {
                    "type": "string",
                    "description": "Referentie/kenmerk voor factuur",
                },
                "invoice_id": {
                    "type": "string",
                    "description": "Factuur ID (numeriek)",
                },
                "method": {
                    "type": "string",
                    "description": "Verzendmethode: email, hand, post",
                    "enum": sorted(_SEND_METHODS),
                },
                "date": {
                    "type": "string",
                    "description": "Datum (formaat: 2024-01-15, voor inkoopfactuur)",
                },
                "financial_account_id": {
                    "type": "string",
                    "description": "Financieel account ID (numeriek)",
                },
                "financial_mutation_id": {
                    "type": "string",
                    "description": "Banktransactie ID (numeriek)",
                },
                "booking_type": {
                    "type": "string",
                    "description": "Type boeking om te koppelen",
                    "enum": sorted(_BOOKING_TYPES),
                },
                "booking_id": {
                    "type": "string",
                    "description": "ID van de boeking om te koppelen (numeriek)",
                },
                "price": {
                    "type": "number",
                    "description": "Bedrag voor gedeeltelijke koppeling (optioneel)",
                },
            },
            "required": ["action"],
        }
