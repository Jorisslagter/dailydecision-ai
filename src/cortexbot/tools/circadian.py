"""ManageCircadian tool -- beheer circadiane fases."""

from __future__ import annotations

import re
from typing import Any

from loguru import logger

from cortexbot.brain.circadian import CircadianSystem, Phase
from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,39}$")


class ManageCircadian(Tool):
    name = "manage_circadian"
    description = (
        "Beheer het circadiane ritme (dagritme) van CortexBot. "
        "Acties: status (toon huidige fase en alle fases), "
        "create (nieuwe fase toevoegen), "
        "edit (bestaande fase aanpassen), "
        "delete (fase verwijderen), "
        "reload (YAML herladen na handmatige wijziging)."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(self, circadian: CircadianSystem) -> None:
        self._circadian = circadian

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "status": self._status,
            "create": self._create,
            "edit": self._edit,
            "delete": self._delete,
            "reload": self._reload,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return await actions[action](**kwargs)

    async def _status(self, **_: Any) -> str:
        phase = self._circadian.get_current_phase()
        phases = self._circadian.phases

        lines = []
        if phase:
            lines.append(f"Huidige fase: {phase.label} ({phase.id})")
            if phase.restrictions:
                lines.append(f"Restricties: {', '.join(phase.restrictions)}")
        else:
            lines.append("Geen actieve fase op dit moment.")

        lines.append(f"\nAlle fases ({len(phases)}):")
        for p in phases:
            marker = " <-- actief" if phase and p.id == phase.id else ""
            restrictions = f" [{', '.join(p.restrictions)}]" if p.restrictions else ""
            lines.append(
                f"- {p.id}: {p.label} | {p.window} | "
                f"dagen: {','.join(p.days)}{restrictions}{marker}"
            )
        return "\n".join(lines)

    async def _create(self, **kwargs: Any) -> str:
        phase_id = kwargs.get("id", "")
        if not phase_id:
            return "Parameter 'id' is vereist."
        if not _ID_RE.match(phase_id):
            return f"Ongeldig id '{phase_id}'. Gebruik lowercase letters, cijfers, - of _ (2-40 tekens)."

        try:
            phase = Phase(
                id=phase_id,
                window=kwargs.get("window", "09:00-17:00"),
                days=kwargs.get("days", ["mon", "tue", "wed", "thu", "fri"]),
                label=kwargs.get("label", phase_id),
                description=kwargs.get("description", ""),
                restrictions=kwargs.get("restrictions", []),
            )
            self._circadian.add_phase(phase)
            logger.info("Circadian fase aangemaakt: {}", phase_id)
            return f"Fase '{phase_id}' aangemaakt."
        except ValueError as e:
            return f"Fout: {e}"
        except Exception as e:
            return f"Onverwachte fout bij aanmaken: {e}"

    async def _edit(self, **kwargs: Any) -> str:
        phase_id = kwargs.get("id", "")
        if not phase_id:
            return "Parameter 'id' is vereist."

        updates = {}
        for key in ("window", "days", "label", "description", "restrictions"):
            if key in kwargs:
                updates[key] = kwargs[key]

        if not updates:
            return "Geen wijzigingen opgegeven. Geef window, days, label, description of restrictions mee."

        try:
            updated = self._circadian.update_phase(phase_id, **updates)
            logger.info("Circadian fase bijgewerkt: {} ({})", phase_id, list(updates.keys()))
            return f"Fase '{phase_id}' bijgewerkt: {updated.label} | {updated.window}"
        except ValueError as e:
            return f"Fout: {e}"
        except Exception as e:
            return f"Onverwachte fout bij bewerken: {e}"

    async def _delete(self, **kwargs: Any) -> str:
        phase_id = kwargs.get("id", "")
        if not phase_id:
            return "Parameter 'id' is vereist."

        try:
            self._circadian.delete_phase(phase_id)
            logger.info("Circadian fase verwijderd: {}", phase_id)
            return f"Fase '{phase_id}' verwijderd."
        except ValueError as e:
            return f"Fout: {e}"

    async def _reload(self, **_: Any) -> str:
        self._circadian.load()
        count = len(self._circadian.phases)
        phase = self._circadian.get_current_phase()
        label = f", actieve fase: {phase.label}" if phase else ""
        return f"Circadian config herladen: {count} fases{label}."

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "create", "edit", "delete", "reload"],
                    "description": "De actie om uit te voeren.",
                },
                "id": {
                    "type": "string",
                    "description": "Fase ID (voor create/edit/delete).",
                },
                "window": {
                    "type": "string",
                    "description": "Tijdwindow in HH:MM-HH:MM format (voor create/edit).",
                },
                "days": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Lijst van dagen: mon, tue, wed, thu, fri, sat, sun.",
                },
                "label": {
                    "type": "string",
                    "description": "Display label voor de fase.",
                },
                "description": {
                    "type": "string",
                    "description": "Beschrijving van de fase.",
                },
                "restrictions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restricties: no_client_messaging, no_work.",
                },
            },
            "required": ["action"],
        }
