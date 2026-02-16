"""ManageAgents tool -- beheer agent profiles via connections.json."""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

from cortexbot.models.types import PermissionLevel
from cortexbot.tools.base import Tool

# Validatie constanten
_NAME_RE = re.compile(r"^[a-z][a-z0-9-]{1,29}$")
_VALID_TRUST_LEVELS = {"owner", "trusted", "external"}
_VALID_PERMISSION_LEVELS = {e.value for e in PermissionLevel}
_MAX_ITERATIONS_RANGE = (1, 100)
_MAX_TOKENS_RANGE = (0, 500_000)  # 0 = onbeperkt


class ManageAgents(Tool):
    name = "manage_agents"
    description = (
        "Beheer agent profiles in de CortexBot configuratie. "
        "Acties: list (toon alle agents), get (details van 1 agent), "
        "create (nieuw profile), update (wijzig profile), delete (verwijder profile). "
        "Alleen beschikbaar voor ADMIN gebruikers."
    )
    required_permission = PermissionLevel.ADMIN

    def __init__(
        self,
        config_path: Path,
        on_config_changed: Callable[[], None] | None = None,
    ) -> None:
        self._config_path = Path(config_path)
        self._on_config_changed = on_config_changed

    async def execute(self, action: str = "", **kwargs: Any) -> str:
        actions = {
            "list": self._list,
            "get": self._get,
            "create": self._create,
            "update": self._update,
            "delete": self._delete,
        }
        if action not in actions:
            return f"Ongeldige actie '{action}'. Kies uit: {', '.join(actions)}"
        return actions[action](**kwargs)

    # --- Acties ---

    def _list(self, **_: Any) -> str:
        data = self._read_config()
        agents = data.get("agents", {})
        if not agents:
            return "Geen agent profiles geconfigureerd."

        lines = []
        for name, profile in agents.items():
            trust = profile.get("trust_level", "owner")
            perm = profile.get("permission_level", "execute")
            lines.append(f"- {name}: trust={trust}, permission={perm}")
        return "\n".join(lines)

    def _get(self, name: str = "", **_: Any) -> str:
        if not name:
            return "Parameter 'name' is vereist."
        data = self._read_config()
        agents = data.get("agents", {})
        if name not in agents:
            return f"Agent '{name}' niet gevonden."
        return json.dumps(agents[name], indent=2)

    def _create(self, name: str = "", **kwargs: Any) -> str:
        if not name:
            return "Parameter 'name' is vereist."

        if err := self._validate_name(name):
            return err

        trust_level = kwargs.get("trust_level", "trusted")
        permission_level = kwargs.get("permission_level", "read")
        allowed_tools = kwargs.get("allowed_tools")
        blocked_tools = kwargs.get("blocked_tools", [])
        can_spawn_agents = kwargs.get("can_spawn_agents", [])
        can_contact = kwargs.get("can_contact")
        max_iterations = kwargs.get("max_iterations", 25)
        max_tokens_per_task = kwargs.get("max_tokens_per_task", 0)

        # Valideer velden
        if err := self._validate_fields(
            trust_level=trust_level,
            permission_level=permission_level,
            allowed_tools=allowed_tools,
            blocked_tools=blocked_tools,
            can_contact=can_contact,
            max_iterations=max_iterations,
            max_tokens_per_task=max_tokens_per_task,
        ):
            return err

        def mutate(data: dict) -> str | None:
            agents = data.setdefault("agents", {})
            if name in agents:
                return f"Agent '{name}' bestaat al. Gebruik action='update' om te wijzigen."

            # Valideer can_spawn_agents referenties (inclusief het nieuwe profile zelf)
            for ref in can_spawn_agents:
                if ref != name and ref not in agents:
                    return f"can_spawn_agents bevat onbekend agent profile: '{ref}'"

            # Valideer can_contact referenties
            if can_contact is not None:
                for ref in can_contact:
                    if ref != name and ref not in agents:
                        return f"can_contact bevat onbekend agent profile: '{ref}'"

            agents[name] = {
                "trust_level": trust_level,
                "permission_level": permission_level,
                "allowed_tools": allowed_tools,
                "blocked_tools": blocked_tools,
                "can_spawn_agents": can_spawn_agents,
                "can_contact": can_contact,
                "max_iterations": max_iterations,
                "max_tokens_per_task": max_tokens_per_task,
            }
            return None

        return self._locked_mutate(mutate, f"Agent '{name}' aangemaakt.")

    def _update(self, name: str = "", **kwargs: Any) -> str:
        if not name:
            return "Parameter 'name' is vereist."

        # Verzamel alleen meegegeven velden
        updates: dict[str, Any] = {}
        field_map = {
            "trust_level": kwargs.get("trust_level"),
            "permission_level": kwargs.get("permission_level"),
            "allowed_tools": kwargs.get("allowed_tools"),
            "blocked_tools": kwargs.get("blocked_tools"),
            "can_spawn_agents": kwargs.get("can_spawn_agents"),
            "can_contact": kwargs.get("can_contact"),
            "max_iterations": kwargs.get("max_iterations"),
            "max_tokens_per_task": kwargs.get("max_tokens_per_task"),
        }
        for key, val in field_map.items():
            if val is not None:
                updates[key] = val

        if not updates:
            return "Geen velden opgegeven om te wijzigen."

        # Valideer de opgegeven velden
        if err := self._validate_fields(**updates):
            return err

        def mutate(data: dict) -> str | None:
            agents = data.get("agents", {})
            if name not in agents:
                return f"Agent '{name}' niet gevonden."

            # Valideer can_spawn_agents referenties
            if "can_spawn_agents" in updates:
                for ref in updates["can_spawn_agents"]:
                    if ref not in agents:
                        return f"can_spawn_agents bevat onbekend agent profile: '{ref}'"

            # Valideer can_contact referenties
            if "can_contact" in updates and updates["can_contact"] is not None:
                for ref in updates["can_contact"]:
                    if ref not in agents:
                        return f"can_contact bevat onbekend agent profile: '{ref}'"

            agents[name].update(updates)
            return None

        return self._locked_mutate(mutate, f"Agent '{name}' bijgewerkt.")

    def _delete(self, name: str = "", **_: Any) -> str:
        if not name:
            return "Parameter 'name' is vereist."

        def mutate(data: dict) -> str | None:
            agents = data.get("agents", {})
            if name not in agents:
                return f"Agent '{name}' niet gevonden."

            # Check of er connections aan dit profile hangen
            connections = data.get("connections", [])
            linked = [c["id"] for c in connections if c.get("agent") == name]
            if linked:
                return (
                    f"Kan agent '{name}' niet verwijderen: "
                    f"gekoppeld aan connecties: {', '.join(linked)}"
                )

            del agents[name]

            # Verwijder referenties uit can_spawn_agents van andere agents
            for profile in agents.values():
                spawns = profile.get("can_spawn_agents", [])
                if name in spawns:
                    profile["can_spawn_agents"] = [s for s in spawns if s != name]

            return None

        return self._locked_mutate(mutate, f"Agent '{name}' verwijderd.")

    # --- Validatie ---

    @staticmethod
    def _validate_name(name: str) -> str | None:
        if not _NAME_RE.match(name):
            return (
                f"Ongeldige naam '{name}'. "
                "Vereist: lowercase, start met letter, 2-30 tekens, "
                "alleen letters, cijfers en hyphens."
            )
        return None

    @staticmethod
    def _validate_fields(**fields: Any) -> str | None:
        if "trust_level" in fields:
            if fields["trust_level"] not in _VALID_TRUST_LEVELS:
                return f"Ongeldig trust_level '{fields['trust_level']}'. Kies uit: {', '.join(sorted(_VALID_TRUST_LEVELS))}"

        if "permission_level" in fields:
            if fields["permission_level"] not in _VALID_PERMISSION_LEVELS:
                return f"Ongeldig permission_level '{fields['permission_level']}'. Kies uit: {', '.join(sorted(_VALID_PERMISSION_LEVELS))}"

        if "allowed_tools" in fields:
            val = fields["allowed_tools"]
            if val is not None and not isinstance(val, list):
                return "allowed_tools moet null of een lijst zijn."
            if isinstance(val, list) and not all(isinstance(t, str) for t in val):
                return "allowed_tools moet een lijst van strings zijn."

        if "blocked_tools" in fields:
            val = fields["blocked_tools"]
            if not isinstance(val, list) or not all(isinstance(t, str) for t in val):
                return "blocked_tools moet een lijst van strings zijn."

        if "can_contact" in fields:
            val = fields["can_contact"]
            if val is not None and not isinstance(val, list):
                return "can_contact moet null of een lijst zijn."
            if isinstance(val, list) and not all(isinstance(t, str) for t in val):
                return "can_contact moet een lijst van strings zijn."

        if "max_iterations" in fields:
            val = fields["max_iterations"]
            lo, hi = _MAX_ITERATIONS_RANGE
            if not isinstance(val, int) or val < lo or val > hi:
                return f"max_iterations moet een integer zijn tussen {lo} en {hi}."

        if "max_tokens_per_task" in fields:
            val = fields["max_tokens_per_task"]
            lo, hi = _MAX_TOKENS_RANGE
            if not isinstance(val, int) or val < lo or val > hi:
                return f"max_tokens_per_task moet een integer zijn tussen {lo} en {hi}."

        return None

    # --- File I/O met locking ---

    def _read_config(self) -> dict:
        if not self._config_path.exists():
            return {"agents": {}, "connections": []}
        return json.loads(self._config_path.read_text(encoding="utf-8"))

    def _locked_mutate(self, mutate_fn: Callable[[dict], str | None], success_msg: str) -> str:
        """Lees config, pas mutatie toe, schrijf atomair terug -- met file lock."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)

        # Open of maak het config bestand
        if not self._config_path.exists():
            self._config_path.write_text("{}", encoding="utf-8")

        with open(self._config_path, "r+", encoding="utf-8") as f:
            # Exclusief lock voor de duur van read-modify-write
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                content = f.read()
                data = json.loads(content) if content.strip() else {"agents": {}, "connections": []}

                # Voer mutatie uit
                error = mutate_fn(data)
                if error:
                    return error

                # Schrijf atomair via temp file + rename
                dir_path = self._config_path.parent
                fd, tmp_path = tempfile.mkstemp(dir=dir_path, suffix=".tmp")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                        json.dump(data, tmp, indent=2, ensure_ascii=False)
                        tmp.write("\n")
                    os.replace(tmp_path, self._config_path)
                except BaseException:
                    # Cleanup temp file bij fout
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                    raise
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

        # Notificeer dat config is gewijzigd
        if self._on_config_changed:
            self._on_config_changed()

        return success_msg

    # --- Schema ---

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "get", "create", "update", "delete"],
                    "description": "De actie om uit te voeren.",
                },
                "name": {
                    "type": "string",
                    "description": "Naam van het agent profile (vereist voor get/create/update/delete).",
                },
                "trust_level": {
                    "type": "string",
                    "enum": ["owner", "trusted", "external"],
                    "description": "Vertrouwensniveau van de agent.",
                },
                "permission_level": {
                    "type": "string",
                    "enum": ["read", "write", "execute", "admin"],
                    "description": "Machtigingsniveau van de agent.",
                },
                "allowed_tools": {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                    "description": "Whitelist van tools (null = alles toegestaan).",
                },
                "blocked_tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Blacklist van tools.",
                },
                "can_spawn_agents": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Welke agent profiles deze agent mag spawnen.",
                },
                "can_contact": {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                    "description": "Welke agent profiles deze agent mag contacteren via send_message (null = allemaal).",
                },
                "max_iterations": {
                    "type": "integer",
                    "description": "Maximum iteraties per taak (1-100).",
                },
                "max_tokens_per_task": {
                    "type": "integer",
                    "description": "Maximum tokens per taak (1000-500000).",
                },
            },
            "required": ["action"],
        }
