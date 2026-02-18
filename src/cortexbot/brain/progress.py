"""Progress tracking voor de agent loop.

Detecteert wanneer de agent vastzit in een herhalend patroon
(bijv. steeds hetzelfde bestand overschrijven zonder vooruitgang).

Werkt op iteratie-niveau: alle tool calls binnen één LLM-respons tellen
als één beslissing. Een stall is wanneer dezelfde set signatures zich
herhaalt over meerdere iteraties.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass
class ProgressTracker:
    """Houdt tool call history bij en detecteert vastgelopen patronen.

    Tracked per *iteratie* welke unieke tool signatures er voorkomen.
    Als een signature in >= max_repeats opeenvolgende iteraties voorkomt,
    is de agent waarschijnlijk vastgelopen.

    Dit voorkomt false positives bij batches van parallelle tool calls
    (bijv. 7 memory stores in één iteratie = één beslissing, geen stall).
    """

    max_repeats: int = 5
    _iteration_signatures: list[set[str]] = field(default_factory=list)
    _current_batch: set[str] = field(default_factory=set)
    _raw_calls: list[tuple[str, dict]] = field(default_factory=list)

    # Error escalatie (Fix 1): diverse errors die stall-detectie mist
    _consecutive_errors: int = 0
    _escalation_count: int = 0  # Hard stop na 2 escalaties (review feedback)

    # Iteratie checkpoint (Fix 7): voorkom eindeloos itereren zonder user response
    _iterations_without_response: int = 0

    def record(self, tool_name: str, arguments: dict) -> None:
        """Registreer een tool call in de huidige iteratie-batch."""
        signature = self._make_signature(tool_name, arguments)
        self._current_batch.add(signature)
        self._raw_calls.append((tool_name, dict(arguments)))

    def end_iteration(self) -> None:
        """Markeer het einde van een iteratie. Sla de huidige batch op."""
        if self._current_batch:
            self._iteration_signatures.append(self._current_batch.copy())
            self._current_batch = set()

    def get_recent_calls(self, limit: int = 6) -> list[tuple[str, dict]]:
        """Geef de laatste N ruwe tool calls terug (naam + argumenten)."""
        return self._raw_calls[-limit:]

    def is_stalled(self) -> bool:
        """Check of de agent vastzit in een herhalend patroon.

        Kijkt of er een signature is die in de laatste `max_repeats`
        opeenvolgende iteraties voorkomt. Dat betekent dat de LLM
        over meerdere beurten heen steeds dezelfde actie herhaalt.
        """
        n = len(self._iteration_signatures)
        if n < self.max_repeats:
            return False

        # Neem de laatste max_repeats iteraties
        recent = self._iteration_signatures[-self.max_repeats:]

        # Zoek signatures die in ELKE recente iteratie voorkomen
        common = recent[0]
        for sigs in recent[1:]:
            common = common & sigs
            if not common:
                return False
        return bool(common)

    def _make_signature(self, tool_name: str, arguments: dict) -> str:
        """Maak een vergelijkbare signature van een tool call.

        Gebruikt de tool naam + discriminerende argumenten zodat dezelfde tool
        met hetzelfde doel als herhaling telt, maar verschillende acties niet.
        """
        # Primair: pad, commando of URL (filesystem/shell/web tools)
        target = (
            arguments.get("path")
            or arguments.get("url", "")[:80]
            or arguments.get("command", "")[:60]
        )
        if not target:
            # Secundair: query (web_search) of action + naam (CRUD tools)
            target = arguments.get("query", "")[:60]
        if not target:
            action = arguments.get("action", "")
            name = (
                arguments.get("name")
                or arguments.get("id")
                or arguments.get("subject", "")
            )
            if action:
                target = f"{action}:{name[:30]}" if name else action
            else:
                target = arguments.get("content", "")[:30]

        # Voeg discriminator toe zodat verschillende bewerkingen op
        # hetzelfde pad niet als herhaling tellen
        if tool_name == "read_file":
            # Verschillende secties van hetzelfde bestand zijn geen herhaling
            raw_offset = (
                arguments.get("offset")
                or arguments.get("start_line")
                or arguments.get("from_line")
            )
            offset = str(int(raw_offset)) if raw_offset is not None else ""
            raw_limit = arguments.get("limit")
            limit = str(int(raw_limit)) if raw_limit is not None else ""
            if offset or limit:
                return f"{tool_name}:{target}::{offset}:{limit}"

        if tool_name in ("grep_search", "glob_find"):
            discriminator = arguments.get("pattern", "")[:40] or arguments.get("glob", "")[:40]
            if discriminator:
                return f"{tool_name}:{target}::{discriminator}"

        if tool_name in ("edit_file", "write_file"):
            # Verschillende edits op hetzelfde bestand zijn geen herhaling
            discriminator = arguments.get("old_string", "")[:40] or arguments.get("content", "")[:40]
            if discriminator:
                return f"{tool_name}:{target}::{discriminator}"

        # Fallback: als target leeg is, hash alle argumenten als discriminator.
        # Dit voorkomt false positive stalls voor MCP tools en andere tools
        # met onbekende argument-structuren.
        if not target and arguments:
            args_str = str(sorted(arguments.items()))
            args_hash = hashlib.sha256(args_str.encode()).hexdigest()[:16]
            return f"{tool_name}::{args_hash}"

        return f"{tool_name}:{target}"

    # --- Error escalatie (Fix 1) ---

    def record_error(self) -> None:
        """Registreer een opeenvolgende tool error."""
        self._consecutive_errors += 1

    def record_success(self) -> None:
        """Reset error teller bij succesvolle tool call."""
        self._consecutive_errors = 0

    def should_escalate(self, threshold: int = 3) -> bool:
        """True als er >= threshold opeenvolgende errors zijn."""
        return self._consecutive_errors >= threshold

    def consume_escalation(self) -> bool:
        """Consumeer een escalatie en reset errors.

        Returns True als de agent mag doorgaan, False als het de harde
        limiet bereikt heeft (2 escalaties) en geforceerd moet stoppen.
        """
        self._consecutive_errors = 0
        self._escalation_count += 1
        return self._escalation_count < 2

    # --- Iteratie checkpoint (Fix 7) ---

    def record_iteration(self) -> None:
        """Tel een iteratie zonder user-facing response."""
        self._iterations_without_response += 1

    def reset_response_counter(self) -> None:
        """Reset na respond_to_user of final response."""
        self._iterations_without_response = 0

    def should_checkpoint(self, threshold: int = 10) -> bool:
        """True bij >= threshold iteraties zonder user response."""
        return self._iterations_without_response >= threshold

    def reset(self) -> None:
        self._iteration_signatures.clear()
        self._current_batch = set()
        self._raw_calls.clear()
        self._consecutive_errors = 0
        self._escalation_count = 0
        self._iterations_without_response = 0
