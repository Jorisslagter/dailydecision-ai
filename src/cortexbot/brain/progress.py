"""Progress tracking voor de agent loop.

Detecteert wanneer de agent vastzit in een herhalend patroon
(bijv. steeds hetzelfde bestand overschrijven zonder vooruitgang).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ProgressTracker:
    """Houdt tool call history bij en detecteert vastgelopen patronen.

    Tracked per iteratie welke tool calls er gedaan worden. Als dezelfde
    tool met dezelfde target (bijv. hetzelfde bestandspad) te vaak
    aangeroepen wordt, signaleert het een stall.
    """

    max_repeats: int = 5
    window_size: int = 10
    _call_history: list[str] = field(default_factory=list)
    _raw_calls: list[tuple[str, dict]] = field(default_factory=list)

    def record(self, tool_name: str, arguments: dict) -> None:
        """Registreer een tool call."""
        signature = self._make_signature(tool_name, arguments)
        self._call_history.append(signature)
        self._raw_calls.append((tool_name, dict(arguments)))

    def get_recent_calls(self, limit: int = 6) -> list[tuple[str, dict]]:
        """Geef de laatste N ruwe tool calls terug (naam + argumenten)."""
        return self._raw_calls[-limit:]

    def is_stalled(self) -> bool:
        """Check of de agent vastzit in een herhalend patroon.

        Sliding window: kijk naar de laatste `window_size` calls en tel
        hoe vaak elke signature voorkomt. Als een signature >= max_repeats
        keer voorkomt, is de agent waarschijnlijk vastgelopen.

        Vangt zowel A-A-A (directe herhaling) als A-B-A-B-A (afwisselend
        patroon) omdat beide dezelfde signature meermaals bevatten.
        """
        if len(self._call_history) < self.max_repeats:
            return False

        window = self._call_history[-self.window_size:]
        counts: dict[str, int] = {}
        for sig in window:
            counts[sig] = counts.get(sig, 0) + 1
            if counts[sig] >= self.max_repeats:
                return True
        return False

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
            target = f"{action}:{name[:30]}" if action else arguments.get("content", "")[:30]

        # Voeg discriminator toe zodat verschillende bewerkingen op
        # hetzelfde pad niet als herhaling tellen
        if tool_name in ("grep_search", "glob_find"):
            discriminator = arguments.get("pattern", "")[:40] or arguments.get("glob", "")[:40]
            if discriminator:
                return f"{tool_name}:{target}::{discriminator}"

        if tool_name in ("edit_file", "write_file"):
            # Verschillende edits op hetzelfde bestand zijn geen herhaling
            discriminator = arguments.get("old_string", "")[:40] or arguments.get("content", "")[:40]
            if discriminator:
                return f"{tool_name}:{target}::{discriminator}"

        return f"{tool_name}:{target}"

    def reset(self) -> None:
        self._call_history.clear()
        self._raw_calls.clear()
