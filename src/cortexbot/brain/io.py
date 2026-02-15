"""IO module: TaskParser en OutputFormatter.

De CLIAdapter is verplaatst naar cortexbot.connections.cli.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from cortexbot.bus.events import OutboundMessage
from cortexbot.models.types import Task
from cortexbot.security.secrets import redact_text
from cortexbot.security.validation import sanitize_input

# Backwards compat alias
from cortexbot.connections.cli import CLIConnectionAdapter as CLIAdapter  # noqa: F401

# --- TaskParser ---

# Intent keywords mapping
_INTENT_MAP: dict[str, list[str]] = {
    "lezen": ["lees", "toon", "bekijk", "read", "show", "cat", "open", "inhoud"],
    "schrijven": ["schrijf", "maak", "create", "write", "save", "sla op", "bewaar"],
    "uitvoeren": ["voer uit", "run", "exec", "draai", "start", "execute"],
    "verwijderen": ["verwijder", "delete", "remove", "wis"],
    "analyseren": ["analyseer", "analyze", "debug", "onderzoek", "check"],
    "zoeken": ["zoek", "vind", "find", "search", "waar"],
    "uitleggen": ["leg uit", "explain", "wat is", "hoe werkt", "waarom"],
    "status": ["status", "info", "geheugen", "memory", "budget"],
}


class TaskParser:
    """Parst gebruikersinvoer naar een Task met intent detectie."""

    def parse(self, raw_input: str) -> Task:
        cleaned = sanitize_input(raw_input)
        intent = self._detect_intent(cleaned)

        return Task(
            id=__import__("uuid").uuid4().hex[:12],
            description=cleaned,
            intent=intent,
        )

    def _detect_intent(self, text: str) -> str:
        text_lower = text.lower()
        for intent, keywords in _INTENT_MAP.items():
            if any(kw in text_lower for kw in keywords):
                return intent
        return "algemeen"


# --- ThinkingIndicator ---

_SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

_THINKING_VERBS = [
    "Broeden", "Peinzen", "Malen", "Brouwen", "Kneden",
    "Puzzelen", "Mijmeren", "Spinnen", "Sudderen", "Weven",
    "Dromen", "Smeden", "Toveren", "Borrelen", "Ritselen",
    "Knoeien", "Knutselen", "Snuffelen", "Spitten", "Turen",
    "Bakken", "Bubbelen", "Fluisteren", "Gonzen", "Mixen",
    "Prutsen", "Rommelen", "Smelten", "Tikken", "Wroeten",
]


class ThinkingIndicator:
    """Async spinner die toont dat het systeem bezig is, met elapsed time en token count."""

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._label = ""
        self._start_time: float = 0.0
        self._tokens: int = 0

    def start(self, label: str = "denkt na") -> None:
        """Start de spinner (als die nog niet draait)."""
        if label in ("denkt na", "denkt na...", "Manifesting..."):
            import random
            label = random.choice(_THINKING_VERBS) + "..."
        self._label = label
        if self._task is None or self._task.done():
            import time
            if self._start_time == 0.0:
                self._start_time = time.monotonic()
            self._task = asyncio.create_task(self._animate())

    def stop(self) -> None:
        """Stop de spinner en wis de regel."""
        if self._task and not self._task.done():
            self._task.cancel()
            self._task = None
            print("\r\033[K", end="", flush=True)

    def reset(self) -> None:
        """Reset state voor een nieuwe taak."""
        self.stop()
        self._start_time = 0.0
        self._tokens = 0

    def add_tokens(self, count: int) -> None:
        """Voeg tokens toe aan de teller (voor live weergave)."""
        self._tokens += count

    @property
    def is_active(self) -> bool:
        return self._task is not None and not self._task.done()

    def _format_elapsed(self) -> str:
        import time
        elapsed = time.monotonic() - self._start_time
        if elapsed < 60:
            return f"{elapsed:.0f}s"
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)
        return f"{minutes}m {seconds}s"

    async def _animate(self) -> None:
        import random
        i = 0
        verb_timer = 0
        try:
            while True:
                frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
                elapsed = self._format_elapsed()
                stats = elapsed
                if self._tokens > 0:
                    stats += f" \033[2m|\033[0m \033[36m{self._tokens:,} tokens\033[0m"
                print(
                    f"\r  \033[35m{frame}\033[0m \033[1m{self._label}\033[0m"
                    f" \033[2m({stats})\033[0m\033[K",
                    end="", flush=True,
                )
                await asyncio.sleep(0.08)
                i += 1
                verb_timer += 1
                # Wissel woord elke ~3s (37 frames * 0.08s)
                if verb_timer >= 37 and self._label.endswith("..."):
                    self._label = random.choice(_THINKING_VERBS) + "..."
                    verb_timer = 0
        except asyncio.CancelledError:
            pass


# --- OutputFormatter ---


_MODULE_COLORS: dict[str, str] = {
    "Cortex": "bold cyan",
    "Amygdala": "bold red",
    "Hippocampus": "bold green",
    "Strategies": "bold magenta",
    "Router": "bold yellow",
    "LLM": "bold blue",
    "Tools": "bold white",
    "IO": "bold cyan",
    "Bus": "dim",
}


class OutputFormatter:
    """Formatteert output met Rich voor de CLI."""

    def __init__(self) -> None:
        self.console = Console()
        self._streamed = False
        self.debug_enabled = True
        self.thinking = ThinkingIndicator()

    def print_debug(self, module: str, message: str) -> None:
        """Print een debug regel met timestamp en module-kleur."""
        if not self.debug_enabled:
            return
        self.thinking.stop()
        ts = datetime.now().strftime("%H:%M:%S")
        color = _MODULE_COLORS.get(module, "dim")
        self.console.print(
            f"  [dim]{ts}[/dim] [{color}]{module:>12}[/{color}] [dim]{message}[/dim]"
        )

    def print_agent_context(
        self,
        agent_name: str,
        trust: str,
        permissions: str,
        model: str | None = None,
    ) -> None:
        """Toon een compacte agent-context header bij start van een taak."""
        self.thinking.stop()
        ts = datetime.now().strftime("%H:%M:%S")
        parts = [f"agent={agent_name}", f"trust={trust}", f"perm={permissions}"]
        if model:
            parts.append(f"model={model}")
        ctx = " | ".join(parts)
        self.console.print(f"  [dim]{ts}[/dim] [bold cyan]{'Agent':>12}[/bold cyan] [dim]{ctx}[/dim]")

    def start_thinking(self, label: str = "denkt na") -> None:
        self.thinking.start(label)

    def stop_thinking(self) -> None:
        self.thinking.stop()

    def print_token(self, token: str) -> None:
        """Print een streaming token direct naar de terminal."""
        self.thinking.stop()
        if not self._streamed:
            self.console.print()
            self._streamed = True
        print(token, end="", flush=True)

    def print_notification(self, message: OutboundMessage) -> None:
        """Toon een achtergrondnotificatie subtiel."""
        self.thinking.stop()
        label = message.notification_type.replace("_", " ").title()
        self.console.print(f"\n  [dim italic]{label}: {message.content}[/dim italic]")

    def format_response(self, message: OutboundMessage) -> None:
        """Toon het antwoord (of alleen metadata als er al gestreamd is)."""
        self.thinking.stop()
        if message.success and self._streamed:
            print()
        elif message.success:
            content = redact_text(message.content)
            self.console.print()
            self.console.print(Markdown(content))
        else:
            if self._streamed:
                print()
            content = redact_text(message.content)
            self.console.print()
            self.console.print(Panel(
                content,
                title="Fout",
                border_style="red",
            ))

        # Metadata footer
        meta = message.metadata
        if meta:
            parts = []
            if meta.get("strategy"):
                parts.append(f"strategie: {meta['strategy']}")
            if meta.get("tier"):
                parts.append(f"tier: {meta['tier']}")
            if meta.get("tokens"):
                parts.append(f"tokens: {meta['tokens']}")
            if meta.get("duration_ms"):
                dur_s = meta["duration_ms"] / 1000
                parts.append(f"tijd: {dur_s:.1f}s")
            if parts:
                footer = " | ".join(parts)
                self.console.print(
                    Text(f"  [{footer}]", style="dim"),
                )

        self._streamed = False
        self.thinking.reset()

    def format_status(self, data: dict[str, Any]) -> None:
        """Toon status informatie."""
        self.console.print(Panel(
            "\n".join(f"  {k}: {v}" for k, v in data.items()),
            title="Status",
            border_style="blue",
        ))

    def print_welcome(self) -> None:
        self.console.print()
        self.console.print(Panel(
            "[bold]CortexBot[/bold] v0.1.0\n"
            "Self-learning AI agent\n\n"
            "Commando's: [dim]exit, quit, status, memory, /reset, /settings, /debug, /sessions, /switch[/dim]\n"
            "Druk [bold]Esc[/bold] om een lopende taak te onderbreken",
            border_style="cyan",
        ))

    def print_goodbye(self) -> None:
        self.console.print("\n[dim]Tot ziens![/dim]\n")
