"""IO module: TaskParser, OutputFormatter en CLIAdapter."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from cortexbot.bus.events import InboundMessage, OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.models.types import Task
from cortexbot.security.secrets import redact_text
from cortexbot.security.validation import sanitize_input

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
            id=uuid.uuid4().hex[:12],
            description=cleaned,
            intent=intent,
        )

    def _detect_intent(self, text: str) -> str:
        text_lower = text.lower()
        for intent, keywords in _INTENT_MAP.items():
            if any(kw in text_lower for kw in keywords):
                return intent
        return "algemeen"


# --- OutputFormatter ---


class OutputFormatter:
    """Formatteert output met Rich voor de CLI."""

    def __init__(self) -> None:
        self.console = Console()

    def format_response(self, message: OutboundMessage) -> None:
        """Toon een geformateerd antwoord."""
        # Redact voor de zekerheid
        content = redact_text(message.content)

        if message.success:
            self.console.print()
            self.console.print(Markdown(content))
        else:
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
            "Commando's: [dim]exit, quit, status, memory[/dim]",
            border_style="cyan",
        ))

    def print_goodbye(self) -> None:
        self.console.print("\n[dim]Tot ziens![/dim]\n")


# --- CLIAdapter ---


class CLIAdapter:
    """REPL adapter die prompt-toolkit gebruikt voor input en Rich voor output."""

    def __init__(self, bus: MessageBus) -> None:
        self._bus = bus
        self._parser = TaskParser()
        self._formatter = OutputFormatter()
        self._session = PromptSession(history=InMemoryHistory())
        self._session_id = uuid.uuid4().hex[:12]

    @property
    def formatter(self) -> OutputFormatter:
        return self._formatter

    @property
    def parser(self) -> TaskParser:
        return self._parser

    async def run_repl(self) -> None:
        """Draai de interactieve REPL loop."""
        self._formatter.print_welcome()

        while True:
            try:
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._session.prompt("\ncortex> "),
                )
            except (EOFError, KeyboardInterrupt):
                self._formatter.print_goodbye()
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # Speciale commando's
            if user_input.lower() in ("exit", "quit", "q"):
                self._formatter.print_goodbye()
                break

            if user_input.lower() == "status":
                await self._handle_status_command()
                continue

            if user_input.lower() == "memory":
                await self._handle_memory_command()
                continue

            # Gewone taak
            task = self._parser.parse(user_input)
            message = InboundMessage(task=task, session_id=self._session_id)

            await self._bus.publish_inbound(message)

            # Wacht op antwoord
            try:
                response = await self._bus.get_outbound(timeout=300)
                self._formatter.format_response(response)
            except asyncio.TimeoutError:
                self._formatter.console.print("[red]Timeout: geen antwoord ontvangen[/red]")

    async def _handle_status_command(self) -> None:
        """Placeholder -- wordt gevuld door Cortex."""
        self._formatter.console.print("[dim]Status niet beschikbaar (gebruik cortex status)[/dim]")

    async def _handle_memory_command(self) -> None:
        """Placeholder -- wordt gevuld door Cortex."""
        self._formatter.console.print("[dim]Memory niet beschikbaar (gebruik cortex memory)[/dim]")
