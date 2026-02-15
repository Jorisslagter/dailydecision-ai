"""CLI connection adapter -- REPL interface via prompt-toolkit."""

from __future__ import annotations

import asyncio
import select
import sys
import termios
import threading
import tty
import uuid
from typing import Any

from loguru import logger
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings

from cortexbot.bus.events import InboundMessage, OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.connections.base import ConnectionAdapter
from cortexbot.models.agents import AgentProfile, ConnectionConfig, TrustLevel
from cortexbot.models.types import ExecutionMode, Task


def _listen_for_escape(stop_event: threading.Event) -> bool:
    """Luister naar Escape keypress in cbreak terminal mode.

    Draait op een aparte thread via run_in_executor. Gebruikt cbreak mode
    zodat output processing (Rich, newlines) intact blijft.

    Returns True als Escape gedetecteerd is, False als gestopt via stop_event.
    """
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop_event.is_set():
            # Poll stdin met korte timeout zodat we stop_event kunnen checken
            ready, _, _ = select.select([fd], [], [], 0.1)
            if ready:
                ch = sys.stdin.read(1)
                if ch == "\x1b":  # Escape
                    return True
        return False
    except (OSError, ValueError):
        return False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


async def _select_choice(choices: list[str]) -> str:
    """Toon een interactief keuzemenu via gum choose (extern proces).

    Gum handelt zijn eigen TTY input af, dus geen conflict met prompt_toolkit.
    Valt terug op het eerste item als gum niet beschikbaar is.
    """
    import shutil
    import subprocess

    if not shutil.which("gum"):
        logger.warning("gum niet gevonden, selecteer eerste optie als fallback")
        return choices[0]

    def _run_gum() -> str:
        result = subprocess.run(
            ["gum", "choose", "--cursor.foreground=6", "--header=Kies een optie:"] + choices,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() if result.returncode == 0 else choices[0]

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _run_gum)


class CLIConnectionAdapter(ConnectionAdapter):
    """REPL adapter die prompt-toolkit gebruikt voor input en Rich voor output.

    De CLI adapter werkt anders dan externe adapters:
    - Draait een REPL loop in plaats van event-driven te luisteren
    - Haalt outbound berichten direct op (geen achtergrond listener)
    - Heeft altijd OWNER trust level
    """

    def __init__(
        self,
        config: ConnectionConfig,
        bus: MessageBus,
        agent_profile: AgentProfile,
    ) -> None:
        super().__init__(config, bus, agent_profile)
        self._mode: ExecutionMode = ExecutionMode.AUTO
        self._session = PromptSession(
            history=InMemoryHistory(),
            key_bindings=self._build_key_bindings(),
            bottom_toolbar=self._bottom_toolbar,
        )
        self._session_id: str = ""  # Wordt gezet in start() via SessionManager
        self._cortex: Any = None  # Wordt gezet vanuit cli.py
        self._formatter: Any = None  # OutputFormatter, gezet vanuit cli.py
        self._parser: Any = None  # TaskParser, gezet vanuit cli.py

    @property
    def mode(self) -> ExecutionMode:
        return self._mode

    def _build_key_bindings(self) -> KeyBindings:
        """Maak key bindings aan met Shift+Tab voor mode cycling."""
        bindings = KeyBindings()

        @bindings.add("s-tab")
        def _cycle_mode(event: Any) -> None:
            self._mode = self._mode.next()
            # Invalideer de prompt zodat de mode direct zichtbaar wordt
            event.app.invalidate()

        return bindings

    def _get_prompt(self) -> HTML:
        """Dynamische prompt met mode indicator."""
        mode_colors = {
            ExecutionMode.AUTO: "ansigreen",
            ExecutionMode.PLAN: "ansiyellow",
            ExecutionMode.CHAT: "ansicyan",
        }
        color = mode_colors[self._mode]
        return HTML(f"\n<b>cortex</b> <{color}>[{self._mode.value}]</{color}>> ")

    _MODE_TOOLBAR = {
        ExecutionMode.AUTO: ("ansigreen", "auto mode on"),
        ExecutionMode.PLAN: ("ansiyellow", "plan mode on"),
        ExecutionMode.CHAT: ("ansicyan", "chat mode on"),
    }

    def _bottom_toolbar(self) -> HTML:
        """Toon actieve mode onder de input balk."""
        color, label = self._MODE_TOOLBAR[self._mode]
        return HTML(
            f"  <{color}>{label}</{color}>"
            "  <style bg='' fg='ansigray'>shift+tab to cycle | esc to cancel</style>"
        )

    async def start(self) -> None:
        """Start de CLI REPL. Blokkeert tot de gebruiker stopt."""
        # Stabiele sessie-ID via SessionManager (hervat bij herstart)
        if self._cortex:
            self._session_id = await self._cortex.session_manager.get_or_create(
                source="cli", reply_to="", user_id="cli-user"
            )
        else:
            self._session_id = uuid.uuid4().hex[:12]
        logger.info("CLI adapter gestart (adapter_id={}, session={})", self.adapter_id, self._session_id)
        await self.run_repl()

    async def stop(self) -> None:
        """Stop de CLI adapter."""
        self.stop_outbound_listener()
        logger.info("CLI adapter gestopt")

    async def send_response(self, message: OutboundMessage) -> None:
        """Toon achtergrondnotificaties direct. Normale responses via de REPL loop."""
        if message.notification_type and self._formatter:
            self._formatter.print_notification(message)

    async def run_repl(self) -> None:
        """Draai de interactieve REPL loop."""
        if not self._formatter or not self._parser:
            logger.error("CLI adapter niet volledig geconfigureerd (formatter/parser mist)")
            return

        self._formatter.print_welcome()

        # Auto-bootstrap als identity nog niet bestaat
        if self._cortex and self._cortex._needs_bootstrap:
            self._formatter.console.print(
                "[dim]Eerste keer opgestart -- Cortex wordt geboren...[/dim]"
            )
            task = Task(
                id=uuid.uuid4().hex[:12],
                description="Stel jezelf voor. Je bent net geboren.",
                intent="algemeen",
            )
            message = InboundMessage(
                task=task,
                session_id=self._session_id,
                source=self.adapter_id,
            )
            await self._bus.publish_inbound(message)
            try:
                response = await self._wait_with_escape()
                self._formatter.format_response(response)
            except asyncio.TimeoutError:
                self._formatter.console.print("[red]Timeout tijdens bootstrap[/red]")

        while True:
            try:
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._session.prompt(
                        self._get_prompt,
                        bottom_toolbar=self._bottom_toolbar,
                    ),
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

            if user_input.lower() == "/reset":
                await self._handle_reset_command()
                continue

            if user_input.lower() == "/debug":
                self._formatter.debug_enabled = not self._formatter.debug_enabled
                state = "aan" if self._formatter.debug_enabled else "uit"
                self._formatter.console.print(f"[dim]Debug output: {state}[/dim]")
                continue

            if user_input.lower().startswith("/settings"):
                await self._handle_settings_command(user_input)
                continue

            if user_input.lower() == "/sessions":
                await self._handle_sessions_command()
                continue

            if user_input.lower().startswith("/switch"):
                await self._handle_switch_command(user_input)
                continue

            # Gewone taak
            task = self._parser.parse(user_input)
            task.context["mode"] = self._mode
            message = InboundMessage(
                task=task,
                session_id=self._session_id,
                source=self.adapter_id,
                agent_profile=self.agent_profile,
            )

            await self._bus.publish_inbound(message)

            # Wacht op antwoord met Escape-onderbreking
            try:
                response = await self._wait_with_escape()
                self._formatter.format_response(response)
            except asyncio.TimeoutError:
                self._formatter.console.print("[red]Timeout: geen antwoord ontvangen[/red]")

    async def _wait_with_escape(self) -> OutboundMessage:
        """Wacht op het outbound antwoord, maar luister tegelijk naar Escape.

        Als de gebruiker Escape indrukt, wordt de huidige taak geannuleerd
        via cortex.request_cancel(). De verwerking stopt dan bij de
        eerstvolgende check in de agent loop.

        Achtergrondnotificaties (notification_type != "") worden subtiel
        gerenderd en daarna wordt er doorgewacht op het echte antwoord.
        """
        loop = asyncio.get_event_loop()
        stop_event = threading.Event()

        async def _escape_listener() -> None:
            escaped = await loop.run_in_executor(
                None, _listen_for_escape, stop_event
            )
            if escaped and self._cortex:
                self._cortex.request_cancel()
                self._thinking_stop()
                self._formatter.console.print(
                    "\n  [yellow]Onderbroken (Esc)[/yellow]"
                )

        escape_task = asyncio.create_task(_escape_listener())

        try:
            while True:
                response = await self._bus.get_outbound(
                    timeout=300, adapter_id=self.adapter_id
                )
                # Achtergrondnotificaties subtiel tonen en doorwachten
                if response.notification_type:
                    self._formatter.print_notification(response)
                    continue

                # ask_user met choices: interactief keuzemenu
                choices = response.metadata.get("choices")
                if response.metadata.get("ask_user") and response.correlation_id and choices:
                    # Pauzeer escape listener zodat stdin vrij is voor het keuzemenu
                    stop_event.set()
                    escape_task.cancel()
                    await asyncio.sleep(0.05)

                    self._thinking_stop()
                    self._formatter.console.print()
                    self._formatter.console.print(response.content)
                    self._formatter.console.print()
                    try:
                        selected = await _select_choice(choices)
                        # Edit instructions: vraag om vrije tekst
                        if selected.lower() == "edit instructions":
                            self._formatter.console.print()
                            edit_input = await asyncio.get_event_loop().run_in_executor(
                                None,
                                lambda: self._session.prompt(
                                    HTML("<b>feedback&gt;</b> "),
                                ),
                            )
                            selected = edit_input.strip() if edit_input.strip() else selected
                        # Stuur keuze als reply terug
                        reply_task = Task(
                            id=uuid.uuid4().hex[:12],
                            description=selected,
                            intent="reply",
                        )
                        reply_msg = InboundMessage(
                            task=reply_task,
                            session_id=self._session_id,
                            source=self.adapter_id,
                            agent_profile=self.agent_profile,
                            correlation_id=response.correlation_id,
                        )
                        await self._bus.publish_inbound(reply_msg)
                    except Exception as e:
                        logger.warning("Choice selector mislukt: {}", e)

                    # Herstart escape listener voor de rest van de wachtperiode
                    stop_event = threading.Event()

                    async def _restart_escape() -> None:
                        escaped = await loop.run_in_executor(
                            None, _listen_for_escape, stop_event
                        )
                        if escaped and self._cortex:
                            self._cortex.request_cancel()
                            self._thinking_stop()
                            self._formatter.console.print(
                                "\n  [yellow]Onderbroken (Esc)[/yellow]"
                            )

                    escape_task = asyncio.create_task(_restart_escape())
                    continue

                return response
        finally:
            # Stop de escape listener thread
            stop_event.set()
            escape_task.cancel()
            # Wacht kort zodat terminal settings hersteld worden
            await asyncio.sleep(0.05)

    def _thinking_stop(self) -> None:
        """Helper om thinking indicator te stoppen."""
        if self._formatter:
            self._formatter.stop_thinking()

    async def _handle_status_command(self) -> None:
        self._formatter.console.print(
            "[dim]Status niet beschikbaar (gebruik cortex status)[/dim]"
        )

    async def _handle_memory_command(self) -> None:
        self._formatter.console.print(
            "[dim]Memory niet beschikbaar (gebruik cortex memory)[/dim]"
        )

    async def _handle_reset_command(self) -> None:
        """Wis alle state en laat Cortex opnieuw 'uitkomen'."""
        if not self._cortex:
            self._formatter.console.print("[red]Reset niet beschikbaar[/red]")
            return

        from rich.panel import Panel

        await self._cortex.reset()
        self._formatter.console.print(
            Panel(
                "Alle herinneringen en identiteit gewist.\n"
                "Cortex wordt opnieuw geboren...",
                title="Reset",
                border_style="yellow",
            )
        )

        task = Task(
            id=uuid.uuid4().hex[:12],
            description="Stel jezelf voor. Je bent net geboren.",
            intent="algemeen",
        )
        message = InboundMessage(
            task=task,
            session_id=self._session_id,
            source=self.adapter_id,
        )
        await self._bus.publish_inbound(message)

        try:
            response = await self._wait_with_escape()
            self._formatter.format_response(response)
        except asyncio.TimeoutError:
            self._formatter.console.print("[red]Timeout tijdens bootstrap[/red]")

    async def _handle_sessions_command(self) -> None:
        """Toon overzicht van actieve sessies."""
        if not self._cortex:
            self._formatter.console.print("[red]Sessies niet beschikbaar[/red]")
            return

        sessions = await self._cortex.session_manager.list_sessions(limit=10)
        if not sessions:
            self._formatter.console.print("[dim]Geen sessies gevonden[/dim]")
            return

        from rich.table import Table
        table = Table(title="Sessies", border_style="blue")
        table.add_column("ID", style="cyan")
        table.add_column("Source")
        table.add_column("Berichten", justify="right")
        table.add_column("Laatste activiteit")
        table.add_column("")

        for s in sessions:
            marker = " [bold green]<< huidig[/bold green]" if s["id"] == self._session_id else ""
            table.add_row(
                s["id"],
                s.get("source", "?"),
                str(s.get("message_count", 0)),
                s.get("last_active", "?"),
                marker,
            )

        self._formatter.console.print()
        self._formatter.console.print(table)

    async def _handle_switch_command(self, raw: str) -> None:
        """Wissel naar een andere sessie. Syntax: /switch <session_id>"""
        parts = raw.strip().split()
        if len(parts) < 2:
            self._formatter.console.print("[dim]Gebruik: /switch <session_id>[/dim]")
            return

        target_id = parts[1]
        if not self._cortex:
            self._formatter.console.print("[red]Switch niet beschikbaar[/red]")
            return

        session = await self._cortex.session_manager.get_session(target_id)
        if not session:
            self._formatter.console.print(f"[red]Sessie '{target_id}' niet gevonden[/red]")
            return

        self._session_id = target_id
        self._formatter.console.print(
            f"[green]Gewisseld naar sessie {target_id} "
            f"(source={session.get('source', '?')}, "
            f"berichten={session.get('message_count', 0)})[/green]"
        )

    async def _handle_settings_command(self, raw: str) -> None:
        """Verwerk /settings commando's. Syntax: /settings set <key> <value>"""
        parts = raw.strip().split()
        if len(parts) == 1:
            if hasattr(self, "_settings") and self._settings:
                self._formatter.console.print()
                self._formatter.console.print("  [bold]Huidige instellingen:[/bold]")
                self._formatter.console.print(
                    f"    streaming: {'aan' if self._settings.streaming else 'uit'}"
                )
                self._formatter.console.print()
            return

        if len(parts) >= 4 and parts[1] == "set":
            key = parts[2].lower()
            value = parts[3].lower()

            if key == "streaming":
                if value in ("on", "aan", "true", "1"):
                    self._settings.streaming = True
                    if self._cortex:
                        self._cortex.on_token = self._formatter.print_token
                    self._formatter.console.print("[green]Streaming aangezet[/green]")
                elif value in ("off", "uit", "false", "0"):
                    self._settings.streaming = False
                    if self._cortex:
                        self._cortex.on_token = None
                    self._formatter.console.print("[yellow]Streaming uitgezet[/yellow]")
                else:
                    self._formatter.console.print(
                        f"[red]Ongeldige waarde: {value} (gebruik on/off)[/red]"
                    )
            else:
                self._formatter.console.print(f"[red]Onbekende setting: {key}[/red]")
        else:
            self._formatter.console.print(
                "[dim]Gebruik: /settings set streaming on|off[/dim]"
            )
