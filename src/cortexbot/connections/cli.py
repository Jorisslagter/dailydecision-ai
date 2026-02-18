"""CLI connection adapter -- REPL interface via prompt-toolkit."""

from __future__ import annotations

import asyncio
import os
import select
import sys
import termios
import threading
import time
import tty
import uuid
from pathlib import Path
from typing import Any, Callable

from loguru import logger
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style

from cortexbot.bus.events import InboundMessage, OutboundMessage
from cortexbot.bus.queue import MessageBus
from cortexbot.connections.base import ConnectionAdapter
from cortexbot.models.agents import AgentProfile, ConnectionConfig, TrustLevel
from cortexbot.models.types import Attachment, ExecutionMode, Task

# Donkere toolbar stijl met border
_TOOLBAR_STYLE = Style.from_dict({
    "bottom-toolbar": "noreverse bg:default #666666",
    "bottom-toolbar.text": "noreverse bg:default #666666",
})


def _listen_for_escape(stop_event: threading.Event, on_level: Callable[[int], None] | None = None) -> int:
    """Luister naar Escape keypresses in cbreak terminal mode met multi-press detectie.

    Gradaties:
    - 1x Escape → STREAM stop (level 1)
    - 2x Escape binnen 1.5s → GRACEFUL stop (level 2)
    - 3x Escape binnen 3.0s → HARD stop (level 3)

    on_level wordt aangeroepen bij elke level-verhoging.
    Returns het bereikte cancel level (0 als gestopt via stop_event).
    """
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        press_times: list[float] = []
        level = 0

        while not stop_event.is_set():
            ready, _, _ = select.select([fd], [], [], 0.1)
            if ready:
                ch = os.read(fd, 1)
                if ch == b"\x1b":
                    # Check of dit een escape sequence is (arrow key etc.)
                    seq_ready, _, _ = select.select([fd], [], [], 0.05)
                    if seq_ready:
                        seq = os.read(fd, 1)
                        if seq == b"[":
                            os.read(fd, 1)
                        continue

                    # Bare Escape
                    now = time.monotonic()
                    press_times.append(now)

                    # Bepaal level op basis van recente presses
                    recent = [t for t in press_times if now - t <= 3.0]
                    press_times = recent  # Prune oude presses

                    if len(recent) >= 3:
                        new_level = 3
                    elif len(recent) >= 2 and (now - recent[-2]) <= 1.5:
                        new_level = 2
                    else:
                        new_level = 1

                    if new_level > level:
                        level = new_level
                        if on_level:
                            on_level(level)

                    # Bij HARD: stop direct
                    if level >= 3:
                        return level

                    # Bij eerste press: wacht even voor mogelijke dubbel/drievoudig
                    if level == 1:
                        # Wacht max 1.5s op meer presses
                        deadline = now + 1.5
                        while time.monotonic() < deadline and not stop_event.is_set():
                            sub_ready, _, _ = select.select([fd], [], [], 0.1)
                            if sub_ready:
                                ch2 = os.read(fd, 1)
                                if ch2 == b"\x1b":
                                    seq_ready2, _, _ = select.select([fd], [], [], 0.05)
                                    if seq_ready2:
                                        seq2 = os.read(fd, 1)
                                        if seq2 == b"[":
                                            os.read(fd, 1)
                                        continue
                                    now2 = time.monotonic()
                                    press_times.append(now2)
                                    recent2 = [t for t in press_times if now2 - t <= 3.0]
                                    press_times = recent2
                                    if len(recent2) >= 3:
                                        level = 3
                                        if on_level:
                                            on_level(level)
                                        return level
                                    elif len(recent2) >= 2:
                                        level = 2
                                        if on_level:
                                            on_level(level)
                                        return level
                        return level

        return 0
    except (OSError, ValueError):
        return 0
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


class ChoiceSelector:
    """Interactieve keuze-UI met pijltoetsen en directe nummerselectie.

    Rendert choices inline met ANSI escape codes. Scheidt logica (state)
    van IO (rendering) voor testbaarheid.
    """

    # ANSI codes
    _BOLD = "\033[1m"
    _DIM = "\033[2m"
    _BLUE = "\033[34;1m"
    _RESET = "\033[0m"
    _CLEAR_LINE = "\033[2K"
    _CURSOR_UP = "\033[A"
    _HIDE_CURSOR = "\033[?25l"
    _SHOW_CURSOR = "\033[?25h"

    def __init__(self, choices: list[str]) -> None:
        self._choices = choices
        self._selected = 0
        self._num_lines = len(choices)
        self._cancelled = False

    @property
    def selected_index(self) -> int:
        return self._selected

    def handle_key(self, key: str) -> str | None:
        """Verwerk een toetsaanslag. Returns 'confirm', 'cancel', of None (doorluisteren).

        Dit is de pure logica, zonder IO. Testbaar met mock inputs.
        """
        if key == "up":
            self._selected = (self._selected - 1) % self._num_lines
        elif key == "down":
            self._selected = (self._selected + 1) % self._num_lines
        elif key == "enter":
            return "confirm"
        elif key == "escape":
            self._cancelled = True
            return "cancel"
        elif key in ("1", "2", "3", "4", "5"):
            idx = int(key) - 1
            if idx < self._num_lines:
                self._selected = idx
                return "confirm"
        return None

    def render(self) -> str:
        """Render de huidige state als string (voor de terminal)."""
        lines: list[str] = []
        for i, choice in enumerate(self._choices):
            num = f" {i + 1}. "
            if i == self._selected:
                lines.append(f"  {self._BLUE}>{num}{choice}{self._RESET}")
            else:
                lines.append(f"  {self._DIM} {num}{choice}{self._RESET}")
        lines.append(f"\n  {self._DIM}pijltoetsen/nummers om te kiezen, enter om te bevestigen{self._RESET}")
        return "\n".join(lines)

    def _draw(self) -> None:
        """Teken de choices naar stdout."""
        sys.stdout.write(self.render())
        sys.stdout.flush()

    def _clear(self) -> None:
        """Wis de getekende regels (num_lines + 2 voor hint + lege regel)."""
        total_lines = self._num_lines + 2
        for _ in range(total_lines):
            sys.stdout.write(f"{self._CURSOR_UP}{self._CLEAR_LINE}\r")
        sys.stdout.flush()

    def _redraw(self) -> None:
        """Wis en herteken."""
        self._clear()
        self._draw()

    def _read_key(self, fd: int) -> str:
        """Lees een toets in cbreak mode en vertaal naar een actie-string.

        Gebruikt os.read() i.p.v. sys.stdin.read() om Python's interne
        buffering te vermijden. sys.stdin.read(1) kan meerdere bytes van
        de fd lezen en intern bufferen, waardoor select() op de fd geen
        data meer ziet en escape sequences als bare Escape geïnterpreteerd worden.
        """
        ch = os.read(fd, 1)
        if ch == b"\x1b":
            # Escape sequence: check of het een arrow key is
            ready, _, _ = select.select([fd], [], [], 0.05)
            if ready:
                seq = os.read(fd, 1)
                if seq == b"[":
                    code = os.read(fd, 1)
                    if code == b"A":
                        return "up"
                    elif code == b"B":
                        return "down"
                # Geen bekende sequence, behandel als escape
            return "escape"
        elif ch in (b"\r", b"\n"):
            return "enter"
        elif ch in (b"1", b"2", b"3", b"4", b"5"):
            return ch.decode()
        return ""

    def run_sync(self) -> int:
        """Draai de interactieve selector (blocking). Returns gekozen index, of -1 bij cancel."""
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            # Zet cbreak EERST zodat input niet gebufferd wordt
            tty.setcbreak(fd)
            # Flush kernel input buffer (inclusief escape listener restanten)
            termios.tcflush(fd, termios.TCIFLUSH)
            # Drain eventuele resterende bytes in fd
            while select.select([fd], [], [], 0)[0]:
                os.read(fd, 1024)

            sys.stdout.write(self._HIDE_CURSOR)
            sys.stdout.flush()
            self._draw()

            while True:
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    continue
                key = self._read_key(fd)
                if not key:
                    continue
                action = self.handle_key(key)
                if action in ("confirm", "cancel"):
                    self._clear()
                    break
                self._redraw()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            sys.stdout.write(self._SHOW_CURSOR)
            sys.stdout.flush()

        return -1 if self._cancelled else self._selected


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
            style=_TOOLBAR_STYLE,
            multiline=True,
        )
        self._session_id: str = ""  # Wordt gezet in start() via SessionManager
        self._force_new_session: bool = False
        self._cortex: Any = None  # Wordt gezet vanuit cli.py
        self._formatter: Any = None  # ServeFormatter, gezet vanuit cli.py
        self._parser: Any = None  # TaskParser, gezet vanuit cli.py

    @property
    def mode(self) -> ExecutionMode:
        return self._mode

    def _build_key_bindings(self) -> KeyBindings:
        """Maak key bindings aan.

        - Shift+Tab: cycle execution mode
        - Enter: submit bericht
        - Alt+Enter / Escape+Enter: newline invoegen
        """
        bindings = KeyBindings()

        @bindings.add("s-tab")
        def _cycle_mode(event: Any) -> None:
            self._mode = self._mode.next()
            event.app.invalidate()

        @bindings.add("enter")
        def _submit(event: Any) -> None:
            """Enter submit het bericht."""
            buf = event.current_buffer
            if buf.text.strip():
                buf.validate_and_handle()

        @bindings.add("escape", "enter")
        def _alt_enter_newline(event: Any) -> None:
            """Alt+Enter / Escape+Enter voegt een newline toe (fallback)."""
            event.current_buffer.insert_text("\n")

        return bindings

    def _get_prompt(self) -> list[tuple[str, str]]:
        """Prompt zonder border — de ╭─ header geeft al visuele scheiding."""
        parts: list[tuple[str, str]] = []
        # Spinner boven de prompt (als actief)
        if self._formatter and self._formatter.thinking.is_active:
            parts.extend(self._formatter.thinking.get_toolbar_fragments())
            parts.append(("", "\n"))
        parts.append(("#666666", " ❯ "))
        return parts

    _MODE_TOOLBAR = {
        ExecutionMode.AUTO: ("ansigreen", "auto mode on"),
        ExecutionMode.PLAN: ("ansiyellow", "plan mode on"),
        ExecutionMode.CHAT: ("ansicyan", "chat mode on"),
    }

    _MODE_TOOLBAR_COLORS = {
        ExecutionMode.AUTO: "ansigreen",
        ExecutionMode.PLAN: "ansiyellow",
        ExecutionMode.CHAT: "ansicyan",
    }

    def _bottom_toolbar(self) -> list[tuple[str, str]]:
        """Toon mode en shortcuts onder het input veld."""
        color, label = self._MODE_TOOLBAR[self._mode]
        pt_color = self._MODE_TOOLBAR_COLORS[self._mode]
        return [
            (f"bold {pt_color}", f"  {label}"),
            ("#666666", "  shift+tab to cycle | shift+enter for newline | esc to cancel"),
        ]

    async def start(self) -> None:
        """Start de CLI REPL. Blokkeert tot de gebruiker stopt."""
        # Stabiele sessie-ID via SessionManager (hervat bij herstart)
        if self._force_new_session:
            self._session_id = uuid.uuid4().hex[:8]
            logger.info("Nieuwe sessie geforceerd: {}", self._session_id)
        elif self._cortex:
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

            # Gewone taak -- detecteer bestandspaden als bijlagen
            cleaned_input, file_attachments = self._extract_file_attachments(user_input)
            task = self._parser.parse(cleaned_input or user_input)
            task.attachments.extend(file_attachments)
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

    async def _stop_escape_listener(
        self,
        stop_event: threading.Event,
        escape_task: asyncio.Task,
    ) -> None:
        """Stop de escape listener thread en wacht tot terminal settings hersteld zijn.

        Dit voorkomt een race condition waarbij de escape listener thread
        de terminal settings herstelt NADAT de ChoiceSelector cbreak mode heeft gezet.
        """
        stop_event.set()
        # Wacht tot de escape listener thread echt klaar is (incl. terminal restore).
        # Thread's select timeout is 0.1s, dus 1.0s is ruim voldoende.
        try:
            await asyncio.wait_for(asyncio.shield(escape_task), timeout=1.0)
        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
            pass
        # Extra wachttijd zodat terminal settings volledig hersteld zijn
        await asyncio.sleep(0.05)

    def _start_escape_listener(self) -> tuple[threading.Event, asyncio.Task]:
        """Start een nieuwe escape listener met multi-press detectie. Returns (stop_event, task)."""
        stop_event = threading.Event()
        loop = asyncio.get_event_loop()

        _LEVEL_LABELS = {
            1: "\n  [yellow]Stream gestopt (Esc)[/yellow]",
            2: "\n  [yellow bold]Afronden... (2x Esc)[/yellow bold]",
            3: "\n  [red bold]Afgebroken (3x Esc)[/red bold]",
        }

        def _on_level(level: int) -> None:
            """Callback vanuit escape thread bij elke level-verhoging."""
            if self._cortex:
                self._cortex.request_cancel(level)

        async def _listener() -> None:
            level = await loop.run_in_executor(
                None, _listen_for_escape, stop_event, _on_level
            )
            if level > 0:
                self._thinking_stop()
                self._formatter.console.print(
                    _LEVEL_LABELS.get(level, f"\n  [yellow]Onderbroken (level {level})[/yellow]")
                )

        return stop_event, asyncio.create_task(_listener())

    async def _wait_with_escape(self) -> OutboundMessage:
        """Wacht op het outbound antwoord, maar luister tegelijk naar Escape.

        Als de gebruiker Escape indrukt, wordt de huidige taak geannuleerd
        via cortex.request_cancel(). De verwerking stopt dan bij de
        eerstvolgende check in de agent loop.

        Achtergrondnotificaties (notification_type != "") worden subtiel
        gerenderd en daarna wordt er doorgewacht op het echte antwoord.
        """
        stop_event, escape_task = self._start_escape_listener()

        try:
            while True:
                response = await self._bus.get_outbound(
                    timeout=300, adapter_id=self.adapter_id
                )
                # Achtergrondnotificaties subtiel tonen en doorwachten
                if response.notification_type:
                    self._formatter.print_notification(response)
                    continue

                # Budget choices: interactieve keuze-UI
                budget_choices = response.metadata.get("budget_choices")
                if budget_choices:
                    # Stop escape listener en wacht tot terminal hersteld is
                    await self._stop_escape_listener(stop_event, escape_task)

                    self._thinking_stop()
                    # Toon de budget info tekst
                    self._formatter.format_response(response)
                    self._formatter.console.print()

                    # Draai de interactieve selector
                    selector = ChoiceSelector(budget_choices)
                    selected_idx = await asyncio.get_event_loop().run_in_executor(
                        None, selector.run_sync
                    )

                    if selected_idx == -1:
                        # Escape gedrukt: gebruik "1" als default (laagste budget)
                        choice_input = "1"
                    elif selected_idx == 4:
                        # Keuze 5 (vrije tekst): vraag om input
                        user_text = await asyncio.get_event_loop().run_in_executor(
                            None,
                            lambda: self._session.prompt(
                                HTML("<b>instructie&gt;</b> "),
                            ),
                        )
                        choice_input = f"vrije_tekst:{user_text.strip()}" if user_text.strip() else "1"
                    else:
                        # Stuur het nummer als input (1-indexed)
                        choice_input = str(selected_idx + 1)

                    # Toon bevestiging
                    if selected_idx >= 0:
                        chosen_label = budget_choices[selected_idx].split(" -- ")[0]
                        self._formatter.console.print(
                            f"  [dim]Gekozen: {chosen_label}[/dim]"
                        )

                    # Stuur keuze als gewone user input
                    reply_task = Task(
                        id=uuid.uuid4().hex[:12],
                        description=choice_input,
                        intent="budget_response",
                    )
                    reply_msg = InboundMessage(
                        task=reply_task,
                        session_id=self._session_id,
                        source=self.adapter_id,
                        agent_profile=self.agent_profile,
                    )
                    await self._bus.publish_inbound(reply_msg)

                    # Herstart escape listener
                    stop_event, escape_task = self._start_escape_listener()
                    continue

                # ask_user: interactieve input (met of zonder choices)
                choices = response.metadata.get("choices")
                if response.metadata.get("ask_user") and response.correlation_id and not choices:
                    # Vrije tekst vraag: toon prompt en wacht op input
                    await self._stop_escape_listener(stop_event, escape_task)

                    self._thinking_stop()
                    self._formatter.console.print()
                    self._formatter.console.print(response.content)
                    self._formatter.console.print()
                    try:
                        user_input = await asyncio.get_event_loop().run_in_executor(
                            None,
                            lambda: self._session.prompt(
                                HTML("<b>antwoord&gt;</b> "),
                            ),
                        )
                        answer = user_input.strip() if user_input.strip() else "Geen antwoord."

                        reply_task = Task(
                            id=uuid.uuid4().hex[:12],
                            description=answer,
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
                        logger.warning("Ask user vrije tekst mislukt: {}", e)

                    stop_event, escape_task = self._start_escape_listener()
                    continue

                if response.metadata.get("ask_user") and response.correlation_id and choices:
                    logger.debug("ask_user met choices ontvangen: {}", choices)
                    # Stop escape listener en wacht tot terminal hersteld is
                    await self._stop_escape_listener(stop_event, escape_task)
                    # Laat terminal state settlen na escape listener cleanup
                    await asyncio.sleep(0.05)

                    self._thinking_stop()
                    self._formatter.console.print()
                    self._formatter.console.print(response.content)
                    self._formatter.console.print()
                    sys.stdout.flush()
                    try:
                        # Gebruik ChoiceSelector (zelfde als budget choices)
                        selector = ChoiceSelector(choices)
                        selected_idx = await asyncio.get_event_loop().run_in_executor(
                            None, selector.run_sync
                        )

                        if selected_idx == -1:
                            # Escape gedrukt: stuur "Stoppen" als reply
                            selected = "Stoppen"
                        else:
                            selected = choices[selected_idx]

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

                        # Toon bevestiging
                        self._formatter.console.print(
                            f"  [dim]Gekozen: {selected}[/dim]"
                        )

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
                    stop_event, escape_task = self._start_escape_listener()
                    continue

                return response
        finally:
            # Stop de escape listener thread
            await self._stop_escape_listener(stop_event, escape_task)

    # Toegestane extensies voor CLI file attachments (veiligheidsfilter)
    _ALLOWED_EXTENSIONS = {
        # Afbeeldingen
        ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg", ".heic",
        # Documenten
        ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".pptx", ".csv", ".txt", ".md",
        # Audio/Video
        ".mp3", ".wav", ".ogg", ".mp4", ".mov", ".avi", ".webm",
    }
    _MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB

    # Regex: absoluut pad, relatief pad, of ~/pad
    # Ondersteunt: quoted paden, backslash-escaped spaties, en gewone paden
    _FILE_PATH_RE = __import__("re").compile(
        r"""(?:^|\s)"""
        r"""(?:"""
        # Quoted pad (single of double quotes) -- mag spaties bevatten
        r"""(['"])((?:/[^\n'"]+?))\1"""
        r"""|"""
        # Backslash-escaped pad -- /pad/naar/bestand\ met\ spaties.png
        r"""((?:/(?:[\w.\-]+|\\[ ])+)+)"""
        r"""|"""
        # Unquoted pad -- geen spaties
        r"""((?:/[\w.\-]+)+|\.\.?/[\w.\-/]+|~/[\w.\-/]+)"""
        r""")""",
    )

    @staticmethod
    def _extract_file_attachments(text: str) -> tuple[str, list[Attachment]]:
        """Detecteer bestandspaden in CLI input, lees ze in, en maak Attachments.

        Returns:
            (cleaned_text, attachments): tekst zonder paden + lijst Attachments
        """
        import base64
        import mimetypes

        attachments: list[Attachment] = []
        paths_found: list[str] = []

        for match in CLIConnectionAdapter._FILE_PATH_RE.finditer(text):
            # Quoted (group 2), backslash-escaped (group 3), of unquoted (group 4)
            raw_path = match.group(2) or match.group(3) or match.group(4)
            if not raw_path:
                continue
            # raw_replace: de volledige tekst die in de input vervangen moet worden
            # (inclusief eventuele quotes)
            quote = match.group(1)
            raw_replace = f"{quote}{raw_path}{quote}" if quote else raw_path
            # Unescape backslash-spaties voor het echte bestandspad
            clean_path = raw_path.replace("\\ ", " ")

            path = Path(clean_path).expanduser().resolve()

            # Veiligheidscheck: bestand moet bestaan
            if not path.is_file():
                continue

            # Extensie whitelist
            if path.suffix.lower() not in CLIConnectionAdapter._ALLOWED_EXTENSIONS:
                logger.debug("CLI: extensie {} niet toegestaan, skip {}", path.suffix, path.name)
                continue

            # Size check voor lezen
            try:
                size = path.stat().st_size
            except OSError:
                continue

            if size > CLIConnectionAdapter._MAX_FILE_SIZE:
                logger.warning("CLI: bestand te groot ({} bytes): {}", size, path.name)
                continue

            if size == 0:
                continue

            # Lees en encode
            try:
                raw = path.read_bytes()
            except OSError as e:
                logger.warning("CLI: kan {} niet lezen: {}", path.name, e)
                continue

            mime_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"

            attachments.append(Attachment(
                filename=path.name,
                content_type=mime_type,
                data=base64.b64encode(raw).decode(),
                size_bytes=size,
                metadata={"source": "cli", "original_path": str(path)},
            ))
            paths_found.append(raw_replace)

        # Fallback: als regex niets vindt, probeer de hele input als bestandspad
        # Dit dekt het geval waar de shell backslash-escapes al verwerkt heeft
        # en Python een pad met echte spaties ontvangt
        if not attachments:
            candidate = text.strip().strip("'\"")
            if candidate.startswith(("/", "~/", "./")):
                path = Path(candidate).expanduser().resolve()
                if (
                    path.is_file()
                    and path.suffix.lower() in CLIConnectionAdapter._ALLOWED_EXTENSIONS
                ):
                    try:
                        size = path.stat().st_size
                        if 0 < size <= CLIConnectionAdapter._MAX_FILE_SIZE:
                            raw = path.read_bytes()
                            mime_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                            attachments.append(Attachment(
                                filename=path.name,
                                content_type=mime_type,
                                data=base64.b64encode(raw).decode(),
                                size_bytes=size,
                                metadata={"source": "cli", "original_path": str(path)},
                            ))
                            paths_found.append(text.strip())
                    except OSError as e:
                        logger.warning("CLI: fallback kan {} niet lezen: {}", path.name, e)

        # Vervang paden in tekst door beschrijvende tekst
        cleaned = text
        for raw_replace in paths_found:
            # Strip quotes en unescape backslash-spaties voor de bestandsnaam
            clean_path = raw_replace.strip("'\"").replace("\\ ", " ")
            cleaned = cleaned.replace(raw_replace, f"[bijlage: {Path(clean_path).name}]")

        return cleaned.strip(), attachments

    def _thinking_stop(self) -> None:
        """Helper om thinking indicator te stoppen."""
        if self._formatter:
            self._formatter.stop_thinking()

    async def _handle_status_command(self) -> None:
        if not self._cortex:
            self._formatter.console.print("[dim]Status niet beschikbaar[/dim]")
            return

        from rich.panel import Panel

        # Hormonale staat
        state = self._cortex.hormonal.get_state()
        hormones = [
            ("Dopamine", state.dopamine, "gemotiveerd" if state.dopamine > 0.6 else "vlak" if state.dopamine < 0.3 else "normaal"),
            ("Serotonine", state.serotonine, "tevreden" if state.serotonine > 0.6 else "onrustig" if state.serotonine < 0.3 else "normaal"),
            ("Noradrenaline", state.noradrenaline, "gefocust" if state.noradrenaline > 0.6 else "rustig" if state.noradrenaline < 0.3 else "normaal"),
            ("Cortisol", state.cortisol, "gespannen" if state.cortisol > 0.5 else "ontspannen"),
            ("Oxytocine", state.oxytocine, "verbonden" if state.oxytocine > 0.6 else "afstandelijk" if state.oxytocine < 0.3 else "normaal"),
            ("Endorfine", state.endorfine, "euforisch" if state.endorfine > 0.4 else "rustig" if state.endorfine < 0.2 else "normaal"),
        ]
        lines: list[str] = []
        for name, level, desc in hormones:
            filled = int(level * 10)
            bar = "[bold cyan]" + "\u2588" * filled + "[/bold cyan]" + "[dim]\u2591[/dim]" * (10 - filled)
            lines.append(f"  {name:<14} {bar} {level:.2f}  [dim]({desc})[/dim]")
        lines.append(f"\n  Stemming: [bold]{state.mood}[/bold]")

        self._formatter.console.print()
        self._formatter.console.print(Panel(
            "\n".join(lines),
            title="Hormonen",
            border_style="blue",
            padding=(0, 1),
        ))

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
