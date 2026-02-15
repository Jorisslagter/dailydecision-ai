"""IO module: TaskParser, ServeFormatter en OutputFormatter.

De CLIAdapter is verplaatst naar cortexbot.connections.cli.
"""

from __future__ import annotations

import asyncio
import textwrap
from datetime import datetime
from typing import Any

from loguru import logger
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.text import Text

import difflib
from pathlib import PurePosixPath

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
    """Async spinner die toont dat het systeem bezig is, met elapsed time en token count.

    Twee modes:
    - toolbar_mode=False (default): schrijft ANSI spinner naar stdout (chat modus)
    - toolbar_mode=True: geen stdout output, levert status via get_toolbar_fragments()
      voor integratie in prompt_toolkit's bottom toolbar (serve modus)
    """

    def __init__(self, prefix: str = "  ", toolbar_mode: bool = False) -> None:
        self._task: asyncio.Task[None] | None = None
        self._label = ""
        self._start_time: float = 0.0
        self._tokens: int = 0
        self._prefix = prefix
        self._toolbar_mode = toolbar_mode
        # State voor toolbar mode
        self._frame_idx = 0
        self._invalidate_cb: Any = None  # prompt_toolkit app.invalidate
        # Task tracker en process registry voor multiline rendering
        self._task_tracker: Any = None  # TaskTracker | None
        self._process_registry: Any = None  # ProcessRegistry | None
        self._prev_task_lines: int = 0

    def set_invalidate(self, cb: Any) -> None:
        """Zet de callback om prompt_toolkit te laten herstellen (app.invalidate)."""
        self._invalidate_cb = cb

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
        """Stop de spinner en wis de regel (inclusief task regels eronder)."""
        if self._task and not self._task.done():
            self._task.cancel()
            self._task = None
            if not self._toolbar_mode:
                # Wis spinner + alle task regels eronder in een keer
                print("\r\033[K", end="")
                for _ in range(self._prev_task_lines):
                    print("\n\033[K", end="")
                # Cursor terug naar spinner-regel
                for _ in range(self._prev_task_lines):
                    print("\033[A", end="")
                print("\r", end="", flush=True)
                self._prev_task_lines = 0
            elif self._invalidate_cb:
                self._invalidate_cb()

    def reset(self) -> None:
        """Reset state voor een nieuwe taak."""
        self.stop()
        self._start_time = 0.0
        self._tokens = 0
        self._frame_idx = 0
        self._prev_task_lines = 0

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

    def get_toolbar_fragments(self) -> list[tuple[str, str]]:
        """Geef spinner status als formatted text tuples voor prompt_toolkit toolbar."""
        if not self.is_active:
            return []
        frame = _SPINNER_FRAMES[self._frame_idx % len(_SPINNER_FRAMES)]
        elapsed = self._format_elapsed()
        parts: list[tuple[str, str]] = [
            ("bold #b48ead", f"  {frame} "),
            ("bold", self._label),
            ("#666666", f" ({elapsed}"),
        ]
        if self._tokens > 0:
            parts.append(("#666666", " | "))
            parts.append(("#5e81ac", f"{self._tokens:,} tokens"))
        parts.append(("#666666", ")"))
        return parts

    async def _animate(self) -> None:
        import random
        i = 0
        verb_timer = 0
        try:
            while True:
                self._frame_idx = i
                if not self._toolbar_mode:
                    # Wis vorige task regels: ga omlaag, wis elke regel, ga terug
                    if self._prev_task_lines > 0:
                        for _ in range(self._prev_task_lines):
                            print("\033[B\033[2K", end="")
                        for _ in range(self._prev_task_lines):
                            print("\033[A", end="")

                    # ANSI mode: schrijf spinner direct naar stdout
                    frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
                    elapsed = self._format_elapsed()
                    stats = elapsed
                    if self._tokens > 0:
                        stats += f" \033[2m|\033[0m \033[36m{self._tokens:,} tokens\033[0m"
                    print(
                        f"\r{self._prefix}\033[35m{frame}\033[0m \033[1m{self._label}\033[0m"
                        f" \033[2m({stats})\033[0m\033[K",
                        end="",
                    )

                    # Render task + process regels eronder
                    task_lines: list[str] = []
                    if self._task_tracker is not None:
                        task_lines = self._task_tracker.get_display_lines()
                    if self._process_registry is not None:
                        task_lines.extend(self._process_registry.get_display_lines())

                    # Render alle regels omlaag: task lines + extra lege regels
                    # om eventuele oude content te wissen
                    total_down = max(len(task_lines), self._prev_task_lines)
                    for j in range(total_down):
                        if j < len(task_lines):
                            print(f"\n{task_lines[j]}\033[K", end="")
                        else:
                            print(f"\n\033[K", end="")
                    # Cursor terug naar spinner-regel
                    if total_down > 0:
                        for _ in range(total_down):
                            print("\033[A", end="")
                    print("", end="", flush=True)
                    self._prev_task_lines = len(task_lines)
                else:
                    # Toolbar mode: trigger redraw van prompt_toolkit
                    if self._invalidate_cb:
                        self._invalidate_cb()
                await asyncio.sleep(0.08)
                i += 1
                verb_timer += 1
                if verb_timer >= 37 and self._label.endswith("..."):
                    self._label = random.choice(_THINKING_VERBS) + "..."
                    verb_timer = 0
        except asyncio.CancelledError:
            pass


# --- OutputFormatter ---


MODULE_COLORS: dict[str, str] = {
    "Cortex": "bold cyan",
    "Amygdala": "bold red",
    "Hippocampus": "bold green",
    "Strategies": "bold magenta",
    "Router": "bold yellow",
    "LLM": "bold blue",
    "Tools": "bold white",
    "IO": "bold cyan",
    "Bus": "dim",
    "Skills": "bold green",
    "Planner": "bold yellow",
    "Mentions": "bold cyan",
    "Cerebellum": "bold magenta",
}

# Backwards compat alias
_MODULE_COLORS = MODULE_COLORS

# Modules die in debug output getoond worden
_VISIBLE_MODULES = frozenset({
    "Cortex", "Amygdala", "Tools", "Cerebellum", "Router", "LLM",
    "Strategies", "Skills", "Hippocampus", "Planner", "Mentions",
})


class ServeFormatter:
    """Geunificeerde formatter voor serve-stijl output (╭─│╰─ panels).

    Wordt door zowel chat als serve modus gebruikt. Elke instantie
    heeft eigen state -- maak per request/sessie een nieuwe aan.
    """

    # Prefix breedte: "  │  HH:MM:SS  MODULE_NAME  " = ~31 chars
    _PREFIX_WIDTH = 31

    def __init__(self, console: Console | None = None, toolbar_mode: bool = False) -> None:
        self.console = console or Console()
        self._task_group_open = False
        self._last_ts = ""
        self._streamed = False
        self.debug_enabled = True
        self.thinking = ThinkingIndicator(
            prefix="  \033[2m│\033[0m ",
            toolbar_mode=toolbar_mode,
        )
        self._tool_display = ToolDisplayRenderer(self.console)

    def _truncate(self, msg: str, extra_prefix: int = 0) -> str:
        """Kap bericht af zodat het op 1 regel past binnen de console.

        Newlines worden vervangen door spaties zodat het kader niet breekt.
        """
        # Flatten multi-line berichten tot 1 regel
        msg = msg.replace("\n", " ").replace("\r", "")
        max_w = self.console.width - self._PREFIX_WIDTH - extra_prefix
        if max_w < 20:
            max_w = 20
        if len(msg) > max_w:
            return msg[: max_w - 3] + "..."
        return msg

    def _ts_col(self) -> str:
        """Geef timestamp terug, maar alleen als die veranderd is."""
        ts = datetime.now().strftime("%H:%M:%S")
        if ts == self._last_ts:
            return "        "  # 8 spaties (zelfde breedte als HH:MM:SS)
        self._last_ts = ts
        return f"[dim]{ts}[/dim]"

    def task_start(self, source: str, description: str, ctx: dict) -> None:
        """Render de header van een nieuwe taak-groep met source en sender info."""
        if self._task_group_open:
            self.console.print("  [dim]╰──────────────────────────────────────────────[/dim]")
        self._task_group_open = True
        self._last_ts = ""  # Reset zodat eerste regel in groep altijd tijd toont
        self.thinking.reset()

        # Sender info samenstellen
        sender_parts: list[str] = []
        if source and source not in ("cli", "serve-stdin", "awakening", "hypothalamus"):
            sender_parts.append(f"[bold cyan]{source}[/bold cyan]")

        # Contact naam (voorrang boven push_name)
        contact = ctx.get("contact", {})
        contact_name = contact.get("name", "")

        if contact_name:
            sender_parts.append(f"[green]{contact_name}[/green]")
        elif ctx.get("whatsapp_push_name"):
            sender_parts.append(ctx["whatsapp_push_name"])

        if not contact_name and ctx.get("discord_display_name"):
            sender_parts.append(ctx["discord_display_name"])
        if ctx.get("discord_channel"):
            sender_parts.append(f"[dim]#{ctx['discord_channel']}[/dim]")

        sender_str = " ".join(sender_parts)
        if sender_str:
            sender_str = f" {sender_str}"

        desc = description.strip()
        if len(desc) > 60:
            desc = desc[:57] + "..."

        self.console.print(f"\n  [dim]╭─[/dim]{sender_str} [bold]{desc}[/bold]")

    def debug(self, mod: str, msg: str) -> None:
        """Toon een debug regel met module kleuren en task groepering."""
        logger.debug("{}: {}", mod, msg)

        if not self.debug_enabled:
            return

        if mod not in _VISIBLE_MODULES:
            return

        # Taak start wordt via on_task_start afgehandeld
        if mod == "Cortex" and msg.startswith("Taak ontvangen"):
            return

        # Taak klaar -> sluit groep
        if mod == "Cortex" and msg.startswith("Antwoord ->"):
            target = msg.split("->")[1].split(":")[0].strip() if "->" in msg else "?"
            if target in ("serve-stdin", "cli"):
                return
            raw_preview = msg.split(":", 1)[1].strip() if ":" in msg.split("->", 1)[-1] else ""
            max_preview = self.console.width - len(target) - 8
            preview = raw_preview[:max_preview] if len(raw_preview) > max_preview else raw_preview
            self.console.print(f"  [dim]╰─>[/dim] [bold cyan]{target}[/bold cyan] {rich_escape(preview)}")
            self._task_group_open = False
            return

        self.thinking.stop()
        ts = self._ts_col()
        color = MODULE_COLORS.get(mod, "dim")

        # Klaar-stats
        if mod == "Cortex" and msg.startswith("Klaar:"):
            self.console.print(f"  [dim]│[/dim]  {ts}  [green]{rich_escape(self._truncate(msg))}[/green]")
            return

        # Achtergrondnotificatie
        if mod == "Cortex" and msg.startswith("Achtergrondnotificatie:"):
            prefix = "  [dim]│[/dim] " if self._task_group_open else "  "
            self.console.print(f"{prefix} {ts}  [dim italic]{rich_escape(self._truncate(msg))}[/dim italic]")
            return

        # Reguliere debug met module kleuren
        prefix = "  [dim]│[/dim] " if self._task_group_open else "  "
        self.console.print(f"{prefix} {ts}  [{color}]{mod:>12}[/{color}]  {rich_escape(self._truncate(msg))}")

    def agent_context(self, name: str, trust: str, perm: str, model: str | None = None) -> None:
        """Toon agent context regel."""
        self.thinking.stop()
        ts = self._ts_col()
        parts = [name, trust, perm]
        if model:
            parts.append(model)
        ctx = " / ".join(parts)
        prefix = "  [dim]│[/dim] " if self._task_group_open else "  "
        self.console.print(f"{prefix} {ts}  [bold cyan]{'Agent':>12}[/bold cyan]  [dim]{ctx}[/dim]")

    def render_response(self, content: str) -> None:
        """Render antwoord binnen het task panel (╰─ sluiting)."""
        self.thinking.stop()
        if self._task_group_open:
            self.console.print("  [dim]│[/dim]")
            max_w = self.console.width - 6
            if max_w < 40:
                max_w = 40
            lines = content.split("\n")
            wrapped: list[str] = []
            for line in lines:
                if not line.strip():
                    wrapped.append("")
                else:
                    wrapped.extend(textwrap.wrap(line, width=max_w) or [""])
            if wrapped:
                self.console.print(f"  [dim]╰─[/dim] {wrapped[0]}")
                for wl in wrapped[1:]:
                    self.console.print(f"     {wl}")
            else:
                self.console.print("  [dim]╰─[/dim]")
            self._task_group_open = False
        else:
            self.console.print(f"\n[bold]cortex>[/bold] {content}\n")

    def format_response(self, message: OutboundMessage) -> None:
        """Toon het antwoord in serve-stijl (voor chat modus single-message)."""
        self.thinking.stop()
        content = redact_text(message.content)

        if message.success and self._streamed:
            print()
        elif message.success:
            if self._task_group_open:
                self.render_response(content)
            else:
                self.console.print()
                self.console.print(Markdown(content))
        else:
            if self._streamed:
                print()
            self.console.print()
            self.console.print(Panel(content, title="Fout", border_style="red"))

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
                self.console.print(Text(f"  [{footer}]", style="dim"))

        self._streamed = False
        self.thinking.reset()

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
        prefix = "  [dim]│[/dim] " if self._task_group_open else "  "
        self.console.print(f"{prefix}[dim italic]{label}: {message.content}[/dim italic]")

    def tool_display(self, tool_name: str, arguments: dict, result: str) -> None:
        """Render een tool call als gestructureerde visuele output."""
        self.thinking.stop()
        self._tool_display.render(tool_name, arguments, result, self._task_group_open)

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


# --- ToolDisplayRenderer ---

# Max bestandsgrootte voor diff generatie (beschermt tegen OOM bij grote bestanden)
_MAX_DIFF_SIZE = 500_000  # 500KB
_MAX_PREVIEW_LINES = 12
_MAX_SHELL_OUTPUT_LINES = 15


class ToolDisplayRenderer:
    """Rendert tool calls als gestructureerde visuele output in de CLI.

    Dispatcht op tool naam naar specifieke renderers die diffs, previews
    en gestructureerde output tonen. Alleen de display verandert -- de
    LLM resultaten blijven identiek.
    """

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def render(
        self,
        tool_name: str,
        arguments: dict,
        result: str,
        in_task_group: bool = False,
    ) -> None:
        """Render tool output naar de console."""
        prefix = "  [dim]│[/dim] " if in_task_group else "  "

        renderer = {
            "edit_file": self._render_edit,
            "write_file": self._render_write,
            "read_file": self._render_read,
            "list_dir": self._render_list_dir,
            "shell_exec": self._render_shell,
        }.get(tool_name)

        if renderer:
            renderer(arguments, result, prefix)
        else:
            self._render_generic(tool_name, arguments, result, prefix)

    def _render_edit(self, args: dict, result: str, prefix: str) -> None:
        path = PurePosixPath(args.get("path", args.get("file_path", "?")))
        name = path.name
        old = args.get("old_string", "")
        new = args.get("new_string", "")

        # Tel toevoegingen en verwijderingen
        old_lines = old.splitlines(keepends=True) if old else []
        new_lines = new.splitlines(keepends=True) if new else []
        added = sum(1 for ln in new_lines if ln not in old_lines)
        removed = sum(1 for ln in old_lines if ln not in new_lines)

        stats = []
        if added:
            stats.append(f"+{added} regels")
        if removed:
            stats.append(f"-{removed} regels")
        stats_str = ", ".join(stats) if stats else "geen wijzigingen"

        self.console.print(f"{prefix} [bold yellow]Update[/bold yellow]({rich_escape(name)}) [dim]{stats_str}[/dim]")

        # Diff genereren (alleen als bestanden klein genoeg zijn)
        if len(old) > _MAX_DIFF_SIZE or len(new) > _MAX_DIFF_SIZE:
            self.console.print(f"{prefix}   [dim](te groot voor diff weergave)[/dim]")
            return

        diff_lines = list(difflib.unified_diff(
            old.splitlines(), new.splitlines(), lineterm="", n=1,
        ))
        # Skip de --- en +++ header regels
        content_lines = [dl for dl in diff_lines if not dl.startswith(("---", "+++", "@@"))]
        for line in content_lines[:_MAX_PREVIEW_LINES]:
            if line.startswith("+"):
                self.console.print(f"{prefix}   [green]{rich_escape(line)}[/green]")
            elif line.startswith("-"):
                self.console.print(f"{prefix}   [red]{rich_escape(line)}[/red]")
            else:
                self.console.print(f"{prefix}   [dim]{rich_escape(line)}[/dim]")
        if len(content_lines) > _MAX_PREVIEW_LINES:
            rest = len(content_lines) - _MAX_PREVIEW_LINES
            self.console.print(f"{prefix}   [dim]... +{rest} regels[/dim]")

    def _render_write(self, args: dict, result: str, prefix: str) -> None:
        path = PurePosixPath(args.get("path", args.get("file_path", "?")))
        name = path.name
        content = args.get("content", "")
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)

        self.console.print(f"{prefix} [bold green]Write[/bold green]({rich_escape(name)}) [dim]{line_count} regels[/dim]")

        # Preview eerste regels
        lines = content.splitlines()
        for i, line in enumerate(lines[:_MAX_PREVIEW_LINES]):
            num = f"{i + 1:>4}"
            self.console.print(f"{prefix}   [dim]{num}[/dim]  {rich_escape(line)}")
        if len(lines) > _MAX_PREVIEW_LINES:
            self.console.print(f"{prefix}   [dim]  ...  (+{len(lines) - _MAX_PREVIEW_LINES} regels)[/dim]")

    def _render_read(self, args: dict, result: str, prefix: str) -> None:
        path = PurePosixPath(args.get("path", args.get("file_path", "?")))
        name = path.name
        line_count = result.count("\n") + 1 if result else 0

        self.console.print(f"{prefix} [bold blue]Read[/bold blue]({rich_escape(name)}) [dim]{line_count} regels[/dim]")

    def _render_list_dir(self, args: dict, result: str, prefix: str) -> None:
        path = args.get("path", args.get("directory", "."))
        self.console.print(f"{prefix} [bold blue]ListDir[/bold blue]({rich_escape(str(path))})")

    def _render_shell(self, args: dict, result: str, prefix: str) -> None:
        command = args.get("command", "?")
        bg = args.get("background", False)
        label = "Shell" if not bg else "Shell\\[bg]"

        # Toon command (afkappen als te lang)
        cmd_display = command if len(command) <= 60 else command[:57] + "..."
        self.console.print(f"{prefix} [bold magenta]{label}[/bold magenta]({rich_escape(cmd_display)})")

        # Toon output (skip "Exit code: X\n" prefix)
        output = result
        if output.startswith("Exit code:"):
            first_nl = output.find("\n")
            if first_nl >= 0:
                exit_line = output[:first_nl]
                output = output[first_nl + 1:]
                # Toon exit code alleen als niet 0
                if "Exit code: 0" not in exit_line:
                    self.console.print(f"{prefix}   [red]{rich_escape(exit_line)}[/red]")
            else:
                output = ""

        if output and output != "(geen output)":
            lines = output.splitlines()
            for line in lines[:_MAX_SHELL_OUTPUT_LINES]:
                self.console.print(f"{prefix}   [dim]{rich_escape(line)}[/dim]")
            if len(lines) > _MAX_SHELL_OUTPUT_LINES:
                self.console.print(f"{prefix}   [dim]... +{len(lines) - _MAX_SHELL_OUTPUT_LINES} regels[/dim]")

    def _render_generic(self, tool_name: str, args: dict, result: str, prefix: str) -> None:
        # Korte args preview
        arg_parts = []
        for k, v in list(args.items())[:2]:
            sv = str(v)
            if len(sv) > 30:
                sv = sv[:27] + "..."
            arg_parts.append(f"{k}={sv}")
        args_str = ", ".join(arg_parts) if arg_parts else ""

        self.console.print(f"{prefix} [bold]{rich_escape(tool_name)}[/bold]({rich_escape(args_str)})")

        # Korte result preview
        if result:
            preview = result[:100].replace("\n", " ")
            if len(result) > 100:
                preview += "..."
            self.console.print(f"{prefix}   [dim]{rich_escape(preview)}[/dim]")


class OutputFormatter(ServeFormatter):
    """Backwards compatible wrapper rond ServeFormatter.

    Delegeert naar ServeFormatter methoden. Bestaande code die
    print_debug/print_agent_context aanroept blijft werken.
    """

    def __init__(self) -> None:
        super().__init__()
        # Override thinking met standaard prefix (geen │)
        self.thinking = ThinkingIndicator(prefix="  ")

    def print_debug(self, module: str, message: str) -> None:
        self.debug(module, message)

    def print_agent_context(
        self,
        agent_name: str,
        trust: str,
        permissions: str,
        model: str | None = None,
    ) -> None:
        self.agent_context(agent_name, trust, permissions, model)

    def format_status(self, data: dict[str, Any]) -> None:
        """Toon status informatie."""
        self.console.print(Panel(
            "\n".join(f"  {k}: {v}" for k, v in data.items()),
            title="Status",
            border_style="blue",
        ))
