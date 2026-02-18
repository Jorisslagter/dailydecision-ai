"""IO module: TaskParser, ServeFormatter en OutputFormatter.

De CLIAdapter is verplaatst naar cortexbot.connections.cli.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import textwrap
import time as _time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from loguru import logger
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import difflib
from collections import Counter
from pathlib import PurePosixPath

from cortexbot.bus.events import OutboundMessage
from cortexbot.models.context import get_current_context
from cortexbot.models.types import Task
from cortexbot.security.secrets import redact_text
from cortexbot.security.validation import sanitize_input


# --- Session Panel State ---

_SOURCE_COLORS: dict[str, str] = {
    "discord": "cyan",
    "whatsapp": "yellow",
    "cli": "white",
    "hypothalamus": "magenta",
}


def _color_for_source(source: str) -> str:
    """Bepaal kleur op basis van source naam."""
    for prefix, color in _SOURCE_COLORS.items():
        if prefix in source:
            return color
    return "blue"


@dataclass
class _SessionPanel:
    """Panel state voor een individuele sessie."""

    session_id: str
    source: str
    color: str
    open: bool = False
    opened_at: float = field(default_factory=_time.monotonic)
    last_ts: str = ""
    streamed: bool = False
    stream_line_open: bool = False


_MAX_PANELS = 20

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
        """Zet de token teller (cumulatief totaal vanuit de agent loop)."""
        self._tokens = count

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
                            print("\n\033[K", end="")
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
    "SubCortex": "bold cyan",
    "Healing": "bold red",
    "CBS": "bold blue",
}

# Backwards compat alias
_MODULE_COLORS = MODULE_COLORS

# Modules die in debug output getoond worden
_VISIBLE_MODULES = frozenset({
    "Cortex", "Amygdala", "Tools", "Cerebellum", "Router", "LLM",
    "Strategies", "Skills", "Hippocampus", "Planner", "Mentions",
    "SubCortex", "Healing", "Hormonal", "Circadian", "CBS",
})


class ServeFormatter:
    """Geunificeerde formatter voor serve-stijl output (╭─│╰─ panels).

    Wordt door zowel chat als serve modus gebruikt. Elke instantie
    heeft eigen state -- maak per request/sessie een nieuwe aan.
    """

    # Prefix breedte: "  │  HH:MM:SS  MODULE_NAME  " = ~31 chars
    _PREFIX_WIDTH = 31

    def __init__(self, console: Console | None = None, toolbar_mode: bool = False, debug_timing: bool = False) -> None:
        self.console = console or Console()
        self._task_group_open = False
        self._last_ts = ""
        self._streamed = False
        self._stream_line_open = False  # True als er een streaming regel zonder newline openstaat
        self.debug_enabled = True
        self.debug_timing = debug_timing
        self.thinking = ThinkingIndicator(
            prefix="  \033[2m│\033[0m ",
            toolbar_mode=toolbar_mode,
        )
        self._tool_display = ToolDisplayRenderer(self.console, ts_fn=self._ts_col)

        # Session-aware state
        self._panels: OrderedDict[str, _SessionPanel] = OrderedDict()
        self._output_lock = asyncio.Lock()

    # --- Session context helpers ---

    def _current_session_id(self) -> str:
        """Haal session_id op uit ExecutionContext (async-safe)."""
        ctx = get_current_context()
        return ctx.session_id if ctx else ""

    def _current_source(self) -> str:
        """Haal source op uit ExecutionContext."""
        ctx = get_current_context()
        return ctx.source if ctx else ""

    def _get_or_create_panel(self, sid: str, source: str) -> _SessionPanel:
        """Haal bestaand panel op of maak nieuw aan. Ruimt oude panels op."""
        if sid in self._panels:
            return self._panels[sid]
        # Cleanup: verwijder gesloten panels als we over de limiet gaan
        if len(self._panels) >= _MAX_PANELS:
            to_remove = [
                k for k, p in self._panels.items()
                if not p.open
            ]
            for k in to_remove[:len(self._panels) - _MAX_PANELS + 1]:
                del self._panels[k]
        panel = _SessionPanel(
            session_id=sid,
            source=source,
            color=_color_for_source(source),
        )
        self._panels[sid] = panel
        return panel

    def _open_panels(self) -> list[_SessionPanel]:
        """Geef alle open panels in insertie-volgorde (oudste eerst)."""
        return [p for p in self._panels.values() if p.open]

    def _is_concurrent(self) -> bool:
        """Zijn er meerdere sessies tegelijk open?"""
        return len(self._open_panels()) > 1

    def _outer_panel(self) -> _SessionPanel | None:
        """Geef het oudste open panel (de 'buitenste' sessie)."""
        for p in self._panels.values():
            if p.open:
                return p
        return None

    def _margin_prefix(self, sid: str = "", for_pipe: bool = True) -> str:
        """Geef de juiste marge-prefix voor de huidige session context.

        Bij een enkele sessie: standaard │ marge.
        Bij concurrent: buitenste sessie dikke ┃ in kleur, binnenste ingesprongen.
        """
        open_panels = self._open_panels()
        if len(open_panels) <= 1:
            # Standaard: enkel panel of geen panels
            if for_pipe and self._task_group_open:
                return "  [dim]│[/dim] "
            return "  "

        outer = open_panels[0]
        oc = outer.color

        if not sid or sid == outer.session_id:
            # Buitenste sessie: gekleurde dikke marge
            return f"  [{oc}]┃[/{oc}] "
        else:
            # Binnenste sessie: buitenmarge + indent + eigen │
            return f"  [{oc}]┃[/{oc}]  [dim]│[/dim] "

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
        sid = self._current_session_id()

        # Session panel registreren
        if sid:
            panel = self._get_or_create_panel(sid, source)
            was_concurrent = self._is_concurrent()
            panel.open = True

            # Context-switch separator als er al een ander panel open is
            if was_concurrent:
                outer = self._outer_panel()
                if outer and outer.session_id != sid:
                    c = outer.color
                    self.console.print(
                        f"  [{c}]┃[/{c}][dim]─ ── {source} "
                        f"──────────────────────────────[/dim]"
                    )

        if self._task_group_open:
            prefix = self._margin_prefix(sid, for_pipe=False)
            self.console.print(f"{prefix}[dim]╰──────────────────────────────────────────────[/dim]")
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

        # Attachment indicators
        att_str = ""
        attachments = ctx.get("_attachments", [])
        if attachments:
            icons = []
            for att in attachments:
                ct = att.get("content_type", "")
                if ct.startswith("image/"):
                    icons.append("image")
                elif ct.startswith("audio/"):
                    icons.append("audio")
                elif ct.startswith("video/"):
                    icons.append("video")
                else:
                    icons.append("file")
            att_str = " [magenta]+" + ", ".join(icons) + "[/magenta]"

        # Quoted message (reply-to) indicator
        margin = self._margin_prefix(sid, for_pipe=False)
        quoted = ctx.get("quoted_text", "")
        if quoted:
            q = quoted[:50] + "..." if len(quoted) > 50 else quoted
            self.console.print(f"\n{margin}[dim]╭─[/dim]{sender_str} [dim italic]> {q}[/dim italic]")
            self.console.print(f"{margin}[dim]│[/dim]  [bold]{desc}[/bold]{att_str}")
        else:
            self.console.print(f"\n{margin}[dim]╭─[/dim]{sender_str} [bold]{desc}[/bold]{att_str}")

    def debug(self, mod: str, msg: str, elapsed_ms: int | None = None) -> None:
        """Toon een debug regel met module kleuren en task groepering."""
        logger.debug("{}: {}", mod, msg)

        if not self.debug_enabled:
            return

        if mod not in _VISIBLE_MODULES:
            return

        self._end_stream_line()
        sid = self._current_session_id()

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
            prefix = self._margin_prefix(sid, for_pipe=False)
            self.console.print(f"{prefix}[dim]╰─>[/dim] [bold cyan]{target}[/bold cyan] {rich_escape(preview)}")
            self._task_group_open = False
            self._close_session_panel()
            return

        self.thinking.stop()
        ts = self._ts_col()
        color = MODULE_COLORS.get(mod, "dim")
        prefix = self._margin_prefix(sid)

        # Format timing suffix
        timing_str = ""
        if self.debug_timing and elapsed_ms is not None and elapsed_ms > 0:
            timing_str = f"{elapsed_ms}ms"

        # Klaar-stats
        if mod == "Cortex" and msg.startswith("Klaar:"):
            self.console.print(f"{prefix} {ts}  [green]{rich_escape(self._truncate(msg))}[/green]")
            return

        # Achtergrondnotificatie
        if mod == "Cortex" and msg.startswith("Achtergrondnotificatie:"):
            self.console.print(f"{prefix} {ts}  [dim italic]{rich_escape(self._truncate(msg))}[/dim italic]")
            return

        # Reguliere debug met module kleuren
        if timing_str:
            # Bericht afkappen met ruimte voor timing rechts
            timing_width = len(timing_str) + 2  # spatie + timing
            truncated = self._truncate(msg, extra_prefix=timing_width)
            base = f"{prefix} {ts}  [{color}]{mod:>12}[/{color}]  {rich_escape(truncated)}"
            # Bereken padding via vaste breedtes:
            # prefix zichtbaar: "  │  " (5) of "  " (2), ts = 8, module = 12, separators
            prefix_w = 5 if self._task_group_open else 3
            plain_len = prefix_w + 8 + 2 + 12 + 2 + len(truncated)
            pad = max(1, self.console.width - plain_len - len(timing_str))
            self.console.print(f"{base}{' ' * pad}[dim yellow]{timing_str}[/dim yellow]")
        else:
            self.console.print(f"{prefix} {ts}  [{color}]{mod:>12}[/{color}]  {rich_escape(self._truncate(msg))}")

    def agent_context(self, name: str, trust: str, perm: str, model: str | None = None) -> None:
        """Toon agent context regel."""
        self._end_stream_line()
        self.thinking.stop()
        ts = self._ts_col()
        parts = [name, trust, perm]
        if model:
            parts.append(model)
        ctx = " / ".join(parts)
        sid = self._current_session_id()
        prefix = self._margin_prefix(sid)
        self.console.print(f"{prefix} {ts}  [bold cyan]{'Agent':>12}[/bold cyan]  [dim]{ctx}[/dim]")

    def _render_closing(self, content: str) -> None:
        """Render de ╰─ sluiting met (afgekapt) antwoord."""
        if not self._task_group_open:
            return
        sid = self._current_session_id()
        margin = self._margin_prefix(sid, for_pipe=False)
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
            self.console.print(f"{margin}[dim]╰─[/dim] {rich_escape(wrapped[0])}")
            for wl in wrapped[1:]:
                self.console.print(f"{margin}     {rich_escape(wl)}")
        else:
            self.console.print(f"{margin}[dim]╰─[/dim]")
        self._task_group_open = False

    def _close_session_panel(self) -> None:
        """Sluit het huidige session panel en toon context-switch separator indien nodig."""
        sid = self._current_session_id()
        panel = self._panels.get(sid) if sid else None
        if panel:
            panel.open = False

        # Als er nog andere sessies open zijn, toon "terug naar" separator
        remaining = self._open_panels()
        if remaining:
            outer = remaining[0]
            c = outer.color
            self.console.print(
                f"  [{c}]┃[/{c}][dim]─ ── {outer.source} "
                f"──────────────────────────────[/dim]"
            )

    def render_response(self, content: str) -> None:
        """Render antwoord binnen het task panel (╰─ sluiting)."""
        self._end_stream_line()
        self.thinking.stop()
        sid = self._current_session_id()
        if self._streamed:
            # Content is al gestreamd -- toon alsnog het antwoord in de sluiting
            self._render_closing(content)
            self._streamed = False
        elif self._task_group_open:
            prefix = self._margin_prefix(sid)
            self.console.print(f"{prefix}")
            self._render_closing(content)
        else:
            self.console.print(f"\n[bold]cortex>[/bold] {rich_escape(content)}\n")
        self._close_session_panel()

    def format_response(self, message: OutboundMessage) -> None:
        """Toon het antwoord in serve-stijl (voor chat modus single-message)."""
        self.thinking.stop()
        content = redact_text(message.content)

        if message.success and self._streamed:
            # Sluit streaming af: toon antwoord in de ╰─ sluiting
            self._end_stream_line()
            self._render_closing(content)
        elif message.success:
            if self._task_group_open:
                self.render_response(content)
                # render_response doet al _close_session_panel
                self._streamed = False
                self.thinking.reset()
                return
            else:
                self.console.print()
                self.console.print(Markdown(content))
        else:
            if self._streamed:
                self._end_stream_line()
                self._render_closing(content)
            self.console.print()
            self.console.print(Panel(content, title="Fout", border_style="red"))

        # Attachments indicator (CLI: toon bestandspad)
        if message.attachments:
            for att in message.attachments:
                path_info = att.file_path or att.filename or "bijlage"
                size_kb = att.size_bytes // 1024 if att.size_bytes else 0
                self.console.print(
                    f"  [dim]📎 {path_info} ({att.content_type}, {size_kb}KB)[/dim]"
                )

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

        self._close_session_panel()
        self._streamed = False
        self.thinking.reset()

    def start_thinking(self, label: str = "denkt na") -> None:
        self.thinking.start(label)

    def stop_thinking(self) -> None:
        self.thinking.stop()

    _STREAM_PREFIX = "  \033[2m│\033[0m  "
    _STREAM_PREFIX_WIDTH = 5  # Zichtbare breedte: "  │  "

    # ANSI kleurcodes voor stream prefix
    _ANSI_COLORS: dict[str, str] = {
        "cyan": "\033[36m",
        "yellow": "\033[33m",
        "white": "\033[37m",
        "magenta": "\033[35m",
        "blue": "\033[34m",
    }

    def _stream_prefix_for_session(self, sid: str = "") -> tuple[str, int]:
        """Geef ANSI stream prefix en zichtbare breedte voor de huidige sessie.

        Returns: (prefix_string, visible_width)
        """
        open_panels = self._open_panels()
        if len(open_panels) <= 1:
            return self._STREAM_PREFIX, self._STREAM_PREFIX_WIDTH

        outer = open_panels[0]
        ansi_c = self._ANSI_COLORS.get(outer.color, "\033[34m")
        reset = "\033[0m"

        if not sid or sid == outer.session_id:
            # Buitenste: "  ┃  "
            return f"  {ansi_c}┃{reset}  ", 5
        else:
            # Binnenste: "  ┃  │  "
            return f"  {ansi_c}┃{reset}  \033[2m│\033[0m  ", 8

    def print_token(self, token: str) -> None:
        """Print een streaming token binnen het task panel (╭─│╰─ structuur).

        Gebruikt uitsluitend raw print() (geen Rich console.print) om
        buffering-conflicts tussen Rich en stdout te voorkomen.
        Wrapt automatisch op terminal breedte zodat tekst binnen de │ border blijft.
        """
        self.thinking.stop()
        sid = self._current_session_id()
        stream_pfx, stream_pfx_w = self._stream_prefix_for_session(sid)

        if not self._streamed:
            # Start streaming: lege │ regel als separator
            sys.stdout.flush()
            if self._task_group_open:
                print(stream_pfx.rstrip())  # Lege panel regel
            else:
                print()
            self._streamed = True
            self._stream_col = 0  # Huidige kolom positie op de regel
            # Prefix voor eerste streaming regel
            print(stream_pfx, end="", flush=True)
            self._stream_col = stream_pfx_w
            self._stream_line_open = True

        # Verwijder \r (carriage return) die sommige modellen sturen
        token = token.replace("\r", "")

        # Bereken beschikbare breedte
        try:
            term_width = os.get_terminal_size().columns
        except OSError:
            term_width = 120
        max_col = term_width - 1  # Voorkom dat terminal zelf wrapt

        for ch in token:
            if ch == "\n":
                print(f"\n{stream_pfx}", end="")
                self._stream_col = stream_pfx_w
            else:
                # Soft-wrap als we de terminal breedte naderen
                if self._stream_col >= max_col:
                    print(f"\n{stream_pfx}", end="")
                    self._stream_col = stream_pfx_w
                print(ch, end="")
                self._stream_col += 1
        sys.stdout.flush()
        self._stream_line_open = True

    def _end_stream_line(self) -> None:
        """Sluit een actieve streaming regel af met een newline als nodig."""
        if self._stream_line_open:
            print(flush=True)  # Sluit de huidige streaming regel af
            self._stream_line_open = False

    def print_notification(self, message: OutboundMessage) -> None:
        """Toon een achtergrondnotificatie subtiel, met urgentie-styling voor interrupts."""
        self.thinking.stop()
        sid = self._current_session_id()
        prefix = self._margin_prefix(sid)

        if message.notification_type == "interrupt":
            urgency = message.metadata.get("urgency", "normal")
            source = message.metadata.get("interrupt_source", "?")
            if urgency == "urgent":
                self.console.print(
                    f"{prefix}[bold yellow]>> [{source}] {message.content}[/bold yellow]"
                )
            else:
                self.console.print(
                    f"{prefix}[dim cyan]> [{source}] {message.content}[/dim cyan]"
                )
        else:
            label = message.notification_type.replace("_", " ").title()
            self.console.print(f"{prefix}[dim italic]{label}: {message.content}[/dim italic]")

    def tool_display(self, tool_name: str, arguments: dict, result: str) -> None:
        """Render een tool call als gestructureerde visuele output."""
        self._end_stream_line()
        self.thinking.stop()
        sid = self._current_session_id()
        prefix = self._margin_prefix(sid)
        self._tool_display.render(tool_name, arguments, result, self._task_group_open, prefix_override=prefix)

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

    Gebruikt dezelfde kolom-layout als debug regels (prefix + timestamp-breedte + label).
    Dispatcht op tool naam naar specifieke renderers die diffs, previews
    en gestructureerde output tonen.
    """

    # Tool-naam naar display label en kleur
    _TOOL_LABELS: dict[str, tuple[str, str]] = {
        "edit_file": ("Update", "bold yellow"),
        "write_file": ("Write", "bold green"),
        "read_file": ("Read", "bold blue"),
        "list_dir": ("ListDir", "bold blue"),
        "shell_exec": ("Shell", "bold magenta"),
        "grep_search": ("Grep", "bold cyan"),
        "glob_find": ("Glob", "bold cyan"),
        "web_search": ("WebSearch", "bold cyan"),
        "web_fetch": ("WebFetch", "bold cyan"),
        "manage_processes": ("Processes", "bold magenta"),
        "manage_tasks": ("Tasks", "bold yellow"),
        "manage_memory": ("Memory", "bold green"),
        "manage_session": ("Session", "bold blue"),
        "spawn_agent": ("Spawn", "bold cyan"),
        "ask_user": ("Vraag", "bold yellow"),
    }

    def __init__(self, console: Console | None = None, ts_fn: Any = None) -> None:
        self.console = console or Console()
        self._ts_fn = ts_fn  # Callback naar ServeFormatter._ts_col()
        self._prefix_override: str | None = None  # Tijdelijke state tijdens render()

    @staticmethod
    def _pluralize(count: int, singular: str = "regel") -> str:
        """Geef 'regel' of 'regels' terug op basis van count."""
        return singular if count == 1 else f"{singular}s"

    @staticmethod
    def _display_path(raw_path: str) -> str:
        """Maak een pad leesbaar voor display.

        Absolute paden worden afgekapt: /Users/.../workspace/src/foo.py -> src/foo.py
        Relatieve paden blijven ongewijzigd.
        """
        p = PurePosixPath(raw_path)
        parts = p.parts
        # Zoek 'src', 'tests', 'projects', 'data' als startpunt voor relatief pad
        for anchor in ("src", "tests", "projects", "data", "bridges"):
            if anchor in parts:
                idx = parts.index(anchor)
                return str(PurePosixPath(*parts[idx:]))
        # Fallback: als het een absoluut pad is, geef de laatste 3 delen
        if p.is_absolute() and len(parts) > 3:
            return str(PurePosixPath(*parts[-3:]))
        return raw_path

    @staticmethod
    def _sanitize_diff_content(text: str) -> str:
        """Maak escape sequences leesbaar in diff output."""
        return (
            text
            .replace("\033", "\\033")
            .replace("\x1b", "\\x1b")
            .replace("\r", "\\r")
        )

    def _header_prefix(self, in_task_group: bool) -> str:
        """Geef prefix met timestamp, uitgelijnd zoals debug regels."""
        ts = self._ts_fn() if self._ts_fn else "        "
        po = self._prefix_override
        pipe = po if po else ("  [dim]│[/dim] " if in_task_group else "  ")
        return f"{pipe} {ts} "

    def _detail_prefix(self, in_task_group: bool) -> str:
        """Geef prefix voor detail-regels (diff, preview, output)."""
        po = self._prefix_override
        pipe = po if po else ("  [dim]│[/dim] " if in_task_group else "  ")
        # 8 spaties voor timestamp + extra indentatie
        return f"{pipe} {'':8s}  "

    def render(
        self,
        tool_name: str,
        arguments: dict,
        result: str,
        in_task_group: bool = False,
        prefix_override: str | None = None,
    ) -> None:
        """Render tool output naar de console."""
        self._prefix_override = prefix_override
        try:
            renderer = {
                "edit_file": self._render_edit,
                "write_file": self._render_write,
                "read_file": self._render_read,
                "list_dir": self._render_list_dir,
                "shell_exec": self._render_shell,
                "spawn_agent": self._render_spawn,
                "spawn_agents": self._render_spawn_multi,
            }.get(tool_name)

            if renderer:
                renderer(arguments, result, in_task_group)
            else:
                self._render_generic(tool_name, arguments, result, in_task_group)
        finally:
            self._prefix_override = None

    def _tool_header(self, label: str, color: str, detail: str, in_tg: bool) -> None:
        """Print een tool header-regel in dezelfde kolom-layout als debug regels."""
        hp = self._header_prefix(in_tg)
        # Bereken padding op basis van zichtbare tekst (zonder markup)
        visible_len = len(label.replace("\\[", "["))
        pad = max(12 - visible_len, 0)
        self.console.print(f"{hp} {' ' * pad}[{color}]{label}[/{color}]  {rich_escape(detail)}")

    def _detail_line(self, content: str, in_tg: bool) -> None:
        """Print een detail-regel (diff, preview) met juiste indentatie.

        Content mag Rich markup bevatten -- callers escapen user-provided
        tekst zelf via rich_escape() voordat ze Rich tags toevoegen.
        """
        dp = self._detail_prefix(in_tg)
        self.console.print(f"{dp} {'':>12}  {content}")

    def _render_edit(self, args: dict, result: str, in_tg: bool) -> None:
        raw_path = args.get("path", args.get("file_path", "?"))
        display = self._display_path(raw_path)
        old = args.get("old_string", "")
        new = args.get("new_string", "")

        # Tel toevoegingen en verwijderingen
        old_set = set(old.splitlines()) if old else set()
        new_set = set(new.splitlines()) if new else set()
        added = len(new_set - old_set)
        removed = len(old_set - new_set)

        stats = []
        if added:
            stats.append(f"+{added} {self._pluralize(added)}")
        if removed:
            stats.append(f"-{removed} {self._pluralize(removed)}")
        stats_str = ", ".join(stats) if stats else "geen wijzigingen"

        self._tool_header("Update", "bold yellow", f"{rich_escape(display)} [dim]{stats_str}[/dim]", in_tg)

        # Diff genereren (alleen als bestanden klein genoeg zijn)
        if len(old) > _MAX_DIFF_SIZE or len(new) > _MAX_DIFF_SIZE:
            self._detail_line("[dim](te groot voor diff weergave)[/dim]", in_tg)
            return

        diff_lines = list(difflib.unified_diff(
            old.splitlines(), new.splitlines(), lineterm="", n=1,
        ))
        content_lines = [dl for dl in diff_lines if not dl.startswith(("---", "+++", "@@"))]
        for line in content_lines[:_MAX_PREVIEW_LINES]:
            safe = rich_escape(self._sanitize_diff_content(line))
            if line.startswith("+"):
                self._detail_line(f"[green]{safe}[/green]", in_tg)
            elif line.startswith("-"):
                self._detail_line(f"[red]{safe}[/red]", in_tg)
            else:
                self._detail_line(f"[dim]{safe}[/dim]", in_tg)
        if len(content_lines) > _MAX_PREVIEW_LINES:
            rest = len(content_lines) - _MAX_PREVIEW_LINES
            self._detail_line(f"[dim]... +{rest} {self._pluralize(rest)}[/dim]", in_tg)

    def _render_write(self, args: dict, result: str, in_tg: bool) -> None:
        raw_path = args.get("path", args.get("file_path", "?"))
        display = self._display_path(raw_path)
        content = args.get("content", "")
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)

        self._tool_header(
            "Write", "bold green",
            f"{rich_escape(display)} [dim]{line_count} {self._pluralize(line_count)}[/dim]",
            in_tg,
        )

        lines = content.splitlines()
        for i, line in enumerate(lines[:_MAX_PREVIEW_LINES]):
            num = f"{i + 1:>4}"
            self._detail_line(f"[dim]{num}[/dim]  {rich_escape(line)}", in_tg)
        if len(lines) > _MAX_PREVIEW_LINES:
            rest = len(lines) - _MAX_PREVIEW_LINES
            self._detail_line(f"[dim]  ...  (+{rest} {self._pluralize(rest)})[/dim]", in_tg)

    # Regex voor metadata header: [bestand: N regels totaal, toon regels X-Y]
    _READ_META_RE = re.compile(
        r"\[bestand: (\d+) regels totaal(?:, toon regels (\d+)-(\d+))?\]"
    )

    def _render_read(self, args: dict, result: str, in_tg: bool) -> None:
        raw_path = args.get("path", args.get("file_path", "?"))
        display = self._display_path(raw_path)

        # Parse metadata header als die aanwezig is
        m = self._READ_META_RE.search(result[:120] if result else "")
        if m:
            total = int(m.group(1))
            if m.group(2) and m.group(3):
                start, end = int(m.group(2)), int(m.group(3))
                detail = f"regels {start}-{end} van {total}"
            else:
                detail = f"{total} {self._pluralize(total)}"
        else:
            line_count = result.count("\n") + 1 if result else 0
            detail = f"{line_count} {self._pluralize(line_count)}"

        self._tool_header(
            "Read", "bold blue",
            f"{rich_escape(display)} [dim]{detail}[/dim]",
            in_tg,
        )

    def _render_list_dir(self, args: dict, result: str, in_tg: bool) -> None:
        path = args.get("path", args.get("directory", "."))
        self._tool_header("ListDir", "bold blue", rich_escape(str(path)), in_tg)

    @staticmethod
    def _detect_output_structure(lines: list[str]) -> str:
        """Detecteer of shell output tabulair, key-value of vrije tekst is.

        Returns: 'table', 'keyvalue', of 'plain'.
        """
        if not lines:
            return "plain"

        # Key-value detectie: regels met pattern "key<whitespace>value"
        # waar key een enkel woord is (geen spaties) en value de rest
        kv_count = 0
        for line in lines[:20]:
            stripped = line.strip()
            if not stripped:
                continue
            # Match: "key    value" of "key\tvalue" (key zonder spaties, gevolgd door 2+ spaces of tab)
            if re.match(r"^[a-zA-Z_][\w.-]*\s{2,}\S", stripped) or re.match(r"^[a-zA-Z_][\w.-]*\t\S", stripped):
                kv_count += 1
        non_empty = sum(1 for l in lines[:20] if l.strip())
        if non_empty >= 3 and kv_count / max(non_empty, 1) >= 0.6:
            return "keyvalue"

        # Tabel detectie: header + data regels met consistent aantal tab-gescheiden kolommen
        tab_lines = [l for l in lines[:20] if "\t" in l and l.strip()]
        if len(tab_lines) >= 2:
            col_counts = [len(l.split("\t")) for l in tab_lines]
            # Als minstens 70% dezelfde kolomcount heeft, is het een tabel
            most_common_count, freq = Counter(col_counts).most_common(1)[0]
            if most_common_count >= 2 and freq / len(tab_lines) >= 0.7:
                return "table"

        return "plain"

    def _render_shell_table(self, lines: list[str], in_tg: bool) -> None:
        """Render tabulaire shell output als een nette tabel."""

        # Split op tabs, gebruik eerste regel als header
        tab_lines = [l for l in lines if "\t" in l and l.strip()]
        if not tab_lines:
            return

        # Bepaal of eerste regel een header is (alle-caps of korte labels)
        first_cols = tab_lines[0].split("\t")
        is_header = all(
            c.strip().isupper() or c.strip().replace("_", "").isalpha()
            for c in first_cols if c.strip()
        )

        table = Table(
            show_header=is_header,
            border_style="bright_black",
            padding=(0, 1),
            show_edge=False,
            row_styles=["dim", ""],
        )

        if is_header:
            for col in first_cols:
                table.add_column(col.strip(), style="bold", no_wrap=True)
            data_lines = tab_lines[1:]
        else:
            # Geen header: anonieme kolommen
            col_count = len(first_cols)
            for _ in range(col_count):
                table.add_column(no_wrap=True)
            data_lines = tab_lines

        for line in data_lines[:_MAX_SHELL_OUTPUT_LINES]:
            cols = line.split("\t")
            # Pad of trim kolommen zodat ze matchen
            while len(cols) < len(table.columns):
                cols.append("")
            table.add_row(*[c.strip() for c in cols[:len(table.columns)]])

        dp = self._detail_prefix(in_tg)
        # Render table naar string en print met juiste indentatie
        with self.console.capture() as capture:
            self.console.print(table)
        for tl in capture.get().rstrip().splitlines():
            self.console.print(f"{dp} {'':>12}  {tl}")

        rest = len(data_lines) - _MAX_SHELL_OUTPUT_LINES
        if rest > 0:
            self._detail_line(f"[dim]... +{rest} {self._pluralize(rest)}[/dim]", in_tg)

    def _render_shell_keyvalue(self, lines: list[str], in_tg: bool) -> None:
        """Render key-value shell output als uitgelijnd blok."""
        pairs: list[tuple[str, str]] = []
        body_lines: list[str] = []
        in_body = False

        for line in lines:
            stripped = line.strip()
            if not stripped:
                if pairs:
                    in_body = True
                continue
            # Key-value regel
            kv = re.match(r"^([a-zA-Z_][\w.-]*)\s{2,}(.+)", stripped) or re.match(r"^([a-zA-Z_][\w.-]*)\t(.+)", stripped)
            if kv and not in_body:
                pairs.append((kv.group(1), kv.group(2).strip()))
            else:
                in_body = True
                body_lines.append(line)

        if pairs:
            max_key = max(len(k) for k, _ in pairs)
            for key, val in pairs:
                self._detail_line(
                    f"[cyan]{rich_escape(key):>{max_key}}[/cyan]  {rich_escape(val)}",
                    in_tg,
                )

        # Body (bijv. email content) als vrije tekst
        for bl in body_lines[:_MAX_SHELL_OUTPUT_LINES]:
            self._detail_line(f"[dim]{rich_escape(bl)}[/dim]", in_tg)
        rest = len(body_lines) - _MAX_SHELL_OUTPUT_LINES
        if rest > 0:
            self._detail_line(f"[dim]... +{rest} {self._pluralize(rest)}[/dim]", in_tg)

    def _render_shell(self, args: dict, result: str, in_tg: bool) -> None:
        command = args.get("command", "?")
        bg = args.get("background", False)
        label = "Shell\\[bg]" if bg else "Shell"

        cmd_display = command if len(command) <= 60 else command[:57] + "..."
        self._tool_header(label, "bold magenta", rich_escape(cmd_display), in_tg)

        # Toon output (skip "Exit code: X\n" prefix)
        output = result
        if output.startswith("Exit code:"):
            first_nl = output.find("\n")
            if first_nl >= 0:
                exit_line = output[:first_nl]
                output = output[first_nl + 1:]
                if "Exit code: 0" not in exit_line:
                    self._detail_line(f"[red]{rich_escape(exit_line)}[/red]", in_tg)
            else:
                output = ""

        if output and output != "(geen output)":
            lines = output.splitlines()
            structure = self._detect_output_structure(lines)

            if structure == "table":
                self._render_shell_table(lines, in_tg)
            elif structure == "keyvalue":
                self._render_shell_keyvalue(lines, in_tg)
            else:
                for line in lines[:_MAX_SHELL_OUTPUT_LINES]:
                    self._detail_line(f"[dim]{rich_escape(line)}[/dim]", in_tg)
                if len(lines) > _MAX_SHELL_OUTPUT_LINES:
                    rest = len(lines) - _MAX_SHELL_OUTPUT_LINES
                    self._detail_line(f"[dim]... +{rest} {self._pluralize(rest)}[/dim]", in_tg)

    def _render_spawn(self, args: dict, result: str, in_tg: bool) -> None:
        role = args.get("role", "default")
        task = args.get("task", "?")
        task_preview = task if len(task) <= 60 else task[:57] + "..."
        self._tool_header("SubAgent", "bold cyan", f"[bold]{role}[/bold]  {rich_escape(task_preview)}", in_tg)

        # Toon resultaat status
        if result:
            success = "FAILED" not in result[:50]
            status_color = "green" if success else "red"
            # Extract token count uit "[SubAgent resultaat (rol: X, Y tokens)]"
            tokens_info = ""
            if "tokens)" in result:
                try:
                    tokens_part = result.split("tokens)")[0].rsplit(",", 1)[-1].strip()
                    tokens_info = f" ({tokens_part} tokens)"
                except (IndexError, ValueError):
                    pass
            status = "voltooid" if success else "mislukt"
            self._detail_line(f"[{status_color}]{status}{tokens_info}[/{status_color}]", in_tg)

    def _render_spawn_multi(self, args: dict, result: str, in_tg: bool) -> None:
        agents = args.get("agents", [])
        count = len(agents) if isinstance(agents, list) else "?"
        roles = ", ".join(a.get("role", "default") for a in agents) if isinstance(agents, list) else "?"
        self._tool_header("SubAgents", "bold cyan", f"[bold]{count}x[/bold] ({roles})", in_tg)

        if result:
            ok_count = result.count("OK:")
            fail_count = result.count("FAILED:")
            parts = []
            if ok_count:
                parts.append(f"[green]{ok_count} voltooid[/green]")
            if fail_count:
                parts.append(f"[red]{fail_count} mislukt[/red]")
            if parts:
                self._detail_line(", ".join(parts), in_tg)

    def _render_structured_output(self, output: str, in_tg: bool) -> None:
        """Render output met automatische structuurdetectie (JSON, tabel, KV, plain)."""
        if not output or output == "(geen output)":
            return

        stripped = output.strip()

        # Error detectie
        if stripped.startswith("Error ") or stripped.startswith("error:"):
            self._detail_line(f"[red]{rich_escape(stripped[:200])}[/red]", in_tg)
            return

        # JSON detectie
        if (stripped.startswith("{") or stripped.startswith("[")) and len(stripped) > 2:
            try:
                parsed = json.loads(stripped)
                self._render_json_compact(parsed, in_tg)
                return
            except (json.JSONDecodeError, ValueError):
                pass

        # Tabel/KV/plain detectie
        lines = output.splitlines()
        structure = self._detect_output_structure(lines)

        if structure == "table":
            self._render_shell_table(lines, in_tg)
        elif structure == "keyvalue":
            self._render_shell_keyvalue(lines, in_tg)
        else:
            for line in lines[:_MAX_SHELL_OUTPUT_LINES]:
                self._detail_line(f"[dim]{rich_escape(line)}[/dim]", in_tg)
            if len(lines) > _MAX_SHELL_OUTPUT_LINES:
                rest = len(lines) - _MAX_SHELL_OUTPUT_LINES
                self._detail_line(f"[dim]... +{rest} {self._pluralize(rest)}[/dim]", in_tg)

    def _render_json_compact(self, data: Any, in_tg: bool, max_lines: int = _MAX_SHELL_OUTPUT_LINES) -> None:
        """Render JSON data als compacte, leesbare output."""
        if isinstance(data, dict):
            # Filter lege waarden voor compactere output
            items = [(k, v) for k, v in data.items() if v is not None and v != ""]

            # Platte dict: toon als key-value
            if all(not isinstance(v, (dict, list)) for _, v in items):
                if not items:
                    self._detail_line("[dim](geen data)[/dim]", in_tg)
                    return
                max_key = max(len(str(k)) for k, _ in items)
                for key, val in items[:max_lines]:
                    val_str = str(val)
                    if len(val_str) > 80:
                        val_str = val_str[:77] + "..."
                    self._detail_line(
                        f"[cyan]{rich_escape(str(key)):>{max_key}}[/cyan]  {rich_escape(val_str)}",
                        in_tg,
                    )
                if len(items) > max_lines:
                    self._detail_line(f"[dim]... +{len(items) - max_lines} velden[/dim]", in_tg)
                return

            # Dict met geneste structuren: toon top-level keys met type info
            for key, val in items[:max_lines]:
                if isinstance(val, list):
                    self._detail_line(
                        f"[cyan]{rich_escape(str(key))}[/cyan]: [dim]\\[{len(val)} items][/dim]",
                        in_tg,
                    )
                elif isinstance(val, dict):
                    preview = ", ".join(f"{k}={v}" for k, v in list(val.items())[:3])
                    if len(preview) > 60:
                        preview = preview[:57] + "..."
                    self._detail_line(
                        f"[cyan]{rich_escape(str(key))}[/cyan]: {{{rich_escape(preview)}}}",
                        in_tg,
                    )
                elif val is None:
                    continue
                else:
                    val_str = str(val)
                    if len(val_str) > 60:
                        val_str = val_str[:57] + "..."
                    self._detail_line(
                        f"[cyan]{rich_escape(str(key))}[/cyan]: {rich_escape(val_str)}",
                        in_tg,
                    )
            return

        if isinstance(data, list):
            if not data:
                self._detail_line("[dim]\\[leeg][/dim]", in_tg)
                return
            # Lijst: toon items compact
            for i, item in enumerate(data[:max_lines]):
                if isinstance(item, dict):
                    # Toon platte dict items als 1-regel samenvatting
                    parts = []
                    for k, v in list(item.items())[:4]:
                        vs = str(v) if v is not None else "null"
                        if len(vs) > 25:
                            vs = vs[:22] + "..."
                        parts.append(f"[cyan]{rich_escape(str(k))}[/cyan]={rich_escape(vs)}")
                    self._detail_line(f"[dim]{i + 1}.[/dim] {', '.join(parts)}", in_tg)
                else:
                    self._detail_line(f"[dim]{i + 1}.[/dim] {rich_escape(str(item)[:80])}", in_tg)
            if len(data) > max_lines:
                self._detail_line(f"[dim]... +{len(data) - max_lines} items[/dim]", in_tg)
            return

        # Fallback: gewoon als tekst
        self._detail_line(f"[dim]{rich_escape(str(data)[:200])}[/dim]", in_tg)

    def _render_generic(self, tool_name: str, args: dict, result: str, in_tg: bool) -> None:
        # Korte args preview
        arg_parts = []
        for k, v in list(args.items())[:3]:
            sv = str(v)
            if len(sv) > 30:
                sv = sv[:27] + "..."
            arg_parts.append(f"{k}={sv}")
        args_str = ", ".join(arg_parts) if arg_parts else ""

        # Gebruik bekende labels of val terug op tool naam
        label, color = self._TOOL_LABELS.get(tool_name, (tool_name, "bold white"))
        self._tool_header(label, color, rich_escape(args_str), in_tg)

        if result:
            self._render_structured_output(result, in_tg)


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
