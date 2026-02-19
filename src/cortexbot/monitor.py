"""Live activity monitor voor CortexBot.

Toont een auto-refresh dashboard met Rich Live:
- System resources (CPU, geheugen) met sparkline grafieken
- Brain state (hormonaal systeem, mood)
- Agents (profiles, trust levels, connecties)
- Recente cycles (taken) met sparklines
- Budget gebruik
- Actieve sessies
- Geheugen met visuele representaties
- Audit events, errors, purposes, strategies
"""

from __future__ import annotations

import json
import os
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import psutil
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cortexbot.store.database import Database


# ---------------------------------------------------------------------------
# Sparkline / gauge helpers
# ---------------------------------------------------------------------------

_SPARK = " _.-:=+*#@"
_SPARK_BLOCK = "▁▂▃▄▅▆▇█"


def _sparkline(values: list[int | float], width: int = 20) -> str:
    if not values:
        return " " * width
    mx = max(values) or 1
    return "".join(
        _SPARK[min(len(_SPARK) - 1, round(v / mx * (len(_SPARK) - 1)))] if mx > 0 else " "
        for v in values
    )


def _block_spark(values: list[float], width: int = 30, max_val: float = 0) -> str:
    """Sparkline met Unicode block characters.

    max_val > 0: absolute schaal (bv. 100 voor percentages).
    max_val == 0: relatieve schaal (hoogste waarde = vol).
    """
    if not values:
        return " " * width
    vals = list(values)[-width:]
    mx = max_val if max_val > 0 else (max(vals) if max(vals) > 0 else 1)
    return "".join(
        _SPARK_BLOCK[min(len(_SPARK_BLOCK) - 1, round(v / mx * (len(_SPARK_BLOCK) - 1)))]
        for v in vals
    )


def _gauge(value: float, width: int = 10) -> str:
    filled = max(0, min(width, round(value * width)))
    empty = width - filled
    if value >= 0.7:
        c = "bold green"
    elif value >= 0.4:
        c = "yellow"
    else:
        c = "red"
    return f"[{c}]{'|' * filled}[/{c}][bright_black]{'.' * empty}[/bright_black]"


def _bar(pct: float, width: int = 16) -> str:
    filled = max(0, min(width, int(pct / 100 * width)))
    empty = width - filled
    c = "red" if pct >= 90 else ("yellow" if pct >= 70 else "green")
    return f"[{c}]{'#' * filled}[/{c}][bright_black]{'-' * empty}[/bright_black]"


def _ftime(ts_str: str) -> str:
    if not ts_str:
        return "?"
    try:
        dt = datetime.fromisoformat(ts_str)
        secs = (datetime.utcnow() - dt).total_seconds()
        if secs < 0:
            return dt.strftime("%H:%M")
        if secs < 60:
            return f"{int(secs)}s"
        if secs < 3600:
            return f"{int(secs / 60)}m"
        if secs < 86400:
            return f"{int(secs / 3600)}h"
        return dt.strftime("%d-%m %H:%M")
    except (ValueError, TypeError):
        return ts_str[:10]


# ---------------------------------------------------------------------------
# Resource tracking
# ---------------------------------------------------------------------------


class ResourceTracker:
    """Rolling history van CPU en geheugen voor CortexBot proces + systeem."""

    def __init__(self, max_samples: int = 60) -> None:
        self.cpu_history: deque[float] = deque(maxlen=max_samples)
        self.mem_history: deque[float] = deque(maxlen=max_samples)
        self.sys_cpu_history: deque[float] = deque(maxlen=max_samples)
        self.sys_mem_history: deque[float] = deque(maxlen=max_samples)
        self._process: psutil.Process | None = None
        self._init_process()

    def _init_process(self) -> None:
        """Zoek het CortexBot serve/chat proces, of gebruik monitor proces."""
        try:
            for proc in psutil.process_iter(["pid", "cmdline"]):
                try:
                    cmdline = " ".join(proc.info.get("cmdline") or [])
                    if "cortexbot" in cmdline and ("serve" in cmdline or "chat" in cmdline):
                        self._process = psutil.Process(proc.pid)
                        self._process.cpu_percent()
                        return
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self._process = psutil.Process(os.getpid())
            self._process.cpu_percent()
        except Exception:
            self._process = None

    def sample(self) -> dict[str, Any]:
        """Neem een sample en geef huidige waarden terug."""
        result: dict[str, Any] = {
            "proc_cpu": 0.0,
            "proc_mem_mb": 0.0,
            "sys_cpu": 0.0,
            "sys_mem_pct": 0.0,
            "sys_mem_used_gb": 0.0,
            "sys_mem_total_gb": 0.0,
            "proc_pid": 0,
            "proc_threads": 0,
        }

        # Systeem
        try:
            result["sys_cpu"] = psutil.cpu_percent(interval=0)
            self.sys_cpu_history.append(result["sys_cpu"])
            vm = psutil.virtual_memory()
            result["sys_mem_pct"] = vm.percent
            result["sys_mem_used_gb"] = vm.used / (1024**3)
            result["sys_mem_total_gb"] = vm.total / (1024**3)
            self.sys_mem_history.append(vm.percent)
        except Exception:
            pass

        # Proces
        if self._process:
            try:
                result["proc_pid"] = self._process.pid
                result["proc_cpu"] = self._process.cpu_percent()
                result["proc_threads"] = self._process.num_threads()
                mem = self._process.memory_info()
                result["proc_mem_mb"] = mem.rss / (1024**2)
                self.cpu_history.append(result["proc_cpu"])
                self.mem_history.append(result["proc_mem_mb"])
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self._process = None
                self._init_process()

        return result


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------


async def fetch_monitor_data(db: Database) -> dict[str, Any]:
    """Haal alle monitor data op uit de database in een enkele pass."""
    today = date.today().isoformat()
    now = datetime.utcnow()
    last_24h = (now - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")

    recent_cycles = await db.query("cycles", order_by="started_at DESC", limit=50)
    cycle_count_today = await db.count("cycles", "started_at >= ?", (today,))
    cycle_success_today = await db.count(
        "cycles", "started_at >= ? AND success = 1", (today,)
    )

    # Cycles per uur (24h)
    cycle_hourly: dict[int, int] = {}
    for c in recent_cycles:
        try:
            started = datetime.fromisoformat(c.get("started_at", ""))
            diff_h = (now - started).total_seconds() / 3600
            if 0 <= diff_h < 24:
                cycle_hourly[int(diff_h)] = cycle_hourly.get(int(diff_h), 0) + 1
        except (ValueError, TypeError):
            pass

    # Budget
    budget_rows = await db.query("budget_log", where="date = ?", params=(today,))
    daily_tokens = sum(r["tokens_used"] for r in budget_rows)
    daily_cost = sum(r.get("cost_usd", 0) or 0 for r in budget_rows)

    tier_tokens: dict[str, int] = {}
    model_tokens: dict[str, int] = {}
    model_cost: dict[str, float] = {}
    for r in budget_rows:
        tier = r.get("tier", "?")
        tier_tokens[tier] = tier_tokens.get(tier, 0) + r["tokens_used"]
        mdl = r.get("model") or "unknown"
        model_tokens[mdl] = model_tokens.get(mdl, 0) + r["tokens_used"]
        model_cost[mdl] = model_cost.get(mdl, 0.0) + (r.get("cost_usd") or 0.0)

    budget_hourly: dict[int, float] = {}
    for r in budget_rows:
        try:
            ts = datetime.fromisoformat(r.get("timestamp", ""))
            budget_hourly[ts.hour] = budget_hourly.get(ts.hour, 0) + (
                r.get("cost_usd", 0) or 0
            )
        except (ValueError, TypeError):
            pass

    # Sessies
    active_sessions = await db.query(
        "sessions",
        where="status = 'active'",
        order_by="last_active DESC",
        limit=5,
    )
    session_count = await db.count("sessions", "status = 'active'")

    # Audit
    audit_events = await db.query("audit_log", order_by="timestamp DESC", limit=8)
    audit_by_agent: dict[str, int] = {}
    for evt in audit_events:
        agent = evt.get("agent_profile", "")
        if agent:
            audit_by_agent[agent] = audit_by_agent.get(agent, 0) + 1

    # Geheugen
    memory_short = await db.count("memories", "layer = 'short_term'")
    memory_long = await db.count("memories", "layer = 'long_term'")

    importance_bins = {"high": 0, "med": 0, "low": 0}
    memory_all: list[dict] = []
    try:
        memory_all = await db.query("memories", order_by="created_at DESC")
    except Exception:
        pass
    for m in memory_all:
        imp = m.get("importance", 0.5)
        if imp >= 0.7:
            importance_bins["high"] += 1
        elif imp >= 0.4:
            importance_bins["med"] += 1
        else:
            importance_bins["low"] += 1

    memory_top = sorted(
        memory_all, key=lambda m: m.get("access_count", 0), reverse=True
    )[:3]

    memory_hourly: dict[int, int] = {}
    for m in memory_all:
        try:
            created = datetime.fromisoformat(m.get("created_at", ""))
            diff_h = (now - created).total_seconds() / 3600
            if 0 <= diff_h < 24:
                memory_hourly[int(diff_h)] = memory_hourly.get(int(diff_h), 0) + 1
        except (ValueError, TypeError):
            pass

    insight_count = 0
    try:
        insight_count = await db.count("insights")
    except Exception:
        pass

    # Errors
    recent_errors: list[dict] = []
    error_count_24h = 0
    try:
        recent_errors = await db.query(
            "error_log",
            where="timestamp >= ?",
            params=(last_24h,),
            order_by="timestamp DESC",
            limit=3,
        )
        error_count_24h = await db.count("error_log", "timestamp >= ?", (last_24h,))
    except Exception:
        pass

    # Purposes
    purpose_runs: list[dict] = []
    purpose_states: list[dict] = []
    try:
        purpose_runs = await db.query(
            "purpose_runs",
            where="triggered_at >= ?",
            params=(today,),
            order_by="triggered_at DESC",
            limit=5,
        )
    except Exception:
        pass
    try:
        purpose_states = await db.query("purpose_state")
    except Exception:
        pass

    # Strategies
    strategies: list[dict] = []
    try:
        strategies = await db.query("strategies", order_by="total_uses DESC", limit=5)
    except Exception:
        pass

    # Hormonal
    hormonal_levels: dict[str, float] = {}
    hormonal_history: list[dict] = []
    try:
        rows = await db.query("hormonal_state")
        for r in rows:
            hormonal_levels[r["hormone"]] = r["level"]
    except Exception:
        pass
    try:
        hormonal_history = await db.query(
            "hormonal_history", order_by="created_at DESC", limit=10
        )
    except Exception:
        pass

    # Agents config
    agents_config: dict[str, Any] = {}
    connections_config: list[dict] = []
    try:
        from cortexbot.config import settings as _s

        config_path = Path(_s.connections_config_path)
        if config_path.exists():
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            agents_config = raw.get("agents", {})
            connections_config = raw.get("connections", [])
    except Exception:
        pass

    return {
        "recent_cycles": recent_cycles,
        "cycle_count_today": cycle_count_today,
        "cycle_success_today": cycle_success_today,
        "cycle_hourly": cycle_hourly,
        "daily_tokens": daily_tokens,
        "daily_cost": daily_cost,
        "tier_tokens": tier_tokens,
        "model_tokens": model_tokens,
        "model_cost": model_cost,
        "budget_rows": budget_rows,
        "budget_hourly": budget_hourly,
        "active_sessions": active_sessions,
        "session_count": session_count,
        "audit_events": audit_events,
        "audit_by_agent": audit_by_agent,
        "memory_short": memory_short,
        "memory_long": memory_long,
        "memory_total": memory_short + memory_long,
        "importance_bins": importance_bins,
        "memory_top_accessed": memory_top,
        "memory_hourly": memory_hourly,
        "insight_count": insight_count,
        "recent_errors": recent_errors,
        "error_count_24h": error_count_24h,
        "purpose_runs": purpose_runs,
        "purpose_states": purpose_states,
        "strategies": strategies,
        "hormonal_levels": hormonal_levels,
        "hormonal_history": hormonal_history,
        "agents_config": agents_config,
        "connections_config": connections_config,
    }


# ---------------------------------------------------------------------------
# Status block (compact, voor serve mode)
# ---------------------------------------------------------------------------


def render_status_block(data: dict[str, Any], settings: Any) -> Panel:
    """Compact periodiek statusblok (2-3 regels) voor serve mode."""
    lines: list[str] = []

    cc = data["cycle_count_today"]
    cs = data["cycle_success_today"]
    rate = (cs / cc * 100) if cc > 0 else 0
    dc = data["daily_cost"]
    budget = getattr(settings, "daily_budget_usd", 0) or 0
    if budget > 0:
        pct = min(dc / budget * 100, 100)
        lines.append(
            f"  Cycles: [bold]{cc}[/bold] ({rate:.0f}%)  |  "
            f"Budget: {_bar(pct, 10)} ${dc:.2f}/${budget:.2f}"
        )
    else:
        lines.append(f"  Cycles: [bold]{cc}[/bold] ({rate:.0f}%)  |  Budget: ${dc:.2f}")

    sc = data["session_count"]
    ms, ml = data["memory_short"], data["memory_long"]
    ec = data["error_count_24h"]
    err = f"[red]{ec}[/red]" if ec > 0 else "[green]0[/green]"
    lines.append(f"  Sessies: {sc}  |  Mem: {ms}S+{ml}L  |  Err: {err}")

    return Panel(
        "\n".join(lines),
        title="[bold dim]STATUS[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


# ---------------------------------------------------------------------------
# Full dashboard
# ---------------------------------------------------------------------------


def render_dashboard(
    data: dict[str, Any],
    settings: Any,
    resource_data: dict[str, Any] | None = None,
    tracker: ResourceTracker | None = None,
) -> Table:
    """Bouw het volledige dashboard als Rich renderable (3 rijen, 2 kolommen)."""
    grid = Table.grid(padding=0)
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)

    # Rij 1: Resources/Brain + Agents
    grid.add_row(
        _render_brain(data, resource_data, tracker), _render_agents(data)
    )
    # Rij 2: Cycles + Budget
    grid.add_row(_render_cycles(data), _render_budget(data, settings))
    # Rij 3: Activity + Status
    grid.add_row(_render_activity(data), _render_status(data))

    return grid


# ---------------------------------------------------------------------------
# Panel renderers (compact)
# ---------------------------------------------------------------------------


def _panel(title: str, lines: list[str]) -> Panel:
    """Maak een compact panel met consistente styling."""
    return Panel(
        "\n".join(lines),
        title=f"[bold dim]{title}[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_brain(
    data: dict[str, Any],
    resource_data: dict[str, Any] | None = None,
    tracker: ResourceTracker | None = None,
) -> Panel:
    """Brain state + system resources."""
    lines: list[str] = []

    # --- System resources ---
    if resource_data and tracker:
        pc = resource_data["proc_cpu"]
        pm = resource_data["proc_mem_mb"]
        sc = resource_data["sys_cpu"]
        sm = resource_data["sys_mem_pct"]
        smg = resource_data["sys_mem_used_gb"]
        stg = resource_data["sys_mem_total_gb"]
        pid = resource_data["proc_pid"]
        thr = resource_data["proc_threads"]

        # Label: welk proces tracken we?
        is_self = pid == os.getpid()
        plabel = "monitor" if is_self else "cortex"

        # CPU grafiek (absoluut 0-100%)
        cpu_spark = _block_spark(list(tracker.cpu_history), width=24, max_val=100)
        sys_cpu_spark = _block_spark(list(tracker.sys_cpu_history), width=24, max_val=100)
        lines.append(
            f"[bold]CPU[/bold] {plabel}:[cyan]{pc:5.1f}%[/cyan] "
            f"sys:[yellow]{sc:5.1f}%[/yellow] "
            f"[dim]pid:{pid} thr:{thr}[/dim]"
        )
        lines.append(f"  [cyan]{cpu_spark}[/cyan] [dim]{plabel}[/dim]")
        lines.append(f"  [yellow]{sys_cpu_spark}[/yellow] [dim]systeem[/dim]")

        # Memory grafiek (proc relatief, sys absoluut 0-100%)
        mem_spark = _block_spark(list(tracker.mem_history), width=24)
        sys_mem_spark = _block_spark(list(tracker.sys_mem_history), width=24, max_val=100)
        lines.append(
            f"[bold]MEM[/bold] {plabel}:[cyan]{pm:5.0f}MB[/cyan] "
            f"sys:[yellow]{smg:.1f}/{stg:.1f}GB ({sm:.0f}%)[/yellow]"
        )
        lines.append(f"  [cyan]{mem_spark}[/cyan] [dim]{plabel}[/dim]")
        lines.append(f"  [yellow]{sys_mem_spark}[/yellow] [dim]systeem[/dim]")

    # --- Hormonal state ---
    levels = data.get("hormonal_levels", {})
    history = data.get("hormonal_history", [])

    if levels:
        mood = history[0].get("mood", "?") if history else "?"
        lines.append(f"[bold]Mood[/bold]: {mood}")

        hormones = [
            ("DOP", "dopamine"),
            ("SER", "serotonine"),
            ("NOR", "noradrenaline"),
            ("COR", "cortisol"),
            ("OXY", "oxytocine"),
            ("END", "endorfine"),
        ]
        for i in range(0, len(hormones), 2):
            parts = []
            for abbr, key in hormones[i : i + 2]:
                lvl = levels.get(key, 0.0)
                g = _gauge(lvl, width=8)
                parts.append(f"{abbr} {g} {lvl:.1f}")
            lines.append("  ".join(parts))
    elif not resource_data:
        lines.append("[dim]Geen data (start serve mode)[/dim]")

    return _panel("BRAIN", lines)


def _render_agents(data: dict[str, Any]) -> Panel:
    agents = data.get("agents_config", {})
    connections = data.get("connections_config", [])
    audit_by = data.get("audit_by_agent", {})
    lines: list[str] = []

    if not agents:
        lines.append("[dim]Geen agent config[/dim]")
        return _panel("AGENTS", lines)

    # Connection mapping
    agent_conns: dict[str, list[str]] = {}
    for conn in connections:
        a = conn.get("agent", "")
        icon = "[green]on[/green]" if conn.get("enabled") else "[red]off[/red]"
        agent_conns.setdefault(a, []).append(f"{conn['id']}({icon})")

    tc = {"owner": "green", "trusted": "yellow", "external": "red"}

    for name, prof in agents.items():
        trust = prof.get("trust_level", "?")
        perm = prof.get("permission_level", "?")
        color = tc.get(trust, "dim")
        act = audit_by.get(name, 0)
        act_s = f" [cyan]{act}ev[/cyan]" if act > 0 else ""
        conns = agent_conns.get(name, [])
        conn_s = f" [dim]{','.join(conns)}[/dim]" if conns else ""
        max_iter = prof.get("max_iterations", 0)
        lines.append(
            f"[bold]{name:<8}[/bold] [{color}]{trust:<8}[/{color}] "
            f"[dim]{perm}[/dim]{act_s}{conn_s}"
        )
        # Details regel: spawn, limieten, blocked tools
        details = []
        spawn = prof.get("can_spawn_agents", [])
        if spawn:
            details.append(f"spawn:{','.join(spawn[:3])}")
        details.append(f"max:{max_iter}")
        blocked = prof.get("blocked_tools", [])
        if blocked:
            details.append(f"blocked:{','.join(b[:8] for b in blocked[:2])}")
        contact = prof.get("can_contact", [])
        if contact:
            details.append(f"contact:{','.join(contact[:3])}")
        lines.append(f"  [dim]{' | '.join(details)}[/dim]")

    return _panel("AGENTS", lines)


def _render_cycles(data: dict[str, Any]) -> Panel:
    lines: list[str] = []
    cc = data["cycle_count_today"]
    cs = data["cycle_success_today"]
    rate = (cs / cc * 100) if cc > 0 else 0

    # Sparkline
    hourly = data.get("cycle_hourly", {})
    spark = ""
    if hourly:
        vals = [hourly.get(h, 0) for h in range(23, -1, -1)]
        spark = f"  [cyan]{_sparkline(vals)}[/cyan]"

    lines.append(f"[bold]{cc}[/bold] cycles  [green]{cs}[/green] ok ({rate:.0f}%){spark}")

    for cycle in data["recent_cycles"][:4]:
        ok = "[green]OK[/green]" if cycle.get("success") else "[red]FL[/red]"
        strat = (cycle.get("strategy") or "?")[:8]
        tier = cycle.get("tier", "?")
        tok = cycle.get("tokens_used", 0)
        iters = cycle.get("iterations", 0)
        desc = (cycle.get("task_description") or "")[:28]
        if len(cycle.get("task_description") or "") > 28:
            desc += ".."
        ts = _ftime(cycle.get("started_at", ""))
        lines.append(
            f"{ok} [dim]{ts:>4}[/dim] {desc} "
            f"[dim]{strat}/{tier}/{iters}it/{tok:,}t[/dim]"
        )

    if not data["recent_cycles"]:
        lines.append("[dim]Geen recente cycles[/dim]")

    return _panel("CYCLES", lines)


def _render_budget(data: dict[str, Any], settings: Any) -> Panel:
    lines: list[str] = []
    dc = data["daily_cost"]
    dt = data["daily_tokens"]
    budget_usd = getattr(settings, "daily_budget_usd", 0) or 0
    token_budget = getattr(settings, "daily_token_budget", 0)

    if budget_usd > 0:
        pct = min(dc / budget_usd * 100, 100)
        lines.append(f"Kosten {_bar(pct)} ${dc:.4f}/${budget_usd:.2f}")
    else:
        pct = min(dt / token_budget * 100, 100) if token_budget else 0
        lines.append(f"Tokens {_bar(pct)} {dt:,}/{token_budget:,}")

    # Sparkline per uur
    bh = data.get("budget_hourly", {})
    if bh:
        vals = [bh.get(h, 0) for h in range(24)]
        lines.append(f"[yellow]{_sparkline(vals)}[/yellow] [dim]$/uur[/dim]")

    # Tier breakdown (compact: proportionele bar + percentages)
    tt = data["tier_tokens"]
    total = sum(tt.values()) if tt else 0
    tc = {"light": "green", "medium": "yellow", "heavy": "red"}
    if total > 0:
        # Proportionele bar
        bw = 20
        bar_parts = ""
        for t in ["light", "medium", "heavy"]:
            v = tt.get(t, 0)
            w = max(1, round(v / total * bw)) if v > 0 else 0
            bar_parts += f"[{tc[t]}]{'=' * w}[/{tc[t]}]"
        lines.append(f"[{bar_parts}]")
        # Percentages op aparte regel
        pcts = []
        for t in ["light", "medium", "heavy"]:
            v = tt.get(t, 0)
            p = v / total * 100
            pcts.append(f"[{tc[t]}]{t[0].upper()}:{p:.0f}%[/{tc[t]}]")
        lines.append(f"{' '.join(pcts)}  [dim]{len(data['budget_rows'])} calls[/dim]")
    else:
        lines.append(f"[dim]{len(data['budget_rows'])} API calls vandaag[/dim]")

    return _panel("BUDGET", lines)


def _render_activity(data: dict[str, Any]) -> Panel:
    """Gecombineerd panel: Sessions + Errors + Audit."""
    lines: list[str] = []

    # Sessions
    lines.append(f"[bold]Sessions[/bold] {data['session_count']} actief")
    for s in data["active_sessions"][:2]:
        sid = s.get("id", "?")[:10]
        src = s.get("source", "?")
        msgs = s.get("message_count", 0)
        lines.append(f"  {sid} [dim]{src}[/dim] {msgs}msg")

    # Errors
    ec = data["error_count_24h"]
    if ec == 0:
        lines.append("[bold]Errors[/bold] [green]0 (24h)[/green]")
    else:
        c = "red" if ec >= 5 else "yellow"
        lines.append(f"[bold]Errors[/bold] [{c}]{ec} (24h)[/{c}]")
        for err in data["recent_errors"][:2]:
            et = err.get("error_type", "?")
            ts = _ftime(err.get("timestamp", ""))
            lines.append(f"  [red]{et}[/red] [dim]{ts}[/dim]")

    # Audit
    lines.append("[bold]Audit[/bold]")
    for evt in data["audit_events"][:4]:
        ts = _ftime(evt.get("timestamp", ""))
        et = evt.get("event_type", "?")
        agent = evt.get("agent_profile", "")
        agent_s = f" [dim]{agent}[/dim]" if agent else ""
        lines.append(f"  [dim]{ts:>3}[/dim] {et}{agent_s}")

    if not data["audit_events"]:
        lines.append("  [dim]Geen events[/dim]")

    return _panel("ACTIVITY", lines)


def _render_status(data: dict[str, Any]) -> Panel:
    """Gecombineerd panel: Memory + Purposes + Strategies."""
    lines: list[str] = []

    # Memory
    total = data["memory_total"]
    short = data["memory_short"]
    long = data["memory_long"]
    lines.append(
        f"[bold]Memory[/bold] {total} "
        f"([yellow]S:{short}[/yellow] [green]L:{long}[/green])  "
        f"Insights: {data['insight_count']}"
    )

    w = 20
    if total > 0:
        sw = max(1, round(short / total * w))
        lw = w - sw
    else:
        sw = lw = 0
    bins = data.get("importance_bins", {})
    mx = max(bins.values()) if bins and max(bins.values()) > 0 else 1
    parts = []
    for key, color in [("high", "green"), ("med", "yellow"), ("low", "red")]:
        cnt = bins.get(key, 0)
        blen = round(cnt / mx * 6) if cnt > 0 else 0
        parts.append(f"[{color}]{'#' * blen}{cnt}[/{color}]")
    lines.append(
        f"  [yellow]{'=' * sw}[/yellow][green]{'=' * lw}[/green]  "
        f"{' '.join(parts)}"
    )

    # Purposes
    states = data["purpose_states"]
    active = sum(1 for s in states if s.get("status") == "active")
    running = sum(1 for s in states if s.get("is_running"))
    total_runs = sum(s.get("runs_today", 0) for s in states)
    lines.append(
        f"[bold]Purposes[/bold] {active} active  "
        f"[cyan]{running} running[/cyan]  {total_runs} runs"
    )

    for run in data["purpose_runs"][:3]:
        ok = "[green]OK[/green]" if run.get("success") else "[red]FL[/red]"
        pid = (run.get("purpose_id") or "?")[:16]
        ts = _ftime(run.get("triggered_at", ""))
        lines.append(f"  {ok} {pid} [dim]{ts}[/dim]")

    if not data["purpose_runs"]:
        lines.append("  [dim]Geen runs vandaag[/dim]")

    # Strategies
    lines.append("[bold]Strategies[/bold]")
    for s in data["strategies"][:4]:
        name = s.get("name", "?")
        uses = s.get("total_uses", 0)
        ema = s.get("ema_score", 0)
        rate = (s.get("total_successes", 0) / uses * 100) if uses > 0 else 0
        lines.append(f"  {name:<10} {_gauge(ema, 6)} {uses}x {rate:.0f}%")

    if not data["strategies"]:
        lines.append("  [dim]Geen data[/dim]")

    return _panel("STATUS", lines)
