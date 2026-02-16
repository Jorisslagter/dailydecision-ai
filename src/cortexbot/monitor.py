"""Live activity monitor voor CortexBot.

Toont een auto-refresh dashboard met Rich Live:
- Recente cycles (taken)
- Budget gebruik
- Actieve sessies
- Audit events
- Geheugen statistieken
- Errors
- Purpose runs
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from rich.columns import Columns
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cortexbot.store.database import Database


async def fetch_monitor_data(db: Database) -> dict[str, Any]:
    """Haal alle monitor data op uit de database in een enkele pass."""
    today = date.today().isoformat()
    now = datetime.utcnow()
    last_hour = (now - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    last_24h = (now - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")

    # Cycles
    recent_cycles = await db.query(
        "cycles", order_by="started_at DESC", limit=8,
    )
    cycle_count_today = await db.count("cycles", "started_at >= ?", (today,))
    cycle_success_today = await db.count(
        "cycles", "started_at >= ? AND success = 1", (today,),
    )

    # Budget
    budget_rows = await db.query("budget_log", where="date = ?", params=(today,))
    daily_tokens = sum(r["tokens_used"] for r in budget_rows)
    daily_cost = sum(r.get("cost_usd", 0) or 0 for r in budget_rows)

    # Tier breakdown
    tier_tokens: dict[str, int] = {}
    for r in budget_rows:
        tier = r.get("tier", "?")
        tier_tokens[tier] = tier_tokens.get(tier, 0) + r["tokens_used"]

    # Sessies
    active_sessions = await db.query(
        "sessions", where="status = 'active'", order_by="last_active DESC", limit=5,
    )
    session_count = await db.count("sessions", "status = 'active'")

    # Audit events (laatste uur)
    audit_events = await db.query(
        "audit_log", order_by="timestamp DESC", limit=10,
    )

    # Geheugen
    memory_short = await db.count("memories", "layer = 'short_term'")
    memory_long = await db.count("memories", "layer = 'long_term'")
    memory_total = memory_short + memory_long

    # Insights
    insight_count = 0
    try:
        insight_count = await db.count("insights")
    except Exception:
        pass

    # Errors (laatste 24u)
    recent_errors: list[dict] = []
    try:
        recent_errors = await db.query(
            "error_log",
            where="timestamp >= ?",
            params=(last_24h,),
            order_by="timestamp DESC",
            limit=5,
        )
    except Exception:
        pass
    error_count_24h = 0
    try:
        error_count_24h = await db.count("error_log", "timestamp >= ?", (last_24h,))
    except Exception:
        pass

    # Purpose runs (vandaag)
    purpose_runs: list[dict] = []
    try:
        purpose_runs = await db.query(
            "purpose_runs",
            where="triggered_at >= ?",
            params=(today,),
            order_by="triggered_at DESC",
            limit=8,
        )
    except Exception:
        pass

    # Purpose state
    purpose_states: list[dict] = []
    try:
        purpose_states = await db.query("purpose_state")
    except Exception:
        pass

    # Strategies
    strategies: list[dict] = []
    try:
        strategies = await db.query(
            "strategies", order_by="total_uses DESC", limit=5,
        )
    except Exception:
        pass

    return {
        "recent_cycles": recent_cycles,
        "cycle_count_today": cycle_count_today,
        "cycle_success_today": cycle_success_today,
        "daily_tokens": daily_tokens,
        "daily_cost": daily_cost,
        "tier_tokens": tier_tokens,
        "budget_rows": budget_rows,
        "active_sessions": active_sessions,
        "session_count": session_count,
        "audit_events": audit_events,
        "memory_short": memory_short,
        "memory_long": memory_long,
        "memory_total": memory_total,
        "insight_count": insight_count,
        "recent_errors": recent_errors,
        "error_count_24h": error_count_24h,
        "purpose_runs": purpose_runs,
        "purpose_states": purpose_states,
        "strategies": strategies,
    }


def render_dashboard(data: dict[str, Any], settings: Any) -> Table:
    """Bouw het volledige dashboard als Rich renderable."""
    grid = Table.grid(padding=(0, 1))
    grid.add_column(ratio=1)

    # --- Rij 1: Cycles + Budget ---
    cycles_panel = _render_cycles(data)
    budget_panel = _render_budget(data, settings)
    row1 = Columns([cycles_panel, budget_panel], equal=True, expand=True)
    grid.add_row(row1)

    # --- Rij 2: Sessies + Geheugen ---
    sessions_panel = _render_sessions(data)
    memory_panel = _render_memory(data)
    row2 = Columns([sessions_panel, memory_panel], equal=True, expand=True)
    grid.add_row(row2)

    # --- Rij 3: Errors + Purposes ---
    errors_panel = _render_errors(data)
    purposes_panel = _render_purposes(data)
    row3 = Columns([errors_panel, purposes_panel], equal=True, expand=True)
    grid.add_row(row3)

    # --- Rij 4: Audit log (volle breedte) ---
    audit_panel = _render_audit(data)
    grid.add_row(audit_panel)

    # --- Rij 5: Strategies (volle breedte) ---
    strategies_panel = _render_strategies(data)
    grid.add_row(strategies_panel)

    return grid


def _render_cycles(data: dict[str, Any]) -> Panel:
    """Recente cycles panel."""
    lines: list[str] = []
    today_count = data["cycle_count_today"]
    today_success = data["cycle_success_today"]
    rate = (today_success / today_count * 100) if today_count > 0 else 0

    lines.append(
        f"  Vandaag: [bold]{today_count}[/bold] cycles  "
        f"[green]{today_success}[/green] succes  "
        f"[dim]({rate:.0f}%)[/dim]"
    )
    lines.append("")

    for cycle in data["recent_cycles"][:6]:
        success = cycle.get("success", 0)
        icon = "[green]OK[/green]" if success else "[red]FAIL[/red]"
        strategy = cycle.get("strategy", "?")[:12]
        tier = cycle.get("tier", "?")
        tokens = cycle.get("tokens_used", 0)
        duration = cycle.get("duration_ms", 0)
        iters = cycle.get("iterations", 0)
        desc = (cycle.get("task_description") or "")[:35]
        if len(cycle.get("task_description") or "") > 35:
            desc += "..."

        started = _format_time(cycle.get("started_at", ""))
        duration_str = f"{duration / 1000:.1f}s" if duration else "?"

        lines.append(
            f"  {icon}  [dim]{started}[/dim]  "
            f"{desc}"
        )
        lines.append(
            f"      [dim]{strategy} / {tier} / {iters} iters / "
            f"{tokens:,} tok / {duration_str}[/dim]"
        )

    if not data["recent_cycles"]:
        lines.append("  [dim]Geen recente cycles[/dim]")

    return Panel(
        "\n".join(lines),
        title="[bold dim]CYCLES[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_budget(data: dict[str, Any], settings: Any) -> Panel:
    """Budget gebruik panel."""
    lines: list[str] = []

    daily_tokens = data["daily_tokens"]
    daily_cost = data["daily_cost"]
    budget_usd = getattr(settings, "daily_budget_usd", 0) or 0
    token_budget = getattr(settings, "daily_token_budget", 0)

    # Budget bar
    if budget_usd > 0:
        pct = min(daily_cost / budget_usd * 100, 100) if budget_usd else 0
        bar = _progress_bar(pct)
        lines.append(f"  Kosten    {bar}  ${daily_cost:.4f} / ${budget_usd:.2f}")
    else:
        pct = min(daily_tokens / token_budget * 100, 100) if token_budget else 0
        bar = _progress_bar(pct)
        lines.append(f"  Tokens    {bar}  {daily_tokens:,} / {token_budget:,}")

    lines.append("")

    # Tier breakdown
    lines.append("  [dim]Per tier:[/dim]")
    for tier, tokens in sorted(data["tier_tokens"].items()):
        lines.append(f"    {tier:<8} [bold]{tokens:,}[/bold] tokens")

    if not data["tier_tokens"]:
        lines.append("    [dim]nog geen gebruik[/dim]")

    # Aantal API calls vandaag
    lines.append("")
    lines.append(f"  API calls: [bold]{len(data['budget_rows'])}[/bold] vandaag")

    return Panel(
        "\n".join(lines),
        title="[bold dim]BUDGET[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_sessions(data: dict[str, Any]) -> Panel:
    """Actieve sessies panel."""
    lines: list[str] = []
    lines.append(f"  Actief: [bold]{data['session_count']}[/bold] sessies")
    lines.append("")

    for session in data["active_sessions"]:
        sid = session.get("id", "?")[:16]
        source = session.get("source", "?")
        msgs = session.get("message_count", 0)
        tokens = session.get("token_count", 0)
        last = _format_time(session.get("last_active", ""))
        compactions = session.get("compaction_count", 0)

        lines.append(
            f"  [bold]{sid}[/bold]  [dim]{source}[/dim]"
        )
        lines.append(
            f"    {msgs} msgs  {tokens:,} tok  "
            f"{compactions} compactions  [dim]{last}[/dim]"
        )

    if not data["active_sessions"]:
        lines.append("  [dim]Geen actieve sessies[/dim]")

    return Panel(
        "\n".join(lines),
        title="[bold dim]SESSIONS[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_memory(data: dict[str, Any]) -> Panel:
    """Geheugen statistieken panel."""
    lines: list[str] = []

    lines.append(f"  Totaal: [bold]{data['memory_total']}[/bold] herinneringen")
    lines.append(f"    Short-term: [yellow]{data['memory_short']}[/yellow]")
    lines.append(f"    Long-term:  [green]{data['memory_long']}[/green]")
    lines.append("")
    lines.append(f"  Insights: [bold]{data['insight_count']}[/bold] opgeslagen")

    return Panel(
        "\n".join(lines),
        title="[bold dim]MEMORY[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_errors(data: dict[str, Any]) -> Panel:
    """Recente errors panel."""
    lines: list[str] = []
    count = data["error_count_24h"]

    if count == 0:
        lines.append("  [green]Geen errors in de laatste 24 uur[/green]")
    else:
        color = "red" if count >= 5 else "yellow"
        lines.append(f"  [{color}]{count}[/{color}] errors in de laatste 24 uur")
        lines.append("")

        for err in data["recent_errors"][:4]:
            ts = _format_time(err.get("timestamp", ""))
            subsystem = err.get("subsystem", "?")
            error_type = err.get("error_type", "?")
            msg = (err.get("message") or "")[:50]
            resolved = " [green]resolved[/green]" if err.get("resolved") else ""

            lines.append(f"  [red]{error_type}[/red]  [dim]{ts}[/dim]{resolved}")
            lines.append(f"    [dim]{subsystem}:[/dim] {msg}")

    return Panel(
        "\n".join(lines),
        title="[bold dim]ERRORS (24h)[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_purposes(data: dict[str, Any]) -> Panel:
    """Purpose status en recente runs."""
    lines: list[str] = []

    # Status overzicht
    states = data["purpose_states"]
    active = sum(1 for s in states if s.get("status") == "active")
    running = sum(1 for s in states if s.get("is_running"))
    total_runs = sum(s.get("runs_today", 0) for s in states)

    lines.append(
        f"  [bold]{active}[/bold] active  "
        f"[cyan]{running}[/cyan] running  "
        f"[dim]{total_runs} runs vandaag[/dim]"
    )
    lines.append("")

    # Recente runs
    for run in data["purpose_runs"][:5]:
        success = run.get("success", 0)
        icon = "[green]OK[/green]" if success else "[red]FAIL[/red]"
        pid = run.get("purpose_id", "?")[:20]
        ts = _format_time(run.get("triggered_at", ""))
        tokens = run.get("tokens_used", 0)

        lines.append(f"  {icon}  [bold]{pid}[/bold]  [dim]{ts}  {tokens:,} tok[/dim]")

    if not data["purpose_runs"]:
        lines.append("  [dim]Geen runs vandaag[/dim]")

    return Panel(
        "\n".join(lines),
        title="[bold dim]PURPOSES[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_audit(data: dict[str, Any]) -> Panel:
    """Audit log panel."""
    lines: list[str] = []

    for event in data["audit_events"][:8]:
        ts = _format_time(event.get("timestamp", ""))
        event_type = event.get("event_type", "?")
        agent = event.get("agent_profile", "")
        risk = event.get("risk_level", "")

        risk_str = ""
        if risk:
            risk_color = {"critical": "red", "high": "red", "medium": "yellow"}.get(risk, "dim")
            risk_str = f"  [{risk_color}]{risk}[/{risk_color}]"

        agent_str = f"  [dim]{agent}[/dim]" if agent else ""

        lines.append(
            f"  [dim]{ts}[/dim]  [bold]{event_type}[/bold]{agent_str}{risk_str}"
        )

    if not data["audit_events"]:
        lines.append("  [dim]Geen audit events[/dim]")

    return Panel(
        "\n".join(lines),
        title="[bold dim]AUDIT LOG[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


def _render_strategies(data: dict[str, Any]) -> Panel:
    """Strategie prestaties panel."""
    lines: list[str] = []

    for strat in data["strategies"]:
        name = strat.get("name", "?")
        uses = strat.get("total_uses", 0)
        successes = strat.get("total_successes", 0)
        ema = strat.get("ema_score", 0)
        weight = strat.get("weight", 1.0)
        rate = (successes / uses * 100) if uses > 0 else 0

        ema_color = "green" if ema >= 0.6 else "yellow" if ema >= 0.4 else "red"

        lines.append(
            f"  {name:<16} "
            f"[bold]{uses}[/bold] uses  "
            f"[green]{successes}[/green] success ({rate:.0f}%)  "
            f"EMA=[{ema_color}]{ema:.2f}[/{ema_color}]  "
            f"weight={weight:.2f}"
        )

    if not data["strategies"]:
        lines.append("  [dim]Geen strategiedata[/dim]")

    return Panel(
        "\n".join(lines),
        title="[bold dim]STRATEGIES[/bold dim]",
        border_style="bright_black",
        padding=(0, 1),
    )


# --- Helpers ---


def _progress_bar(pct: float, width: int = 20) -> str:
    """Render een tekst-progressbar met kleur."""
    filled = int(pct / 100 * width)
    filled = max(0, min(width, filled))
    empty = width - filled

    if pct >= 90:
        color = "red"
    elif pct >= 70:
        color = "yellow"
    else:
        color = "green"

    return f"[{color}]{'#' * filled}[/{color}][bright_black]{'-' * empty}[/bright_black] {pct:.0f}%"


def _format_time(ts_str: str) -> str:
    """Formatteer een timestamp naar een leesbaar tijdstip."""
    if not ts_str:
        return "?"
    try:
        dt = datetime.fromisoformat(ts_str)
        now = datetime.utcnow()
        diff = now - dt
        secs = diff.total_seconds()

        if secs < 0:
            # Tijdzone mismatch -- toon absoluut tijdstip
            return dt.strftime("%H:%M:%S")
        elif secs < 60:
            return f"{int(secs)}s geleden"
        elif secs < 3600:
            return f"{int(secs / 60)}m geleden"
        elif secs < 86400:
            return f"{int(secs / 3600)}h geleden"
        else:
            return dt.strftime("%d-%m %H:%M")
    except (ValueError, TypeError):
        return ts_str[:16] if len(ts_str) > 16 else ts_str
