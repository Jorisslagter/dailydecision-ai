"""Typer CLI applicatie voor CortexBot."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer
from loguru import logger
from rich.console import Console

from cortexbot.config import settings

app = typer.Typer(
    name="cortex",
    help="CortexBot - Self-learning AI agent",
    no_args_is_help=True,
)
console = Console()


def _setup_logging() -> None:
    """Configureer loguru logging."""
    log_dir = Path(settings.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()  # Verwijder default handler
    logger.add(
        log_dir / "cortexbot.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
    )
    # Alleen WARNING+ naar stderr in productie
    logger.add(sys.stderr, level="WARNING", format="{level}: {message}")


async def _run_chat(message: str | None = None) -> None:
    """Start het chat systeem."""
    from cortexbot.brain.cortex import Cortex
    from cortexbot.brain.io import CLIAdapter
    from cortexbot.brain.llm import LLMClient
    from cortexbot.bus.queue import MessageBus
    from cortexbot.store.database import Database
    from cortexbot.tools.filesystem import ListDir, ReadFile, WriteFile
    from cortexbot.tools.registry import ToolRegistry
    from cortexbot.tools.shell import ShellExec

    # Initialiseer componenten
    db = Database(settings.db_path)
    await db.connect()

    llm = LLMClient(settings)
    bus = MessageBus()

    workspace = Path(settings.workspace_dir).resolve()

    # Registreer tools
    tools = ToolRegistry()
    tools.register(ReadFile(workspace))
    tools.register(WriteFile(workspace))
    tools.register(ListDir(workspace))
    tools.register(ShellExec(workspace, timeout=settings.sandbox_timeout))

    # Bouw Cortex
    cortex = Cortex(settings, db, llm, bus, tools)
    await cortex.initialize()

    # Registreer message handler
    bus.on_inbound(cortex.handle_message)

    if message:
        # Enkel bericht modus
        from cortexbot.brain.io import TaskParser, OutputFormatter
        parser = TaskParser()
        formatter = OutputFormatter()

        task = parser.parse(message)
        from cortexbot.bus.events import InboundMessage
        msg = InboundMessage(task=task)
        await bus.publish_inbound(msg)

        # Start dispatcher en wacht op response
        dispatch_task = asyncio.create_task(bus.dispatch_inbound())
        try:
            response = await bus.get_outbound(timeout=300)
            formatter.format_response(response)
        except asyncio.TimeoutError:
            console.print("[red]Timeout: geen antwoord ontvangen[/red]")
        finally:
            dispatch_task.cancel()
    else:
        # Interactieve REPL modus
        adapter = CLIAdapter(bus)

        # Start dispatcher in achtergrond
        dispatch_task = asyncio.create_task(bus.dispatch_inbound())
        try:
            await adapter.run_repl()
        finally:
            dispatch_task.cancel()

    # Cleanup
    await llm.close()
    await db.close()


@app.command()
def chat(
    message: str = typer.Argument(None, help="Optioneel: enkel bericht (geen REPL)"),
) -> None:
    """Start een interactieve chat sessie, of stuur een enkel bericht."""
    _setup_logging()

    if not settings.openrouter_api_key.get_secret_value():
        console.print(
            "[red]CORTEX_OPENROUTER_API_KEY is niet geconfigureerd.[/red]\n"
            "Kopieer .env.example naar .env en vul je API key in."
        )
        raise typer.Exit(1)

    asyncio.run(_run_chat(message))


@app.command()
def status() -> None:
    """Toon systeem status en budget informatie."""
    _setup_logging()

    async def _show_status() -> None:
        from cortexbot.store.database import Database

        db = Database(settings.db_path)
        await db.connect()

        cycle_count = await db.count("cycles")
        success_count = await db.count("cycles", "success = 1")
        memory_count = await db.count("memories")

        from datetime import date
        today = date.today().isoformat()
        budget_rows = await db.query("budget_log", where="date = ?", params=(today,))
        daily_used = sum(r["tokens_used"] for r in budget_rows)

        await db.close()

        console.print()
        console.print(f"  Cycles: {cycle_count} (succes: {success_count})")
        console.print(f"  Memories: {memory_count}")
        console.print(f"  Budget vandaag: {daily_used:,} / {settings.daily_token_budget:,} tokens")
        console.print(f"  Models: heavy={settings.model_heavy}")
        console.print(f"          medium={settings.model_medium}")
        console.print(f"          light={settings.model_light}")
        console.print()

    asyncio.run(_show_status())


@app.command()
def memory(
    limit: int = typer.Option(10, help="Aantal herinneringen om te tonen"),
) -> None:
    """Toon opgeslagen herinneringen."""
    _setup_logging()

    async def _show_memory() -> None:
        from cortexbot.brain.hippocampus import Hippocampus
        from cortexbot.store.database import Database

        db = Database(settings.db_path)
        await db.connect()

        hippo = Hippocampus(settings, db)
        stats = await hippo.get_stats()
        memories = await hippo.get_recent(limit=limit)

        await db.close()

        console.print()
        console.print(f"  Geheugen: {stats['short_term']} short-term, {stats['long_term']} long-term")
        console.print()

        for mem in memories:
            layer_color = "yellow" if mem.layer == "short_term" else "green"
            console.print(
                f"  [{layer_color}]{mem.layer}[/{layer_color}] "
                f"(belang: {mem.importance:.1f}, toegang: {mem.access_count}x)"
            )
            console.print(f"    {mem.content[:120]}")
            console.print()

        if not memories:
            console.print("  [dim]Geen herinneringen opgeslagen[/dim]")
            console.print()

    asyncio.run(_show_memory())
