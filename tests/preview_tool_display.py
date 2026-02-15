#!/usr/bin/env python3
"""Visueel preview script voor ToolDisplayRenderer en ProcessRegistry.

Draai met: uv run python tests/preview_tool_display.py
"""

from __future__ import annotations

import sys

from loguru import logger
from rich.console import Console

from cortexbot.brain.io import ServeFormatter

# Onderdruk loguru output in preview
logger.remove()
logger.add(sys.stderr, level="WARNING")


def main() -> None:
    console = Console()
    fmt = ServeFormatter(console)

    # Simuleer een task group
    fmt.task_start("cli", "Maak een bestand en pas het aan", {"mode": "auto"})

    # Debug regels (ter vergelijking met tool display)
    fmt.debug("Cortex", "Strategie: zero-shot | Tier: MEDIUM")
    fmt.debug("Router", "Model: minimax/minimax-m2.5 (tier: medium)")
    fmt.debug("LLM", "Iteratie 1/25 -- aanvraag naar minimax/minimax-m2.5...")
    fmt.debug("LLM", "1 tool call(s): write_file")

    # Tool display: Write
    fmt.tool_display(
        "write_file",
        {"path": "src/cortexbot/utils/helpers.py", "content": (
            "\"\"\"Utility helpers.\"\"\"\n"
            "\n"
            "from __future__ import annotations\n"
            "\n"
            "\n"
            "def truncate(text: str, max_len: int = 100) -> str:\n"
            "    if len(text) <= max_len:\n"
            "        return text\n"
            "    return text[:max_len - 3] + \"...\"\n"
        )},
        "Bestand geschreven: src/cortexbot/utils/helpers.py",
    )

    fmt.debug("LLM", "Iteratie 2/25 -- aanvraag naar minimax/minimax-m2.5...")
    fmt.debug("LLM", "1 tool call(s): read_file")

    # Tool display: Read
    fmt.tool_display(
        "read_file",
        {"path": "src/cortexbot/brain/io.py"},
        "\n".join(f"regel {i}" for i in range(704)),
    )

    fmt.debug("LLM", "Iteratie 3/25 -- aanvraag naar minimax/minimax-m2.5...")
    fmt.debug("LLM", "1 tool call(s): edit_file")

    # Tool display: Update
    fmt.tool_display(
        "edit_file",
        {
            "path": "/Users/joris/Developer/Tools/CortexBot/src/cortexbot/brain/io.py",
            "old_string": (
                "    def _render_edit(self, args, result, prefix):\n"
                "        path = args.get(\"path\", \"?\")\n"
                "        name = path.name\n"
            ),
            "new_string": (
                "    def _render_edit(self, args, result, in_tg):\n"
                "        raw_path = args.get(\"path\", \"?\")\n"
                "        display = self._display_path(raw_path)\n"
            ),
        },
        "Bestand bijgewerkt.",
    )

    fmt.debug("LLM", "Iteratie 4/25 -- aanvraag naar minimax/minimax-m2.5...")
    fmt.debug("LLM", "1 tool call(s): shell_exec")

    # Tool display: Shell (succes)
    fmt.tool_display(
        "shell_exec",
        {"command": "uv run pytest tests/test_tool_display.py -x -q"},
        "Exit code: 0\n15 passed in 0.06s",
    )

    # Tool display: Shell (error)
    fmt.tool_display(
        "shell_exec",
        {"command": "uv run ruff check src/"},
        "Exit code: 1\nE741 Ambiguous variable name: 'l'\nFound 1 error.",
    )

    # Tool display: Shell (background)
    fmt.tool_display(
        "shell_exec",
        {"command": "npm run dev --watch", "background": True},
        "Proces gestart: proc-1 (pid=12345) -- gebruik manage_processes om output te bekijken.",
    )

    # Tool display: Generic tools
    fmt.tool_display(
        "web_search",
        {"query": "python asyncio background tasks"},
        "Resultaten: 1. docs.python.org/3/library/asyncio-task.html 2. ...",
    )

    fmt.tool_display(
        "manage_processes",
        {"action": "list"},
        "Achtergrondprocessen:\n  proc-1  running               12s  npm run dev --watch",
    )

    # Tool display: ListDir
    fmt.tool_display(
        "list_dir",
        {"path": "src/cortexbot/brain"},
        "cortex.py\nio.py\nprocess_registry.py\n...",
    )

    fmt.debug("LLM", "Antwoord ontvangen (31669 tokens)")
    console.print("  [dim]│[/dim]")
    console.print("  [dim]│[/dim]  [green]Klaar: 4 iteraties, 87880 tokens, $0.0116, 14731ms[/green]")
    fmt.render_response("Alles bijgewerkt. De tool display toont nu het volledige pad en is uitgelijnd met de debug regels.")


if __name__ == "__main__":
    main()
