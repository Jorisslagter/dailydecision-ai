"""Tests voor ToolDisplayRenderer (brain/io.py)."""

from __future__ import annotations

from io import StringIO

from rich.console import Console

from cortexbot.brain.io import ToolDisplayRenderer


def _make_renderer() -> tuple[ToolDisplayRenderer, StringIO]:
    """Maak een renderer met een captured console (geen ANSI codes)."""
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, no_color=True, width=120)
    renderer = ToolDisplayRenderer(console)
    return renderer, buf


def test_render_edit_file():
    """Edit file toont Update() header met +/- regels en diff."""
    renderer, buf = _make_renderer()
    renderer.render(
        "edit_file",
        {"path": "/workspace/src/main.py", "old_string": "foo = 1", "new_string": "foo = 2\nbar = 3"},
        "Bestand bijgewerkt.",
    )
    output = buf.getvalue()
    assert "Update" in output
    assert "main.py" in output
    assert "+" in output  # Diff toevoegingen


def test_render_write_file():
    """Write file toont Write() header met regelcount en preview."""
    renderer, buf = _make_renderer()
    content = "\n".join(f"regel {i}" for i in range(20))
    renderer.render(
        "write_file",
        {"path": "/workspace/test.txt", "content": content},
        "Bestand geschreven.",
    )
    output = buf.getvalue()
    assert "Write" in output
    assert "test.txt" in output
    assert "20 regels" in output
    assert "regel 0" in output  # Preview eerste regels


def test_render_read_file():
    """Read file toont compacte Read() header met regelcount."""
    renderer, buf = _make_renderer()
    result = "\n".join(f"lijn {i}" for i in range(50))
    renderer.render(
        "read_file",
        {"path": "/workspace/data.json"},
        result,
    )
    output = buf.getvalue()
    assert "Read" in output
    assert "data.json" in output


def test_render_shell():
    """Shell toont commando en output."""
    renderer, buf = _make_renderer()
    renderer.render(
        "shell_exec",
        {"command": "pytest tests/ -x -q"},
        "Exit code: 0\n18 passed in 0.02s",
    )
    output = buf.getvalue()
    assert "Shell" in output
    assert "pytest" in output
    assert "18 passed" in output


def test_render_shell_error():
    """Shell met error toont exit code."""
    renderer, buf = _make_renderer()
    renderer.render(
        "shell_exec",
        {"command": "false"},
        "Exit code: 1\n",
    )
    output = buf.getvalue()
    assert "Shell" in output
    assert "Exit code: 1" in output


def test_render_shell_background():
    """Shell met background toont Shell[bg] label."""
    renderer, buf = _make_renderer()
    renderer.render(
        "shell_exec",
        {"command": "sleep 10", "background": True},
        "Proces gestart: proc-1",
    )
    output = buf.getvalue()
    assert "Shell" in output and "bg" in output


def test_render_list_dir():
    """ListDir toont compacte output."""
    renderer, buf = _make_renderer()
    renderer.render(
        "list_dir",
        {"path": "/workspace/src"},
        "main.py\nutils.py",
    )
    output = buf.getvalue()
    assert "ListDir" in output


def test_render_generic():
    """Onbekende tools krijgen generieke weergave met label uit _TOOL_LABELS."""
    renderer, buf = _make_renderer()
    renderer.render(
        "web_search",
        {"query": "python asyncio tutorial"},
        "Resultaat: 5 hits gevonden...",
    )
    output = buf.getvalue()
    assert "WebSearch" in output
    assert "query=python asyncio tutorial" in output


def test_render_edit_large_diff_skipped():
    """Diffs groter dan _MAX_DIFF_SIZE worden overgeslagen."""
    renderer, buf = _make_renderer()
    big_string = "x" * 600_000  # > 500KB
    renderer.render(
        "edit_file",
        {"path": "/workspace/big.txt", "old_string": big_string, "new_string": big_string + "y"},
        "Bestand bijgewerkt.",
    )
    output = buf.getvalue()
    assert "te groot" in output


def test_render_in_task_group():
    """In task group toont de juiste prefix."""
    renderer, buf = _make_renderer()
    renderer.render(
        "read_file",
        {"path": "/workspace/test.txt"},
        "content here",
        in_task_group=True,
    )
    output = buf.getvalue()
    assert "Read" in output


def test_singular_plural():
    """Enkelvoud 'regel' bij count=1, meervoud 'regels' bij count>1."""
    renderer, buf = _make_renderer()
    # 1 regel
    renderer.render(
        "write_file",
        {"path": "/workspace/one.txt", "content": "single line"},
        "OK",
    )
    output = buf.getvalue()
    assert "1 regel" in output
    assert "1 regels" not in output

    # Reset buffer
    buf.truncate(0)
    buf.seek(0)

    # Meerdere regels
    renderer.render(
        "write_file",
        {"path": "/workspace/multi.txt", "content": "a\nb\nc"},
        "OK",
    )
    output = buf.getvalue()
    assert "3 regels" in output


def test_display_path_shows_relative():
    """Paden worden als relatief pad getoond, niet alleen de bestandsnaam."""
    renderer, buf = _make_renderer()
    renderer.render(
        "read_file",
        {"path": "/Users/joris/Dev/CortexBot/src/cortexbot/brain/io.py"},
        "content\nhere",
    )
    output = buf.getvalue()
    # Moet het relatieve pad tonen, niet alleen 'io.py'
    assert "src/cortexbot/brain/io.py" in output


def test_display_path_fallback_short():
    """Paden zonder bekende anchor tonen de laatste delen."""
    renderer, buf = _make_renderer()
    renderer.render(
        "read_file",
        {"path": "/some/deep/nested/path/to/file.txt"},
        "content",
    )
    output = buf.getvalue()
    # Moet minstens 'file.txt' bevatten
    assert "file.txt" in output


def test_display_path_already_relative():
    """Relatieve paden blijven ongewijzigd."""
    renderer, buf = _make_renderer()
    renderer.render(
        "read_file",
        {"path": "src/cortexbot/brain/io.py"},
        "content",
    )
    output = buf.getvalue()
    assert "src/cortexbot/brain/io.py" in output


def test_escape_sequences_in_diff():
    """Escape sequences in diff content worden leesbaar gerendered."""
    renderer, buf = _make_renderer()
    renderer.render(
        "edit_file",
        {
            "path": "/workspace/io.py",
            "old_string": 'print(f"\\n\\033[K", end="")',
            "new_string": 'print("\\n\\033[K", end="")',
        },
        "OK",
    )
    output = buf.getvalue()
    assert "Update" in output
    # Moet GEEN echte ANSI escape sequences bevatten in de diff
    assert "\033[K" not in output or "\\033" in output
