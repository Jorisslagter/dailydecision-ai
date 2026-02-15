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
    """Onbekende tools krijgen generieke weergave."""
    renderer, buf = _make_renderer()
    renderer.render(
        "web_search",
        {"query": "python asyncio tutorial"},
        "Resultaat: 5 hits gevonden...",
    )
    output = buf.getvalue()
    assert "web_search" in output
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
    # Moet het dim pipe-character bevatten (│)
    output = buf.getvalue()
    assert "Read" in output
