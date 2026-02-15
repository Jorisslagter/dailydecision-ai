"""Tests voor slimmere discovery: partial reads, grep summary, display metadata."""

from __future__ import annotations

import pytest
from io import StringIO
from pathlib import Path

from rich.console import Console

from cortexbot.tools.filesystem import ReadFile, _MAX_READ_LIMIT
from cortexbot.tools.search import GrepSearch
from cortexbot.brain.io import ToolDisplayRenderer


# --- ReadFile partial reads ---


@pytest.fixture
def sample_file(workspace: Path) -> Path:
    """Maak een bestand met 100 genummerde regels."""
    f = workspace / "sample.txt"
    f.write_text("\n".join(f"regel {i}" for i in range(100)), encoding="utf-8")
    return f


@pytest.fixture
def read_tool(workspace: Path) -> ReadFile:
    return ReadFile(workspace)


@pytest.mark.asyncio
async def test_read_full_file_has_metadata_header(read_tool: ReadFile, sample_file: Path):
    """Volledig lezen toont metadata header met totale regels."""
    result = await read_tool.execute(path=str(sample_file))
    assert result.startswith("[bestand: 100 regels totaal]")
    assert "1: regel 0" in result
    assert "100: regel 99" in result


@pytest.mark.asyncio
async def test_read_with_offset_and_limit(read_tool: ReadFile, sample_file: Path):
    """Partial read met offset en limit toont juiste regels."""
    result = await read_tool.execute(path=str(sample_file), offset=10, limit=5)
    assert "[bestand: 100 regels totaal, toon regels 11-15]" in result
    assert "11: regel 10" in result
    assert "15: regel 14" in result
    # Regels buiten bereik mogen niet voorkomen
    assert "10: regel 9" not in result
    assert "16: regel 15" not in result


@pytest.mark.asyncio
async def test_read_offset_beyond_total(read_tool: ReadFile, sample_file: Path):
    """Offset voorbij het einde geeft lege output met correcte header."""
    result = await read_tool.execute(path=str(sample_file), offset=200, limit=10)
    assert "[bestand: 100 regels totaal" in result
    assert "(geen regels in dit bereik)" in result


@pytest.mark.asyncio
async def test_read_negative_offset_clamped(read_tool: ReadFile, sample_file: Path):
    """Negatieve offset wordt naar 0 geclampt."""
    result = await read_tool.execute(path=str(sample_file), offset=-5, limit=3)
    assert "1: regel 0" in result
    assert "3: regel 2" in result


@pytest.mark.asyncio
async def test_read_limit_capped(read_tool: ReadFile, sample_file: Path):
    """Limit wordt gecapt op _MAX_READ_LIMIT."""
    result = await read_tool.execute(path=str(sample_file), offset=0, limit=99999)
    # Moet slagen zonder crash, en limit is effectief _MAX_READ_LIMIT
    assert "[bestand: 100 regels totaal" in result


@pytest.mark.asyncio
async def test_read_only_offset_no_limit(read_tool: ReadFile, sample_file: Path):
    """Alleen offset zonder limit leest vanaf offset tot einde."""
    result = await read_tool.execute(path=str(sample_file), offset=95)
    assert "96: regel 95" in result
    assert "100: regel 99" in result


@pytest.mark.asyncio
async def test_read_empty_file(read_tool: ReadFile, workspace: Path):
    """Leeg bestand toont 0 regels in header."""
    empty = workspace / "empty.txt"
    empty.write_text("", encoding="utf-8")
    result = await read_tool.execute(path=str(empty))
    assert "[bestand: 0 regels totaal]" in result


# --- GrepSearch summary ---


@pytest.fixture
def grep_tool(workspace: Path) -> GrepSearch:
    return GrepSearch(workspace)


@pytest.mark.asyncio
async def test_grep_summary_line(grep_tool: GrepSearch, workspace: Path):
    """Grep output eindigt met een samenvattingsregel."""
    (workspace / "a.py").write_text("foo bar\nbaz foo\n", encoding="utf-8")
    (workspace / "b.py").write_text("no match\n", encoding="utf-8")
    result = await grep_tool.execute(pattern="foo")
    assert "[grep:" in result
    assert "2 matches" in result
    assert "1 bestanden" in result  # 1 bestand met matches
    assert "2 bestanden doorzocht" in result


@pytest.mark.asyncio
async def test_grep_no_matches_no_summary(grep_tool: GrepSearch, workspace: Path):
    """Geen matches = geen samenvattingsregel, maar informatief bericht."""
    (workspace / "x.py").write_text("hello world\n", encoding="utf-8")
    result = await grep_tool.execute(pattern="zzz_nonexistent")
    assert "Geen matches gevonden" in result
    assert "[grep:" not in result


# --- ToolDisplayRenderer metadata parsing ---


def _make_renderer() -> tuple[ToolDisplayRenderer, StringIO]:
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, no_color=True, width=120)
    renderer = ToolDisplayRenderer(console)
    return renderer, buf


def test_display_read_with_metadata_header():
    """Read display parsed metadata header en toont regels X-Y van N."""
    renderer, buf = _make_renderer()
    result = "[bestand: 342 regels totaal, toon regels 50-100]\n50: def foo():\n51:     pass"
    renderer.render("read_file", {"path": "src/foo.py"}, result)
    output = buf.getvalue()
    assert "Read" in output
    assert "regels 50-100 van 342" in output


def test_display_read_full_file_metadata():
    """Read display bij volledig bestand toont totale regels."""
    renderer, buf = _make_renderer()
    result = "[bestand: 42 regels totaal]\n1: import os\n2: import sys"
    renderer.render("read_file", {"path": "src/bar.py"}, result)
    output = buf.getvalue()
    assert "42 regels" in output


def test_display_read_without_metadata_fallback():
    """Read display valt terug op newline-telling als er geen metadata header is."""
    renderer, buf = _make_renderer()
    result = "gewoon wat tekst\nen nog een regel"
    renderer.render("read_file", {"path": "src/old.py"}, result)
    output = buf.getvalue()
    assert "Read" in output
    assert "2 regels" in output
