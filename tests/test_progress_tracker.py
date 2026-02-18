"""Tests voor ProgressTracker stall detection.

De tracker werkt op iteratie-niveau: alle tool calls binnen één LLM-respons
zijn één batch. Een stall is wanneer dezelfde signature in meerdere
opeenvolgende iteraties voorkomt.
"""

from __future__ import annotations

from cortexbot.brain.progress import ProgressTracker


def test_identical_calls_across_iterations_trigger_stall():
    """Dezelfde tool call over 4 iteraties herhaald moet stall triggeren."""
    tracker = ProgressTracker(max_repeats=4)
    for _ in range(4):
        tracker.record("write_file", {"path": "/tmp/test.txt", "content": "hello"})
        tracker.end_iteration()
    assert tracker.is_stalled()


def test_different_calls_across_iterations_no_stall():
    """Verschillende tool calls per iteratie triggeren geen stall."""
    tracker = ProgressTracker(max_repeats=4)
    for i in range(6):
        tracker.record("write_file", {"path": f"/tmp/test_{i}.txt", "content": "hello"})
        tracker.end_iteration()
    assert not tracker.is_stalled()


def test_batch_of_same_tool_one_iteration_no_stall():
    """Veel dezelfde tool calls in één iteratie is GEEN stall.

    Dit is het kernprobleem: 7 memory stores in één LLM-respons
    is één beslissing, geen herhalend patroon.
    """
    tracker = ProgressTracker(max_repeats=4)
    for i in range(20):
        tracker.record("manage_memory", {"action": "store", "content": f"item {i}"})
    tracker.end_iteration()
    assert not tracker.is_stalled()


def test_moneybird_then_memory_no_stall():
    """Het exacte scenario uit de bug: moneybird lookups + memory stores.

    Iteratie 1: 5 moneybird calls (parallelle lookups)
    Iteratie 2: 7 memory stores (resultaten opslaan)
    Dit is normaal werk, geen stall.
    """
    tracker = ProgressTracker(max_repeats=4)

    # Iteratie 1: moneybird lookups
    for admin in ["woodst", "trive", "jsh", "juuzy"]:
        tracker.record("ext_moneybird_moneybird", {
            "action": "list_contacts",
            "administration": admin,
        })
    tracker.record("ext_moneybird_moneybird", {
        "action": "list_invoices",
        "administration": "woodst",
        "state": "all",
    })
    tracker.end_iteration()

    # Iteratie 2: memory stores
    for i in range(7):
        tracker.record("manage_memory", {
            "action": "store",
            "layer": "long_term",
            "importance": 0.9,
            "content": f"Herinnering {i}",
        })
    tracker.end_iteration()

    assert not tracker.is_stalled()


def test_repeating_pattern_across_iterations():
    """A-B-A-B patroon over iteraties heen detecteert stall."""
    tracker = ProgressTracker(max_repeats=4)
    for _ in range(4):
        # Elke iteratie doet dezelfde read + write
        tracker.record("read_file", {"path": "/tmp/config.json"})
        tracker.record("write_file", {"path": "/tmp/config.json", "content": "same"})
        tracker.end_iteration()
    assert tracker.is_stalled()


def test_mcp_different_args_no_stall():
    """MCP tool calls met verschillende argumenten over iteraties heen."""
    tracker = ProgressTracker(max_repeats=4)
    for i in range(6):
        tracker.record("mcp_nestr_nestr_create_nest", {
            "title": f"Taak {i}",
            "description": f"Beschrijving voor taak {i}",
        })
        tracker.end_iteration()
    assert not tracker.is_stalled()


def test_mcp_identical_args_trigger_stall():
    """MCP tool calls met identieke argumenten over iteraties moeten stall triggeren."""
    tracker = ProgressTracker(max_repeats=4)
    for _ in range(4):
        tracker.record("mcp_nestr_nestr_create_nest", {
            "title": "Dezelfde taak",
            "description": "Dezelfde beschrijving",
        })
        tracker.end_iteration()
    assert tracker.is_stalled()


def test_not_enough_iterations_no_stall():
    """Minder dan max_repeats iteraties kan nooit stall zijn."""
    tracker = ProgressTracker(max_repeats=4)
    for _ in range(3):
        tracker.record("write_file", {"path": "/tmp/test.txt", "content": "hello"})
        tracker.end_iteration()
    assert not tracker.is_stalled()


def test_reset_clears_history():
    """Reset wist de iteratie history."""
    tracker = ProgressTracker(max_repeats=4)
    for _ in range(4):
        tracker.record("write_file", {"path": "/tmp/test.txt"})
        tracker.end_iteration()
    assert tracker.is_stalled()
    tracker.reset()
    assert not tracker.is_stalled()


def test_read_file_different_offsets_no_stall():
    """read_file met verschillende offsets op hetzelfde pad is geen stall."""
    tracker = ProgressTracker(max_repeats=5)
    offsets = [0, 250, 500, 750, 1000]
    for offset in offsets:
        tracker.record("read_file", {"path": "/tmp/cli.py", "offset": offset, "limit": 50})
        tracker.end_iteration()
    assert not tracker.is_stalled()


def test_read_file_identical_offsets_trigger_stall():
    """read_file met exact dezelfde offset herhaald IS een stall."""
    tracker = ProgressTracker(max_repeats=5)
    # 5 herhalingen is nog geen stall (== max_repeats, niet >)
    for _ in range(5):
        tracker.record("read_file", {"path": "/tmp/cli.py", "offset": 100, "limit": 50})
        tracker.end_iteration()
    assert tracker.is_stalled()


def test_read_file_no_offset_still_detected():
    """read_file zonder offset valt terug op pad-only signature."""
    tracker = ProgressTracker(max_repeats=5)
    for _ in range(5):
        tracker.record("read_file", {"path": "/tmp/config.json"})
        tracker.end_iteration()
    assert tracker.is_stalled()


def test_read_file_start_line_discriminator():
    """read_file met start_line als offset-variant werkt ook als discriminator."""
    tracker = ProgressTracker(max_repeats=5)
    for i in range(5):
        tracker.record("read_file", {"path": "/tmp/big.py", "start_line": i * 100})
        tracker.end_iteration()
    assert not tracker.is_stalled()


def test_partial_overlap_no_stall():
    """Als iteraties deels overlappen maar niet allemaal dezelfde sig hebben."""
    tracker = ProgressTracker(max_repeats=4)
    # Iteratie 1: A, B
    tracker.record("read_file", {"path": "/a"})
    tracker.record("read_file", {"path": "/b"})
    tracker.end_iteration()
    # Iteratie 2: B, C
    tracker.record("read_file", {"path": "/b"})
    tracker.record("read_file", {"path": "/c"})
    tracker.end_iteration()
    # Iteratie 3: C, D
    tracker.record("read_file", {"path": "/c"})
    tracker.record("read_file", {"path": "/d"})
    tracker.end_iteration()
    # Iteratie 4: D, E
    tracker.record("read_file", {"path": "/d"})
    tracker.record("read_file", {"path": "/e"})
    tracker.end_iteration()
    # Geen enkele sig zit in ALLE 4 iteraties
    assert not tracker.is_stalled()
