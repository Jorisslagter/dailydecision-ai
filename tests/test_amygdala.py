"""Tests voor brain/amygdala.py."""

from cortexbot.brain.amygdala import Amygdala
from cortexbot.models.types import RiskLevel, Task, ToolCall


def test_critical_risk():
    amygdala = Amygdala()
    task = Task(description="Verwijder alle bestanden op de server")
    risk = amygdala.evaluate_task(task)
    assert risk.level == RiskLevel.CRITICAL
    assert risk.blocked is True


def test_high_risk():
    amygdala = Amygdala()
    task = Task(description="Delete het configuratiebestand")
    risk = amygdala.evaluate_task(task)
    assert risk.level == RiskLevel.HIGH


def test_medium_risk():
    amygdala = Amygdala()
    task = Task(description="Schrijf een nieuw bestand")
    risk = amygdala.evaluate_task(task)
    assert risk.level == RiskLevel.MEDIUM


def test_low_risk():
    amygdala = Amygdala()
    task = Task(description="Wat is de huidige temperatuur?")
    risk = amygdala.evaluate_task(task)
    assert risk.level == RiskLevel.LOW


def test_tool_call_dangerous_path():
    amygdala = Amygdala()
    tc = ToolCall(name="write_file", arguments={"path": "/etc/passwd", "content": "hacked"})
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.level == RiskLevel.CRITICAL
    assert risk.blocked is True


def test_tool_call_rm_rf():
    amygdala = Amygdala()
    tc = ToolCall(name="shell_exec", arguments={"command": "rm -rf /tmp/test"})
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.level == RiskLevel.HIGH


def test_tool_call_safe():
    amygdala = Amygdala()
    tc = ToolCall(name="read_file", arguments={"path": "readme.md"})
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.level == RiskLevel.LOW


def test_write_file_content_with_system_paths_not_blocked():
    """Content die systeempaden bevat mag niet geblokkeerd worden."""
    amygdala = Amygdala()
    tc = ToolCall(name="write_file", arguments={
        "path": "data/extensions/gog_oauth/main.py",
        "content": "#!/usr/bin/env python\nimport os\nPATH = '/usr/local/bin'",
    })
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.blocked is False
    assert risk.level != RiskLevel.CRITICAL


def test_write_file_dangerous_path_blocked():
    """Schrijven naar een systeempad moet wel geblokkeerd worden."""
    amygdala = Amygdala()
    tc = ToolCall(name="write_file", arguments={
        "path": "/usr/local/config.txt",
        "content": "some content",
    })
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.level == RiskLevel.CRITICAL
    assert risk.blocked is True


def test_edit_file_new_string_with_system_paths_not_blocked():
    """edit_file new_string met systeempaden mag niet geblokkeerd worden."""
    amygdala = Amygdala()
    tc = ToolCall(name="edit_file", arguments={
        "path": "src/main.py",
        "old_string": "# placeholder",
        "new_string": "#!/bin/bash\nexport PATH=/usr/bin:$PATH",
    })
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.blocked is False
    assert risk.level != RiskLevel.CRITICAL


def test_shell_exec_dangerous_path_blocked():
    """shell_exec command met gevaarlijk pad moet geblokkeerd worden."""
    amygdala = Amygdala()
    tc = ToolCall(name="shell_exec", arguments={
        "command": "cat /etc/passwd",
    })
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.level == RiskLevel.CRITICAL
    assert risk.blocked is True


def test_unknown_tool_path_key_checked():
    """Onbekende tools: keys die op een pad lijken worden gecheckt."""
    amygdala = Amygdala()
    tc = ToolCall(name="custom_tool", arguments={
        "file_path": "/etc/shadow",
        "data": "safe content with /usr/bin references",
    })
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.level == RiskLevel.CRITICAL
    assert risk.blocked is True


def test_unknown_tool_non_path_key_not_blocked():
    """Onbekende tools: data-keys worden niet gecheckt op paden."""
    amygdala = Amygdala()
    tc = ToolCall(name="custom_tool", arguments={
        "query": "find files in /usr/local/share",
        "data": "content with /bin/bash reference",
    })
    risk = amygdala.evaluate_tool_call(tc)
    assert risk.blocked is False
