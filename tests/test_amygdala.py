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
