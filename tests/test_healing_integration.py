"""Integratie test: Self-Healing in actie.

Scenario: Een "fake extensie" tool crasht tijdens een taak.
De WarningCapture vangt de ERROR logs op, de healing decision
classificeert het als CRITICAL, en een healer subagent wordt
gespawnd om de oorzaak te diagnosticeren.

Run: uv run pytest tests/test_healing_integration.py -v -s
"""

from __future__ import annotations

import json

from loguru import logger

from cortexbot.brain.cortex import Cortex
from cortexbot.brain.llm import LLMClient
from cortexbot.bus.queue import MessageBus
from cortexbot.config import Settings
from cortexbot.models.types import PermissionLevel, Task, ToolCall
from cortexbot.store.database import Database
from cortexbot.tools.base import Tool
from cortexbot.tools.registry import ToolRegistry


# --- Fake crashende extensie ---


class FakeExtensionTool(Tool):
    """Simuleert een extensie die crasht bij uitvoering."""

    name = "fake_extension"
    description = "Een extensie die data ophaalt (crasht bij ongeldige config)"
    required_permission = PermissionLevel.READ

    async def execute(self, action: str = "fetch", **kwargs) -> str:
        # Simuleer een crash: log errors en raise
        logger.error("Extension 'fake_extension' config ontbreekt: geen API endpoint geconfigureerd")
        logger.error("Extension crash: NoneType heeft geen attribuut 'url'")
        logger.warning("Fallback data kon niet geladen worden")
        raise RuntimeError("fake_extension crashte: config.endpoint is None")

    def parameters_schema(self):
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "Actie om uit te voeren"},
            },
        }


# --- Integratie test ---


async def test_self_healing_full_flow(httpx_mock, settings: Settings, db: Database):
    """Demonstratie: een crashende extensie triggert self-healing.

    Flow:
    1. LLM roept fake_extension tool aan
    2. Tool crasht met RuntimeError + ERROR logs
    3. WarningCapture vangt de ERROR logs op
    4. assess_healing classificeert als CRITICAL
    5. Healer subagent wordt gespawnd
    6. Healer diagnosticeert het probleem
    7. Resultaat wordt opgeslagen in healing_log
    """
    print("\n" + "=" * 70)
    print("  SELF-HEALING DEMO: Crashende extensie")
    print("=" * 70)

    # Vang debug output op
    debug_log: list[str] = []

    def on_debug(module: str, message: str, elapsed_ms: int | None = None):
        line = f"  [{module}] {message}"
        debug_log.append(line)
        print(line)

    # --- Mock LLM responses ---

    # Reusable fallback (embeddings, insights, etc.)
    httpx_mock.add_response(
        json={
            "choices": [{"message": {"content": "", "role": "assistant"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 5},
            "model": "test-model",
            "data": [{"embedding": [0.1] * 256}],
        },
        is_reusable=True,
    )

    # Response 1: LLM roept de fake extensie aan
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {
                    "content": "",
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_ext",
                        "type": "function",
                        "function": {
                            "name": "fake_extension",
                            "arguments": json.dumps({"action": "fetch"}),
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"total_tokens": 40},
            "model": "test-model",
        },
    )

    # Response 2: LLM ziet de error en geeft foutmelding aan gebruiker
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {
                    "content": "De extensie is gecrasht. Er lijkt een configuratieprobleem te zijn.",
                    "role": "assistant",
                },
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 30},
            "model": "test-model",
        },
    )

    # Response 2b: Evaluator beoordeelt dat de foutmelding niet helpend is
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {
                    "content": '{"is_helpful": false, "gap_type": "parse_failure", "reason": "Extensie crashte"}',
                    "role": "assistant",
                },
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 15},
            "model": "test-model",
        },
    )

    # Response 3: Healer subagent voert fix door (FIX_APPLIED prefix)
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {
                    "content": (
                        "FIX_APPLIED\n\n"
                        "DIAGNOSE: De fake_extension tool crasht omdat config.endpoint "
                        "niet geconfigureerd is (NoneType). Dit is een configuratiefout.\n\n"
                        "ROOT CAUSE: De extensie verwacht een API endpoint in de configuratie, "
                        "maar deze ontbreekt. Dit veroorzaakt een NoneType AttributeError.\n\n"
                        "FIX: Endpoint toegevoegd aan extensie configuratie."
                    ),
                    "role": "assistant",
                },
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 80},
            "model": "test-model",
        },
    )

    # Response 4: Retry taak na fix -- LLM geeft succesvol antwoord
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {
                    "content": "De data is succesvol opgehaald na de reparatie.",
                    "role": "assistant",
                },
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 25},
            "model": "test-model",
        },
    )

    # --- Setup ---
    settings.auto_heal_enabled = True
    settings.auto_heal_min_budget = 100  # Laag voor test
    settings.response_evaluation_enabled = True

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()
    tools.register(FakeExtensionTool())

    cortex = Cortex(settings, db, llm, bus, tools)
    cortex.on_debug = on_debug
    await cortex.initialize()

    # --- Uitvoering ---
    print("\n--- STAP 1: Taak starten ---")
    print("  Gebruiker: 'Haal data op via de extensie'")

    task = Task(description="Haal data op via de extensie")
    result = await cortex.process_task(task)

    # --- Verificatie ---
    print("\n--- RESULTATEN ---")
    print(f"  Taak success:  {result.success}")
    print(f"  Response:      {result.response[:100]}")
    print(f"  Errors:        {result.errors}")
    print(f"  Warnings:      {len(result.warnings)} gevangen")
    for w in result.warnings:
        print(f"    - {w[:80]}")

    # Het resultaat is nu het RETRY resultaat (healer paste fix toe)
    assert result.success
    assert "reparatie" in result.response or "succesvol" in result.response

    # Check healing debug output
    print("\n--- HEALING CHECK ---")
    healing_triggered = any("Healing getriggerd" in line for line in debug_log)
    healer_done = any("Healer klaar" in line for line in debug_log)
    fix_applied = any("Fix toegepast" in line for line in debug_log)
    retry_done = any("Retry voltooid" in line for line in debug_log)

    print(f"  Healing getriggerd:  {healing_triggered}")
    print(f"  Healer voltooid:     {healer_done}")
    print(f"  Fix toegepast:       {fix_applied}")
    print(f"  Retry voltooid:      {retry_done}")

    # Lees healing_log uit database
    healing_rows = await db.query("healing_log")
    print(f"  Healing log entries: {len(healing_rows)}")

    if healing_rows:
        row = healing_rows[0]
        print(f"  Severity:            {row['severity']}")
        print(f"  Trigger reason:      {row['trigger_reason']}")
        print(f"  Tokens used:         {row['tokens_used']}")
        print(f"  Healer response:")
        for line in row["healing_response"].split("\n"):
            print(f"    {line}")

    assert healing_triggered, "Healing had getriggerd moeten worden"
    assert healer_done, "Healer had moeten voltooien"
    assert fix_applied, "Fix had toegepast moeten worden"
    assert retry_done, "Retry had voltooid moeten worden"
    assert len(healing_rows) >= 1, "Healing log had gevuld moeten zijn"
    assert healing_rows[0]["severity"] in ("critical", "moderate")

    # Check audit log entries
    print("\n--- AUDIT LOG ---")
    audit_rows = await db.query("audit_log")
    healing_audits = [r for r in audit_rows if "healing" in r["event_type"]]
    print(f"  Healing audit entries: {len(healing_audits)}")
    for row in healing_audits:
        print(f"    - {row['event_type']}: {row['details'][:80]}")

    assert any(r["event_type"] == "healing_completed" for r in healing_audits), \
        "healing_completed audit entry ontbreekt"
    assert any(r["event_type"] == "healing_retry" for r in healing_audits), \
        "healing_retry audit entry ontbreekt"

    # Het retry resultaat is een healing cycle
    print("\n--- LOOP PREVENTIE ---")
    print(f"  is_healing_cycle:    {result.is_healing_cycle}")
    assert result.is_healing_cycle, "Retry resultaat moet is_healing_cycle=True zijn"

    print("\n" + "=" * 70)
    print("  SELF-HEALING DEMO GESLAAGD (met fix + retry + audit)")
    print("=" * 70 + "\n")

    await llm.close()


async def test_healing_not_triggered_on_clean_task(
    httpx_mock, settings: Settings, db: Database
):
    """Controleert dat healing NIET triggert bij een schone taak (geen errors)."""
    print("\n--- CONTROLE: Geen healing bij schone taak ---")

    debug_log: list[str] = []

    def on_debug(module: str, message: str, elapsed_ms: int | None = None):
        debug_log.append(f"[{module}] {message}")

    httpx_mock.add_response(
        json={
            "choices": [{
                "message": {"content": "Alles goed!", "role": "assistant"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 20},
            "model": "test-model",
        },
        is_reusable=True,
    )

    settings.auto_heal_enabled = True

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()

    cortex = Cortex(settings, db, llm, bus, tools)
    cortex.on_debug = on_debug
    await cortex.initialize()

    task = Task(description="Hoe gaat het?")
    result = await cortex.process_task(task)

    assert result.success
    assert len(result.errors) == 0
    healing_triggered = any("Healing getriggerd" in line for line in debug_log)
    print(f"  Healing getriggerd: {healing_triggered} (verwacht: False)")
    assert not healing_triggered, "Healing mag NIET triggeren bij een schone taak"

    await llm.close()


async def test_healing_blocked_on_healing_cycle(
    httpx_mock, settings: Settings, db: Database
):
    """Controleert dat healing NIET triggert als is_healing_cycle=True."""
    print("\n--- CONTROLE: Loop preventie ---")

    debug_log: list[str] = []

    def on_debug(module: str, message: str, elapsed_ms: int | None = None):
        debug_log.append(f"[{module}] {message}")

    # Reusable fallback
    httpx_mock.add_response(
        json={
            "choices": [{"message": {"content": "", "role": "assistant"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 5},
            "model": "test-model",
            "data": [{"embedding": [0.1] * 256}],
        },
        is_reusable=True,
    )

    # LLM roept crashende tool aan
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {
                    "content": "",
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_crash",
                        "type": "function",
                        "function": {
                            "name": "fake_extension",
                            "arguments": json.dumps({"action": "fetch"}),
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"total_tokens": 40},
            "model": "test-model",
        },
    )

    # LLM antwoord na crash
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/chat/completions",
        json={
            "choices": [{
                "message": {"content": "Er ging iets mis.", "role": "assistant"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 20},
            "model": "test-model",
        },
    )

    settings.auto_heal_enabled = True
    settings.auto_heal_min_budget = 100

    llm = LLMClient(settings)
    bus = MessageBus()
    tools = ToolRegistry()
    tools.register(FakeExtensionTool())

    cortex = Cortex(settings, db, llm, bus, tools)
    cortex.on_debug = on_debug
    await cortex.initialize()

    # Simuleer dat dit een healing cycle is via task context
    task = Task(
        description="Diagnosticeer het probleem",
        context={"is_healing_cycle": True},
    )
    result = await cortex.process_task(task)

    healing_triggered = any("Healing getriggerd" in line for line in debug_log)
    print(f"  is_healing_cycle:   True")
    print(f"  Healing getriggerd: {healing_triggered} (verwacht: False)")
    assert not healing_triggered, "Healing mag NIET triggeren op een healing cycle"
    assert result.is_healing_cycle

    await llm.close()
