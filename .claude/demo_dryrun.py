"""Demo script: CBS dry-run modus.

Simuleert twee flows volledig in dry-run mode zonder echte database of LLM.
"""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock


class MockDB:
    """Lichtgewicht mock die de Database interface nabootst."""

    async def query(self, *_a, **_kw):
        return []

    async def insert(self, *_a, **_kw):
        pass

    async def execute(self, *_a, **_kw):
        pass

    async def fetch_one(self, *_a, **_kw):
        return None

    @property
    def is_available(self):
        return True

    @property
    def db(self):
        return self


async def demo():
    from cortexbot.brain.cbs.registry import FlowRegistry
    from cortexbot.brain.cbs.engine import FlowEngine

    db = MockDB()
    registry = FlowRegistry(Path("data/cbs"))
    registry.load()
    engine = FlowEngine(registry=registry, db=db)
    # Skip initialize -- geen DB nodig met mock

    SESSION = "demo-session-001"
    print("=" * 70)
    print("  CBS DRY-RUN DEMO: outgoing-invoice-create")
    print("=" * 70)

    # Start dry-run
    print("\n>> manage_flows action=dryrun flow_id=outgoing-invoice-create")
    result = await engine.start_dry_run("outgoing-invoice-create", SESSION)
    print(result)

    # Actieve flows
    print("\n>> Actieve flows:")
    for f in engine.get_active_flows(SESSION):
        print(f"   {f['flow_name']} | stap: {f['current_step']} | dry-run: aktief")

    # Prompt injection
    print("\n>> Prompt injection (wat de LLM ziet):")
    prompt = engine.get_prompt_injection(SESSION)
    for line in prompt.split("\n"):
        if line.strip():
            print(f"   {line}")

    # Stap 1: list_contacts (read-only -> doorgelaten)
    tool_name = "ext_moneybird_moneybird"
    tool_args = {"action": "list_contacts", "administration": "woodst", "query": "Andes"}
    is_se = engine.is_side_effect_tool(tool_name, tool_args)
    print(f"\n>> LLM roept {tool_name}(action=list_contacts) aan")
    print(f"   Side-effect? {is_se} -> DOORGELATEN (read-only)")

    # Handmatig variabelen zetten (normaal doet {extract:...} dit via LLM)
    instances = engine._active.get(SESSION, [])
    if instances:
        instances[0].variables["contact_id"] = "469151935068375011"
        instances[0].variables["contact_name"] = "Andes Ontrafeld"
    await engine.evaluate_transitions(
        SESSION,
        tool_calls=[(tool_name, tool_args)],
        user_message="Kan je een factuur klaarzetten voor Andes?",
    )
    af = engine.get_active_flows(SESSION)
    print(f"   Transitie: find_contact -> {af[0]['current_step']}")
    print(f"   contact_name={af[0]['variables'].get('contact_name')} (via extract)")

    # Stap 2: create_invoice (write -> gesimuleerd)
    tool_args2 = {"action": "create_invoice", "administration": "woodst", "contact_id": "469151935068375011"}
    is_se2 = engine.is_side_effect_tool(tool_name, tool_args2)
    print(f"\n>> LLM roept {tool_name}(action=create_invoice) aan")
    print(f"   Side-effect? {is_se2} -> GESIMULEERD")
    print(f"   {engine.format_dry_run_result(tool_name, tool_args2)}")

    instances = engine._active.get(SESSION, [])
    if instances:
        instances[0].variables["invoice_id"] = "479300373598700629"
        instances[0].variables["invoice_reference"] = "2026-0007"
    await engine.evaluate_transitions(SESSION, tool_calls=[(tool_name, tool_args2)])
    af = engine.get_active_flows(SESSION)
    print(f"   Transitie: create_draft -> {af[0]['current_step']} (terminal)")
    print(f"   invoice_reference={af[0]['variables'].get('invoice_reference')} (via extract)")

    # Terminal
    await engine.evaluate_transitions(SESSION, user_message="ok")
    print(f"\n>> Flow voltooid! Actieve flows: {len(engine.get_active_flows(SESSION))}")

    # ====== DEMO 2 ======
    SESSION2 = "demo-session-002"
    print("\n" + "=" * 70)
    print("  CBS DRY-RUN DEMO: bulk-document-forward")
    print("=" * 70)

    result = await engine.start_dry_run("bulk-document-forward", SESSION2)
    print(f"\n>> {result}")

    # Collect fase: 3 PDFs
    print("\n>> Gebruiker stuurt 3 PDFs (collect fase):")
    for i in range(3):
        await engine.evaluate_transitions(SESSION2, user_message=f"[bijlage: doc-{i+1}.pdf]")
        af = engine.get_active_flows(SESSION2)
        print(f"   Beurt {i+1}: stap={af[0]['current_step']} (blijft in collect)")

    # Trigger transitie -- handmatig variabelen zetten
    print('\n>> Gebruiker: "Dit zijn ze allemaal, stuur maar door"')
    instances = engine._active.get(SESSION2, [])
    if instances:
        instances[0].variables["recipient_name"] = "Yvonne"
        instances[0].variables["summaries_ready"] = True
    await engine.evaluate_transitions(
        SESSION2,
        user_message="Dit zijn ze allemaal, stuur maar door naar Yvonne",
    )
    af = engine.get_active_flows(SESSION2)
    print(f"   Transitie! collect -> {af[0]['current_step']}")
    print(f"   recipient_name={af[0]['variables'].get('recipient_name')} (via extract)")

    # ask_user (gesimuleerd)
    print("\n>> LLM roept ask_user aan (bevestiging)")
    print(f"   Side-effect? {engine.is_side_effect_tool('ask_user')} -> GESIMULEERD")
    print(f"   {engine.format_dry_run_result('ask_user', {'question': 'Wil je deze email versturen?'})}")
    await engine.evaluate_transitions(SESSION2, tool_calls=[("ask_user", {"question": "ok?"})])
    af = engine.get_active_flows(SESSION2)
    print(f"   Transitie! compose -> {af[0]['current_step']}")

    # gmail send (gesimuleerd)
    gog_args = {"service": "gmail", "command": "send --to info@ycm.nl --subject Jaaroverzichten"}
    print(f"\n>> LLM roept ext_gog_oauth_gog_exec(gmail send) aan")
    print(f"   Side-effect? True -> GESIMULEERD")
    print(f"   {engine.format_dry_run_result('ext_gog_oauth_gog_exec', gog_args)}")
    await engine.evaluate_transitions(SESSION2, tool_calls=[("ext_gog_oauth_gog_exec", gog_args)])
    af = engine.get_active_flows(SESSION2)
    print(f"   Transitie! send -> {af[0]['current_step']}")

    # nestr search (doorgelaten) + update (gesimuleerd)
    print("\n>> LLM zoekt in Nestr (read-only)")
    print(f"   mcp_nestr_nestr_search: side_effect=False -> DOORGELATEN")
    print("\n>> LLM update Nestr taak")
    upd = {"nestId": "xyz", "completed": True}
    print(f"   mcp_nestr_nestr_update_nest: side_effect=True -> GESIMULEERD")
    print(f"   {engine.format_dry_run_result('mcp_nestr_nestr_update_nest', upd)}")
    await engine.evaluate_transitions(SESSION2, tool_calls=[("mcp_nestr_nestr_update_nest", upd)])
    af = engine.get_active_flows(SESSION2)
    print(f"   Transitie! sync_tasks -> {af[0]['current_step']} (terminal)")

    await engine.evaluate_transitions(SESSION2, user_message="ok")
    print(f"\n>> Flow voltooid! Actieve flows: {len(engine.get_active_flows(SESSION2))}")
    print(f"   is_dry_run: {engine.is_dry_run(SESSION2)}")


asyncio.run(demo())
