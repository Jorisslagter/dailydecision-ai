"""REST API handlers voor het dashboard."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

from aiohttp import web
from loguru import logger

if TYPE_CHECKING:
    from cortexbot.brain.cortex import Cortex
    from cortexbot.bus.queue import MessageBus
    from cortexbot.store.database import Database

# Tabellen die NIET via /api/db/query bevraagd mogen worden
_BLOCKED_TABLES = {"schema_version"}

# Whitelist van tabellen die via de database browser beschikbaar zijn
_ALLOWED_TABLES = {
    "memories",
    "cycles",
    "strategies",
    "audit_log",
    "budget_log",
    "sessions",
    "conversation_history",
    "compaction_summaries",
    "insights",
    "feedback",
    "restart_context",
    "session_summaries",
    "purpose_runs",
    "purpose_state",
    "error_log",
    "hormonal_state",
    "hormonal_history",
    "contacts",
    "memos",
    "follow_ups",
    "cbs_flow_instances",
    "cbs_flow_log",
}

# Regex: alleen SELECT statements toestaan
_SELECT_RE = re.compile(r"^\s*SELECT\s", re.IGNORECASE)
_DANGEROUS_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


def setup_routes(app: web.Application) -> None:
    """Registreer alle API routes."""
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/api/sessions", handle_sessions)
    app.router.add_get("/api/sessions/{id}/history", handle_session_history)
    app.router.add_get("/api/cycles", handle_cycles)
    app.router.add_get("/api/errors", handle_errors)
    app.router.add_get("/api/memories", handle_memories)
    app.router.add_get("/api/hormonal", handle_hormonal)
    app.router.add_get("/api/cbs/flows", handle_cbs_flows)
    app.router.add_get("/api/cbs/active", handle_cbs_active)
    app.router.add_post("/api/cbs/dry-run", handle_cbs_dry_run)
    app.router.add_post("/api/cbs/cancel", handle_cbs_cancel)
    app.router.add_post("/api/inject", handle_inject)
    app.router.add_get("/api/db/tables", handle_db_tables)
    app.router.add_get("/api/db/query", handle_db_query)


def _json(data: Any, status: int = 200) -> web.Response:
    """Helper: JSON response."""
    import json

    return web.Response(
        text=json.dumps(data, default=str),
        content_type="application/json",
        status=status,
    )


def _get_db(request: web.Request) -> Database:
    return request.app["db"]


def _get_cortex(request: web.Request) -> Cortex:
    return request.app["cortex"]


def _get_bus(request: web.Request) -> MessageBus:
    return request.app["bus"]


# --- Status ---


async def handle_status(request: web.Request) -> web.Response:
    """GET /api/status -- monitor data + hormonal state."""
    from cortexbot.monitor import fetch_monitor_data

    db = _get_db(request)
    cortex = _get_cortex(request)

    data = await fetch_monitor_data(db)

    # Voeg live hormonal state toe
    try:
        state = cortex.hormonal.get_state()
        data["hormonal_live"] = {
            "mood": state.mood,
            "dopamine": state.dopamine,
            "serotonine": state.serotonine,
            "noradrenaline": state.noradrenaline,
            "cortisol": state.cortisol,
            "oxytocine": state.oxytocine,
            "endorfine": state.endorfine,
            "inner_voice": cortex.hormonal.get_inner_voice(),
        }
    except Exception:
        data["hormonal_live"] = None

    return _json(data)


# --- Sessions ---


async def handle_sessions(request: web.Request) -> web.Response:
    """GET /api/sessions -- alle sessies."""
    db = _get_db(request)
    limit = min(int(request.query.get("limit", "50")), 200)
    sessions = await db.query(
        "sessions",
        order_by="last_active DESC",
        limit=limit,
    )
    return _json(sessions)


async def handle_session_history(request: web.Request) -> web.Response:
    """GET /api/sessions/{id}/history -- conversation history."""
    db = _get_db(request)
    session_id = request.match_info["id"]
    limit = min(int(request.query.get("limit", "100")), 500)

    history = await db.query(
        "conversation_history",
        where="session_id = ?",
        params=(session_id,),
        order_by="created_at ASC",
        limit=limit,
    )
    return _json(history)


# --- Cycles ---


async def handle_cycles(request: web.Request) -> web.Response:
    """GET /api/cycles -- recente cycles met optionele filters."""
    db = _get_db(request)
    limit = min(int(request.query.get("limit", "50")), 200)

    where = ""
    params: tuple = ()
    success_filter = request.query.get("success")
    if success_filter is not None:
        where = "success = ?"
        params = (int(success_filter),)

    cycles = await db.query(
        "cycles",
        where=where,
        params=params,
        order_by="started_at DESC",
        limit=limit,
    )
    return _json(cycles)


# --- Errors ---


async def handle_errors(request: web.Request) -> web.Response:
    """GET /api/errors -- recente errors."""
    db = _get_db(request)
    limit = min(int(request.query.get("limit", "50")), 200)
    errors = await db.query(
        "error_log",
        order_by="timestamp DESC",
        limit=limit,
    )
    return _json(errors)


# --- Memories ---


async def handle_memories(request: web.Request) -> web.Response:
    """GET /api/memories -- geheugen met optioneel layer filter."""
    db = _get_db(request)
    limit = min(int(request.query.get("limit", "100")), 500)

    where = ""
    params: tuple = ()
    layer = request.query.get("layer")
    if layer in ("short_term", "long_term"):
        where = "layer = ?"
        params = (layer,)

    memories = await db.query(
        "memories",
        where=where,
        params=params,
        order_by="created_at DESC",
        limit=limit,
    )
    return _json(memories)


# --- Hormonal ---


async def handle_hormonal(request: web.Request) -> web.Response:
    """GET /api/hormonal -- hormonal state + history."""
    db = _get_db(request)
    cortex = _get_cortex(request)

    result: dict[str, Any] = {}

    try:
        state = cortex.hormonal.get_state()
        result["state"] = {
            "mood": state.mood,
            "dopamine": state.dopamine,
            "serotonine": state.serotonine,
            "noradrenaline": state.noradrenaline,
            "cortisol": state.cortisol,
            "oxytocine": state.oxytocine,
            "endorfine": state.endorfine,
        }
        result["inner_voice"] = cortex.hormonal.get_inner_voice()
    except Exception:
        result["state"] = None

    result["history"] = await db.query(
        "hormonal_history",
        order_by="created_at DESC",
        limit=20,
    )

    return _json(result)


# --- CBS Flows ---


async def handle_cbs_flows(request: web.Request) -> web.Response:
    """GET /api/cbs/flows -- flow definities."""
    cortex = _get_cortex(request)
    engine = cortex._cbs_engine
    if not engine:
        return _json({"flows": [], "error": "CBS niet actief"})

    flows = engine._registry.list_flows()

    def _serialize_condition(c: Any) -> dict:
        result: dict[str, Any] = {"type": getattr(c, "type", "")}
        for attr in ("tool", "pattern", "field", "operator", "value", "question"):
            v = getattr(c, attr, None)
            if v:
                result[attr] = v
        return result

    def _serialize_step(s: Any) -> dict:
        return {
            "id": s.id,
            "prompt_injection": s.prompt_injection or "",
            "terminal": s.terminal,
            "transitions": [
                {
                    "goto": t.goto,
                    "when": _serialize_condition(t.when) if hasattr(t, "when") else {},
                    "set": getattr(t, "set", {}),
                }
                for t in (s.transitions or [])
            ],
            "actions": [
                {"type": a.type, "event": getattr(a, "event", ""), "flow_id": getattr(a, "flow_id", "")}
                for a in (s.actions or [])
            ],
        }

    def _serialize_trigger(trigger: Any) -> dict:
        return {
            "singleton": getattr(trigger, "singleton", False),
            "conditions": [
                _serialize_condition(c)
                for c in (getattr(trigger, "conditions", []) or [])
            ],
        }

    return _json(
        [
            {
                "id": f.id,
                "name": f.name,
                "description": f.description,
                "trigger": _serialize_trigger(f.trigger),
                "steps": [_serialize_step(s) for s in (f.steps or [])],
            }
            for f in flows
        ]
    )


async def handle_cbs_active(request: web.Request) -> web.Response:
    """GET /api/cbs/active -- actieve flow instances."""
    cortex = _get_cortex(request)
    engine = cortex._cbs_engine
    if not engine:
        return _json([])

    session_id = request.query.get("session_id", "")
    if session_id:
        return _json(engine.get_active_flows(session_id))

    # Alle sessies
    all_active: list[dict] = []
    for sid in list(engine._active.keys()):
        all_active.extend(engine.get_active_flows(sid))
    return _json(all_active)


async def handle_cbs_dry_run(request: web.Request) -> web.Response:
    """POST /api/cbs/dry-run -- start een dry run."""
    cortex = _get_cortex(request)
    engine = cortex._cbs_engine
    if not engine:
        return _json({"error": "CBS niet actief"}, 400)

    try:
        body = await request.json()
    except Exception:
        return _json({"error": "Ongeldig JSON"}, 400)

    flow_id = body.get("flow_id", "")
    session_id = body.get("session_id", "dry-run")

    if not flow_id:
        return _json({"error": "flow_id verplicht"}, 400)

    try:
        result = await engine.start_dry_run(flow_id, session_id)
        return _json({"result": result})
    except Exception as e:
        return _json({"error": str(e)}, 400)


async def handle_cbs_cancel(request: web.Request) -> web.Response:
    """POST /api/cbs/cancel -- cancel flows voor een sessie."""
    cortex = _get_cortex(request)
    engine = cortex._cbs_engine
    if not engine:
        return _json({"error": "CBS niet actief"}, 400)

    try:
        body = await request.json()
    except Exception:
        return _json({"error": "Ongeldig JSON"}, 400)

    instance_id = body.get("instance_id", "")
    session_id = body.get("session_id", "")

    if instance_id:
        success = await engine.cancel_instance(instance_id)
        return _json({"cancelled": 1 if success else 0})

    if not session_id:
        return _json({"error": "instance_id of session_id verplicht"}, 400)

    cancelled = await engine.cancel_session_flows(session_id)
    return _json({"cancelled": cancelled})


# --- Event Injection ---


async def handle_inject(request: web.Request) -> web.Response:
    """POST /api/inject -- injecteer een testbericht."""
    bus = _get_bus(request)

    try:
        body = await request.json()
    except Exception:
        return _json({"error": "Ongeldig JSON"}, 400)

    content = body.get("content", "").strip()
    if not content:
        return _json({"error": "content verplicht"}, 400)
    if len(content) > 2000:
        return _json({"error": "content te lang (max 2000)"}, 400)

    source = body.get("source", "dashboard")

    from cortexbot.bus.events import InboundMessage
    from cortexbot.models.agents import AgentProfile, TrustLevel
    from cortexbot.models.types import PermissionLevel, Task

    msg = InboundMessage(
        task=Task(description=content),
        source=source,
        agent_profile=AgentProfile(
            name="dashboard",
            trust_level=TrustLevel.OWNER,
            permission_level=PermissionLevel.ADMIN,
        ),
    )
    await bus.publish_inbound(msg)

    return _json({"status": "injected", "correlation_id": msg.correlation_id})


# --- Database Browser ---


async def handle_db_tables(request: web.Request) -> web.Response:
    """GET /api/db/tables -- lijst van beschikbare tabellen met row counts."""
    db = _get_db(request)
    tables: list[dict[str, Any]] = []

    for table in sorted(_ALLOWED_TABLES):
        try:
            count = await db.count(table)
            tables.append({"name": table, "count": count})
        except Exception:
            tables.append({"name": table, "count": -1})

    return _json(tables)


async def handle_db_query(request: web.Request) -> web.Response:
    """GET /api/db/query -- read-only SELECT query.

    Beveiligingen:
    - Alleen SELECT statements
    - Geen destructieve keywords
    - LIMIT wordt geforceerd (max 200)
    - Blocked en unknown tabellen worden geweigerd
    """
    db = _get_db(request)
    sql = request.query.get("sql", "").strip()

    if not sql:
        return _json({"error": "sql parameter verplicht"}, 400)

    # Validatie
    if not _SELECT_RE.match(sql):
        return _json({"error": "Alleen SELECT queries toegestaan"}, 403)

    if _DANGEROUS_RE.search(sql):
        return _json({"error": "Query bevat niet-toegestane keywords"}, 403)

    # Check dat alleen allowed tables worden bevraagd
    # Simpele check: extract FROM/JOIN table names
    table_refs = re.findall(r"\bFROM\s+(\w+)|\bJOIN\s+(\w+)", sql, re.IGNORECASE)
    referenced_tables = {t for pair in table_refs for t in pair if t}
    disallowed = referenced_tables - _ALLOWED_TABLES
    if disallowed:
        return _json({"error": f"Tabellen niet toegestaan: {', '.join(disallowed)}"}, 403)

    # Forceer LIMIT
    if not re.search(r"\bLIMIT\s+\d+", sql, re.IGNORECASE):
        sql = sql.rstrip(";") + " LIMIT 200"
    else:
        # Verlaag bestaande LIMIT als die boven 200 zit
        match = re.search(r"\bLIMIT\s+(\d+)", sql, re.IGNORECASE)
        if match and int(match.group(1)) > 200:
            sql = sql[: match.start(1)] + "200" + sql[match.end(1) :]

    try:
        start = time.monotonic()
        rows = await db.execute_raw(sql)
        elapsed_ms = round((time.monotonic() - start) * 1000)
        return _json(
            {
                "rows": rows,
                "count": len(rows),
                "elapsed_ms": elapsed_ms,
            }
        )
    except Exception as e:
        logger.debug("Dashboard DB query fout: {}", e)
        return _json({"error": str(e)}, 400)
