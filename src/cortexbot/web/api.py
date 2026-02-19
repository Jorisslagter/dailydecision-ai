"""REST API handlers voor het dashboard."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import web
from loguru import logger

if TYPE_CHECKING:
    from cortexbot.brain.cortex import Cortex
    from cortexbot.brain.hypothalamus import Hypothalamus
    from cortexbot.bus.queue import MessageBus
    from cortexbot.store.database import Database

# --- Configuratie bestandspaden ---
_CONNECTIONS_FILE = Path("data/connections.json")
_MESH_FILE = Path("data/mesh.json")

# Locks voor atomaire schrijfoperaties (voorkomt race conditions)
_CONNECTIONS_LOCK = asyncio.Lock()
_MESH_LOCK = asyncio.Lock()

# Validatiepatronen
_VALID_ADAPTER_TYPES = frozenset({"cli", "discord", "whatsapp", "web", "gmail"})
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9\-]{0,49}$")
_HOSTNAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9\-\.]{0,253}$")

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


# --- Purpose Management ---


async def handle_purposes(request: web.Request) -> web.Response:
    """GET /api/purposes -- overzicht van alle purposes met state."""
    hypothalamus = _get_hypothalamus(request)
    if not hypothalamus:
        return _json({"error": "Hypothalamus niet beschikbaar"}, 503)
    data = await hypothalamus.get_purposes_overview()
    return _json(data)


async def handle_purpose_history(request: web.Request) -> web.Response:
    """GET /api/purposes/{id}/history -- uitvoeringsgeschiedenis van een purpose."""
    hypothalamus = _get_hypothalamus(request)
    if not hypothalamus:
        return _json({"error": "Hypothalamus niet beschikbaar"}, 503)
    purpose_id = request.match_info["id"]
    limit = min(int(request.query.get("limit", "20")), 100)
    history = await hypothalamus.get_purpose_history(purpose_id, limit=limit)
    return _json(history)


async def handle_purpose_reset(request: web.Request) -> web.Response:
    """POST /api/purposes/{id}/reset -- reset de dagelijkse runteller (geen LLM nodig)."""
    db = _get_db(request)
    purpose_id = request.match_info["id"]
    from datetime import date
    today = date.today().isoformat()
    rows = await db.execute_raw(
        "SELECT purpose_id FROM purpose_state WHERE purpose_id = ?", (purpose_id,)
    )
    if not rows:
        return _json({"error": f"Purpose '{purpose_id}' niet gevonden in state"}, 404)
    await db.execute(
        "UPDATE purpose_state SET runs_today = 0, runs_today_date = ?, is_running = 0 WHERE purpose_id = ?",
        (today, purpose_id),
    )
    logger.info("Dashboard reset runs_today voor purpose: {}", purpose_id)
    return _json({"status": "reset", "purpose_id": purpose_id})


async def handle_purpose_trigger(request: web.Request) -> web.Response:
    """POST /api/purposes/{id}/trigger -- force-trigger een purpose."""
    hypothalamus = _get_hypothalamus(request)
    if not hypothalamus:
        return _json({"error": "Hypothalamus niet beschikbaar"}, 503)
    purpose_id = request.match_info["id"]
    triggered = await hypothalamus.force_trigger(purpose_id)
    if not triggered:
        return _json({"error": f"Purpose '{purpose_id}' niet gevonden"}, 404)
    return _json({"status": "triggered", "purpose_id": purpose_id})


# --- Bestandshelpers ---


def _load_connections() -> dict:
    """Lees connections.json; retourneert leeg dict bij ontbrekend bestand."""
    try:
        return json.loads(_CONNECTIONS_FILE.read_text())
    except FileNotFoundError:
        return {"agents": {}, "connections": []}


def _save_connections(data: dict) -> None:
    """Schrijf connections.json atomair via tmp → rename."""
    tmp = _CONNECTIONS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    os.replace(tmp, _CONNECTIONS_FILE)


def _load_mesh() -> dict:
    """Lees mesh.json; retourneert leeg dict bij ontbrekend bestand."""
    try:
        return json.loads(_MESH_FILE.read_text())
    except FileNotFoundError:
        return {"node": {}, "peers": [], "capabilities": {}}


def _save_mesh(data: dict) -> None:
    """Schrijf mesh.json atomair via tmp → rename."""
    tmp = _MESH_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    os.replace(tmp, _MESH_FILE)


# --- Connectors ---


async def handle_connectors(request: web.Request) -> web.Response:
    """GET /api/connectors -- alle connections + agents."""
    return _json(_load_connections())


async def handle_connector_patch(request: web.Request) -> web.Response:
    """PATCH /api/connectors/{id} -- toggle enabled of update settings."""
    conn_id = request.match_info["id"]
    try:
        body = await request.json()
    except Exception:
        return _json({"error": "Ongeldig JSON"}, 400)

    async with _CONNECTIONS_LOCK:
        data = _load_connections()
        for conn in data.get("connections", []):
            if conn["id"] == conn_id:
                if "enabled" in body:
                    conn["enabled"] = bool(body["enabled"])
                if "settings" in body and isinstance(body["settings"], dict):
                    conn["settings"] = {**conn.get("settings", {}), **body["settings"]}
                _save_connections(data)
                return _json(conn)
        return _json({"error": f"Connector '{conn_id}' niet gevonden"}, 404)


async def handle_connector_create(request: web.Request) -> web.Response:
    """POST /api/connectors -- voeg nieuw connection entry toe."""
    try:
        body = await request.json()
    except Exception:
        return _json({"error": "Ongeldig JSON"}, 400)

    conn_id = str(body.get("id", "")).strip()
    adapter_type = str(body.get("adapter_type", "")).strip()
    agent = str(body.get("agent", "")).strip()

    if not conn_id or not _ID_RE.match(conn_id):
        return _json({"error": "Ongeldig id (lowercase alfanumeriek + koppelstreep, max 50)"}, 400)
    if adapter_type not in _VALID_ADAPTER_TYPES:
        return _json({"error": f"Ongeldig adapter_type. Kies uit: {', '.join(sorted(_VALID_ADAPTER_TYPES))}"}, 400)
    if not agent or not _ID_RE.match(agent):
        return _json({"error": "Ongeldig agent naam"}, 400)

    settings = body.get("settings", {})
    if not isinstance(settings, dict):
        return _json({"error": "settings moet een object zijn"}, 400)

    async with _CONNECTIONS_LOCK:
        data = _load_connections()
        conns = data.setdefault("connections", [])
        if any(c["id"] == conn_id for c in conns):
            return _json({"error": f"Connector '{conn_id}' bestaat al"}, 409)
        new_conn: dict[str, Any] = {
            "id": conn_id,
            "adapter_type": adapter_type,
            "agent": agent,
            "enabled": bool(body.get("enabled", True)),
            "scope": str(body.get("scope", "all")),
            "interrupt_policy": str(body.get("interrupt_policy", "always")),
            "permissions": {"read": True, "write": True, "trigger": True, "signal": True},
            "settings": settings,
        }
        conns.append(new_conn)
        _save_connections(data)
        return _json(new_conn, 201)


# --- Mesh Nodes ---


async def handle_mesh_nodes(request: web.Request) -> web.Response:
    """GET /api/mesh/nodes -- lokale node config + alle peers met live ping-status."""
    from cortexbot.config import settings as _settings
    from cortexbot.mesh.client import MeshClient
    from cortexbot.mesh.models import MeshConfig, PeerConfig

    mesh_data = _load_mesh()
    config = MeshConfig.from_dict(mesh_data)

    secret = _settings.mesh_secret.get_secret_value()
    client = MeshClient(secret=secret, timeout=3.0)

    async def _ping(peer: PeerConfig) -> dict:
        info = await client.health_check(peer)
        if info:
            return {
                "id": peer.id,
                "tailscale_hostname": peer.tailscale_hostname,
                "api_port": peer.api_port,
                "status": info.status,
                "version": info.version,
                "last_seen": info.last_seen.isoformat(),
                "capabilities": info.capabilities.to_dict(),
            }
        return {
            "id": peer.id,
            "tailscale_hostname": peer.tailscale_hostname,
            "api_port": peer.api_port,
            "status": "offline",
        }

    results = await asyncio.gather(*[_ping(p) for p in config.peers], return_exceptions=True)
    await client.close()

    peers = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            peers.append({
                "id": config.peers[i].id,
                "tailscale_hostname": config.peers[i].tailscale_hostname,
                "api_port": config.peers[i].api_port,
                "status": "unknown",
            })
        else:
            peers.append(result)

    return _json({
        "node": {
            "id": config.node.id,
            "name": config.node.name,
            "role": config.node.role,
            "api_port": config.node.api_port,
            "capabilities": config.capabilities.to_dict(),
        },
        "peers": peers,
    })


async def handle_mesh_ping(request: web.Request) -> web.Response:
    """POST /api/mesh/nodes/{id}/ping -- ping specifieke peer."""
    from cortexbot.config import settings as _settings
    from cortexbot.mesh.client import MeshClient
    from cortexbot.mesh.models import PeerConfig

    peer_id = request.match_info["id"]
    mesh_data = _load_mesh()
    peer_data = next((p for p in mesh_data.get("peers", []) if p["id"] == peer_id), None)
    if not peer_data:
        return _json({"error": f"Peer '{peer_id}' niet gevonden"}, 404)

    peer = PeerConfig(
        id=peer_data["id"],
        tailscale_hostname=peer_data["tailscale_hostname"],
        api_port=peer_data.get("api_port", 7200),
    )
    secret = _settings.mesh_secret.get_secret_value()
    client = MeshClient(secret=secret, timeout=3.0)
    try:
        info = await client.health_check(peer)
        if info:
            return _json({
                "id": peer_id,
                "status": info.status,
                "version": info.version,
                "last_seen": info.last_seen.isoformat(),
            })
        return _json({"id": peer_id, "status": "offline"})
    finally:
        await client.close()


async def handle_mesh_node_create(request: web.Request) -> web.Response:
    """POST /api/mesh/nodes -- voeg peer toe aan mesh.json."""
    try:
        body = await request.json()
    except Exception:
        return _json({"error": "Ongeldig JSON"}, 400)

    peer_id = str(body.get("id", "")).strip()
    hostname = str(body.get("tailscale_hostname", "")).strip()
    api_port = body.get("api_port", 7200)

    if not peer_id or not _ID_RE.match(peer_id):
        return _json({"error": "Ongeldig id (lowercase alfanumeriek + koppelstreep)"}, 400)
    if not hostname or not _HOSTNAME_RE.match(hostname):
        return _json({"error": "Ongeldige tailscale_hostname"}, 400)
    try:
        api_port = int(api_port)
        if not 1 <= api_port <= 65535:
            raise ValueError
    except (ValueError, TypeError):
        return _json({"error": "Ongeldige api_port (1-65535)"}, 400)

    async with _MESH_LOCK:
        data = _load_mesh()
        peers = data.setdefault("peers", [])
        if any(p["id"] == peer_id for p in peers):
            return _json({"error": f"Peer '{peer_id}' bestaat al"}, 409)
        new_peer = {"id": peer_id, "tailscale_hostname": hostname, "api_port": api_port}
        peers.append(new_peer)
        _save_mesh(data)
        return _json(new_peer, 201)


async def handle_mesh_node_delete(request: web.Request) -> web.Response:
    """DELETE /api/mesh/nodes/{id} -- verwijder peer uit mesh.json."""
    peer_id = request.match_info["id"]
    async with _MESH_LOCK:
        data = _load_mesh()
        peers = data.get("peers", [])
        new_peers = [p for p in peers if p["id"] != peer_id]
        if len(new_peers) == len(peers):
            return _json({"error": f"Peer '{peer_id}' niet gevonden"}, 404)
        data["peers"] = new_peers
        _save_mesh(data)
        return _json({"deleted": peer_id})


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
    # Connectors
    app.router.add_get("/api/connectors", handle_connectors)
    app.router.add_post("/api/connectors", handle_connector_create)
    app.router.add_patch("/api/connectors/{id}", handle_connector_patch)
    # Mesh nodes
    app.router.add_get("/api/mesh/nodes", handle_mesh_nodes)
    app.router.add_post("/api/mesh/nodes/{id}/ping", handle_mesh_ping)
    app.router.add_post("/api/mesh/nodes", handle_mesh_node_create)
    app.router.add_delete("/api/mesh/nodes/{id}", handle_mesh_node_delete)
    # Management endpoints
    app.router.add_get("/api/purposes", handle_purposes)
    app.router.add_get("/api/purposes/{id}/history", handle_purpose_history)
    app.router.add_post("/api/purposes/{id}/trigger", handle_purpose_trigger)
    app.router.add_post("/api/purposes/{id}/reset", handle_purpose_reset)
    app.router.add_get("/api/logs", handle_logs)
    app.router.add_post("/api/restart", handle_restart)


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


def _get_hypothalamus(request: web.Request) -> Hypothalamus | None:
    return request.app.get("hypothalamus")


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

    context: dict = {}
    # Optionele tier hint: "light" | "medium" | "heavy"
    tier_hint = body.get("tier", "").strip().lower()
    if tier_hint in ("light", "medium", "heavy"):
        context["tier_hint"] = tier_hint
        if tier_hint == "light":
            context["max_iterations"] = 5

    msg = InboundMessage(
        task=Task(description=content, context=context),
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


# --- Logs ---


async def handle_logs(request: web.Request) -> web.Response:
    """GET /api/logs -- laatste regels uit het logbestand."""
    from cortexbot.config import settings as _settings
    from pathlib import Path

    lines_param = min(int(request.query.get("lines", "100")), 500)
    log_path = Path(_settings.log_dir) / "cortexbot.log"

    if not log_path.is_file():
        return _json({"lines": [], "error": "Logbestand niet gevonden"})

    try:
        # Lees de laatste N regels efficient via seek-from-end
        with log_path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            # Lees maximaal 200KB voor de staart
            read_size = min(size, 200 * 1024)
            f.seek(size - read_size)
            raw = f.read(read_size).decode("utf-8", errors="replace")
        all_lines = raw.splitlines()
        tail = all_lines[-lines_param:] if len(all_lines) > lines_param else all_lines
        return _json({"lines": tail, "total_read": len(all_lines)})
    except Exception as e:
        return _json({"error": str(e)}, 500)


# --- Restart ---


async def handle_restart(request: web.Request) -> web.Response:
    """POST /api/restart -- signaleer een server herstart."""
    restart_event = request.app.get("restart_event")
    if not restart_event:
        return _json({"error": "Restart event niet beschikbaar"}, 503)
    restart_event.set()
    return _json({"status": "restarting"})
