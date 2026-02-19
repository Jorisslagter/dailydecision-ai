# CLAUDE.md

## Taal

Nederlands voor communicatie, Engels voor code en commits.

## Commando's

```bash
uv run python -m cortexbot chat              # REPL
uv run python -m cortexbot serve             # Headless (Discord/WhatsApp)
uv run pytest tests/                          # Tests
uv run ruff check src tests && uv run ruff format src tests  # Lint
```

## Architectuur

Python 3.12 async AI-agent met brein-geïnspireerde architectuur. UV als package manager.

**Pipeline:** Task -> Amygdala (risico) -> Skills (matching) -> Hippocampus (geheugen) -> Hormonal (emotie) -> Strategy -> Router (model tier) -> LLM -> Agent loop -> Geheugen -> Cerebellum (reflectie) -> Healing -> CycleResult

**Brain modules** (`src/cortexbot/brain/`): cortex (orchestrator), amygdala (risico), hippocampus (3-laags geheugen), cerebellum (reflectie), hormonal (emotie), hypothalamus (doelen), healing (foutcorrectie), llm (OpenRouter client), router (HEAVY/MEDIUM/LIGHT), session_manager, strategies, skills, planner, subcortex (sub-agents), io, progress, hooks, consultation, attachments, mentions, memo_watcher.

**Tools** (`src/cortexbot/tools/`): erven van `Tool` (base.py), implementeer `execute()` + `parameters_schema()`. Categorieën: filesystem (read/write/edit/list), search (grep/glob), web (search/fetch), interaction (ask/notify/respond_to_user), shell_exec, messaging (send/relay/memo), management (agents/contacts/session/memory/memos/tasks/processes/purposes/skills), spawn (sub-agents), server (restart/shutdown), infra (vultr_list_instances/vultr_get_instance/vultr_manage_instance/vultr_list_inference_models). `search_history` zoekt semantisch in alle eerdere sessies via vector similarity. MCP tools als `mcp_{server}_{tool}`.

**Skills**: YAML templates in `data/skills/`, gematcht op command-prefix of regex. SkillRegistry rendert met `{user_input}`.

**Connections**: CLI, Discord, WhatsApp, Web adapters in `src/cortexbot/connections/`. De `WebAdapter` routeert chatberichten via de bestaande WebSocketHub naar de volledige Cortex pipeline. Config: `data/connections.json`.

**Security**: PermissionLevel (READ->WRITE->EXECUTE->ADMIN), TrustLevel (OWNER/TRUSTED/EXTERNAL), Amygdala checks, Docker sandbox, instruction defense.

**Storage**: Async SQLite (WAL) in `store/database.py` met auto-migraties.

**Extensions** (`data/extensions/{naam}/`): elke extensie heeft `extension.yaml`, `__init__.py` (met `setup()`/`teardown()`), optioneel `tools.py` en een `_{naam}_state.py` voor gedeelde state. Extensies worden geladen via `ExtensionRegistry`. Let op: pydantic-settings zet `.env` vars NIET in `os.environ` — gebruik `dotenv_values()` als fallback in extensie-code.

**Mesh netwerk** (`src/cortexbot/mesh/`): peer-to-peer HTTP met Bearer auth. Config: `data/mesh.json`. Commando `mesh-server` start een lichtgewicht peer-node (geen volledige bot nodig), geschikt voor Docker/Termux/VPS.

**NATS event bus** (`data/extensions/nats/`): realtime pub/sub tussen nodes via NATS JetStream (Docker: `cortex-nats`, poort 4222). Subjects: `cortex.mesh.heartbeat.{id}`, `cortex.mesh.online/offline.{id}`, `cortex.task.{id}` (request/reply), `cortex.broadcast` (typed events). State in `_nats_state.py` (gedeeld via `sys.modules` cache).

**Auto-update flow**: `/gitea push` in de bot → push naar Gitea → `broadcast({"type": "code_update"})` via NATS → alle mesh-server nodes doen `git pull` + `uv sync` + `os.execv` restart. Directe `git push` vanuit terminal triggert geen broadcast.

**Web dashboard** (`web/src/`): React + Tailwind SPA op poort 8420. Nieuwe onderdelen: `ConnectorsPage` (connector beheer: toggle enabled, settings bewerken, nieuwe connector aanmaken), `ChatPanel` (in-dashboard chat direct via WebSocket naar de Cortex pipeline, ondersteunt streaming tokens).

**MCP server voor Claude Code** (`.claude/cortexbot_mcp.py`): FastMCP server die de dashboard REST API wrapt. Tools: `cortexbot_status`, `cortexbot_purposes`, `cortexbot_reset_purpose`, `cortexbot_trigger_purpose`, `cortexbot_inject` (met optionele `tier` hint), `cortexbot_logs`, `cortexbot_errors`, `cortexbot_sessions`, `cortexbot_restart`. Start automatisch via `.mcp.json`. Omgevingsvariabelen: `CORTEXBOT_API_URL` en `CORTEXBOT_API_TOKEN`.

## Configuratie

- `.env` — API keys (CORTEX_ prefix), nooit committen
- `data/connections.json` — Agents, adapters, permissions
- `data/identity/` — soul.md, personality.md
- `data/purposes/` — Autonome doelen (YAML)
- `data/skills/` — Prompt templates (YAML)
- `data/mcp.json` — MCP servers
- `data/mesh.json` — Mesh peer nodes (id, tailscale_hostname, api_port)
- `.mcp.json` — MCP servers voor Claude Code (cortexbot MCP server)

## Conventies

- Async/await voor alle I/O
- pytest-asyncio (mode="auto"), pytest-httpx voor LLM mocks
- Loguru logging (DEBUG, 10MB rotatie)
- Conventional commits: `feat:`, `fix:`, `chore:`, `refactor:`
- Nieuwe tools: erf `Tool`, registreer in `_setup_core()` (cli.py)
- Nieuwe skills: YAML in `data/skills/` met id, name, trigger, prompt_template
