# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Taal

Nederlands voor communicatie, Engels voor code en commits.

## Commando's

```bash
# Uitvoeren
python -m cortexbot chat              # Interactieve REPL
python -m cortexbot chat "bericht"    # Enkel bericht
python -m cortexbot serve             # Headless (Discord/WhatsApp)
python -m cortexbot chat --rebirth    # Reset alle state

# Beheer
python -m cortexbot status
python -m cortexbot agents
python -m cortexbot memory --limit 10
python -m cortexbot purposes

# Testen
pytest tests/                          # Alle tests
pytest tests/test_cortex.py            # Enkel bestand
pytest tests/test_cortex.py -k "test_naam"  # Enkele test
pytest tests/ --cov=cortexbot          # Met coverage

# Lint & format
ruff check src tests
ruff format src tests
```

## Architectuur

CortexBot is een zelflerende AI-agent met brein-geïnspireerde architectuur. Python 3.12, async, UV als package manager.

### Processing Pipeline

```
Task → Amygdala (risico) → Skills (matching) → Hippocampus (geheugen recall)
→ Strategy selectie → Router (model tier) → LLM call → Agent loop (tool calls)
→ Geheugen opslag → Cerebellum (reflectie) → CycleResult
```

### Kernmodules (src/cortexbot/)

- **brain/cortex.py** — Hoofdorchestrator: agent loop met max iteraties, stall detection, budget checks
- **brain/amygdala.py** — Risicobeoordeling op task- en tool-niveau (critical/high/medium patronen)
- **brain/hippocampus.py** — 3-laags geheugen: working (context), short-term (24h TTL), long-term (permanent)
- **brain/cerebellum.py** — Leert van resultaten, extraheert inzichten
- **brain/hypothalamus.py** — Proactieve doelen via data/purposes/ YAML-bestanden
- **brain/llm.py** — Async httpx client naar OpenRouter (OpenAI-compatible, streaming)
- **brain/router.py** — Model tier selectie: HEAVY/MEDIUM/LIGHT op basis van complexiteit
- **brain/session_manager.py** — Conversatie-persistentie met automatische compactie
- **brain/strategies.py** — Strategiekeuze (zero-shot, test-first, decompose) met EMA-scoring
- **brain/progress.py** — Detecteert herhalende patronen in agent loop
- **brain/subcortex.py** — Sub-agent spawning
- **brain/skills.py** — SkillRegistry: laadt YAML skills uit data/skills/, matcht op command/pattern, rendert templates

### Tools

Alle tools erven van `Tool` (tools/base.py): implementeer `execute(**kwargs)` en `parameters_schema()`, registreer in `ToolRegistry`. Tools worden als OpenAI function schemas naar de LLM gestuurd.

Beschikbare tools:

| Tool | Bestand | Permissie | Functie |
|------|---------|-----------|---------|
| read_file | tools/filesystem.py | READ | Bestand lezen (max 50K) |
| write_file | tools/filesystem.py | WRITE | Bestand schrijven (hele inhoud) |
| edit_file | tools/filesystem.py | WRITE | Gerichte string-vervanging (file-lock, .bak backup) |
| list_dir | tools/filesystem.py | READ | Directory listing |
| grep_search | tools/search.py | READ | Regex zoeken in bestanden (skipt .git, node_modules, binaries) |
| glob_find | tools/search.py | READ | Bestanden zoeken op glob patroon |
| web_search | tools/web.py | READ | Internet zoeken via SearXNG |
| web_fetch | tools/web.py | READ | URL ophalen als tekst (SSRF-bescherming, HTML-naar-tekst) |
| ask_user | tools/interaction.py | READ | Stel vraag aan gebruiker, wacht op antwoord (via MessageBus reply-waiters) |
| shell_exec | tools/shell.py | EXECUTE | Shell commando in Docker sandbox |
| send_message | tools/messaging.py | WRITE | Cross-connection messaging |
| manage_agents | tools/agents.py | WRITE | CRUD op agent profiles |
| manage_contacts | tools/contacts.py | WRITE | CRUD op contacten |
| manage_session | tools/session.py | WRITE | Sessiebeheer (reset, end) |
| manage_memory | tools/memory.py | WRITE | Geheugen opslaan, zoeken, bekijken, verwijderen |
| manage_purposes | tools/purposes.py | WRITE | CRUD op purpose YAML-bestanden |
| manage_skills | tools/skills.py | WRITE | CRUD op skill YAML-bestanden |
| spawn_agent | tools/spawn.py | EXECUTE | Sub-agent spawning |
| restart_server | tools/server.py | ADMIN | Server herstart (alleen serve mode) |
| mcp_*_* | mcp/tools.py | EXECUTE | Dynamisch geregistreerde MCP server tools |

### Skills

Herbruikbare prompt templates in `data/skills/` (YAML). Worden automatisch gematcht op commando-prefix (`/commit`) of regex patroon in process_task, voor de LLM call. SkillRegistry (brain/skills.py) laadt, matcht en rendert templates met `{user_input}` variabelen.

### MCP (Model Context Protocol)

MCP client in `src/cortexbot/mcp/`: verbindt met externe tool servers via stdio transport (JSON-RPC). Config in `data/mcp.json`. MCPManager start servers bij boot, registreert hun tools als `mcp_{server_id}_{tool_name}` in de ToolRegistry, en sluit processen netjes af bij shutdown.

### Connections

Adapters in connections/: CLI (REPL), Discord, WhatsApp. Config via data/connections.json.

### Security

- `PermissionLevel`: READ → WRITE → EXECUTE → ADMIN
- `TrustLevel`: OWNER, TRUSTED, EXTERNAL (uit agent profiles)
- Amygdala checkt op task- en tool-niveau; sandbox.py voor Docker-executie

### Storage

Async SQLite (WAL mode) in store/database.py met automatische migraties. Tabellen: memories, cycles, strategies, sessions, conversation_history, audit_log, budget_log.

## Configuratie

- `.env` — API keys (CORTEX_ prefix voor Pydantic Settings), nooit committen
- `data/connections.json` — Agent profiles, connection adapters, scopes, permissions
- `data/identity/` — soul.md, personality.md (AI identiteit)
- `data/purposes/` — YAML-bestanden voor autonome doelen
- `data/skills/` — YAML-bestanden voor herbruikbare prompt templates (skills)
- `data/mcp.json` — MCP server configuratie (command, args, enabled)

## Conventies

- Async/await voor alle I/O (database, HTTP, tools)
- pytest-asyncio met mode="auto" (async tests automatisch gedetecteerd)
- pytest-httpx voor LLM mock responses
- conftest.py: fixtures met temp paths, db, workspace + pre-created identity files
- Loguru logging: logs/cortexbot.log (DEBUG, 10MB rotatie, 7 dagen retentie)
- Conventional commits: `feat:`, `fix:`, `chore:`, `refactor:`
- Nieuwe tools: erf van `Tool`, implementeer `execute()` + `parameters_schema()`, registreer in `_setup_core()` (cli.py)
- Nieuwe MCP servers: voeg toe aan `data/mcp.json` met id, command, args, enabled
- Nieuwe skills: voeg YAML toe aan `data/skills/` met id, name, trigger, prompt_template
