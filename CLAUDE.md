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

**Tools** (`src/cortexbot/tools/`): erven van `Tool` (base.py), implementeer `execute()` + `parameters_schema()`. Categorieën: filesystem (read/write/edit/list), search (grep/glob), web (search/fetch), interaction (ask/notify/respond_to_user), shell_exec, messaging (send/relay/memo), management (agents/contacts/session/memory/memos/tasks/processes/purposes/skills), spawn (sub-agents), server (restart/shutdown). MCP tools als `mcp_{server}_{tool}`.

**Skills**: YAML templates in `data/skills/`, gematcht op command-prefix of regex. SkillRegistry rendert met `{user_input}`.

**Connections**: CLI, Discord, WhatsApp adapters in `src/cortexbot/connections/`. Config: `data/connections.json`.

**Security**: PermissionLevel (READ->WRITE->EXECUTE->ADMIN), TrustLevel (OWNER/TRUSTED/EXTERNAL), Amygdala checks, Docker sandbox, instruction defense.

**Storage**: Async SQLite (WAL) in `store/database.py` met auto-migraties.

## Configuratie

- `.env` — API keys (CORTEX_ prefix), nooit committen
- `data/connections.json` — Agents, adapters, permissions
- `data/identity/` — soul.md, personality.md
- `data/purposes/` — Autonome doelen (YAML)
- `data/skills/` — Prompt templates (YAML)
- `data/mcp.json` — MCP servers

## Conventies

- Async/await voor alle I/O
- pytest-asyncio (mode="auto"), pytest-httpx voor LLM mocks
- Loguru logging (DEBUG, 10MB rotatie)
- Conventional commits: `feat:`, `fix:`, `chore:`, `refactor:`
- Nieuwe tools: erf `Tool`, registreer in `_setup_core()` (cli.py)
- Nieuwe skills: YAML in `data/skills/` met id, name, trigger, prompt_template
