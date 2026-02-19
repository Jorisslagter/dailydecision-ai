"""Configuratie via Pydantic Settings met CORTEX_ prefix."""

from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CORTEX_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenRouter
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Vultr Serverless Inference (OpenAI-compatible, model prefix: "vultr/")
    vultr_inference_api_key: SecretStr = Field(
        SecretStr(""),
        validation_alias=AliasChoices(
            "CORTEX_VULTR_INFERENCE_API_KEY",
            "VULTR_SERVERLESS_INFERENCE_API_KEY",
        ),
    )
    vultr_inference_base_url: str = "https://api.vultrinference.com/v1"

    # Vultr Cloud API (VPS/infra beheer)
    vultr_api_key: SecretStr = Field(
        SecretStr(""),
        validation_alias=AliasChoices(
            "CORTEX_VULTR_API_KEY",
            "VULTR_API_KEY",
        ),
    )

    # Model tiers (5-tier systeem)
    model_apex: str = "anthropic/claude-opus-4-6"
    model_expert: str = "anthropic/claude-sonnet-4-5"
    model_heavy: str = "minimax/minimax-m2.5"
    model_medium: str = "minimax/minimax-m2.5"
    model_light: str = "minimax/minimax-m2.5"

    # Plan tiers (apart van execution tiers)
    model_plan_light: str = "google/gemini-2.5-flash"
    model_plan_medium: str = "anthropic/claude-sonnet-4-5"
    model_plan_heavy: str = "anthropic/claude-opus-4-6"

    # Legacy alias: model_plan -> model_plan_medium
    # Deprecated: gebruik model_plan_light/medium/heavy
    model_plan: str = ""

    # Vision model voor afbeeldingen (leeg = strip images naar tekst)
    model_vision: str = ""

    # Compaction model (samenvatten van context -- vereist goed taalbegrip)
    # Leeg = gebruikt model_medium (aanbevolen: minimaal flash-tier model)
    model_compaction: str = ""

    # Embedding model (voor deduplicatie)
    model_embedding: str = "openai/text-embedding-3-small"

    # Limieten
    daily_token_budget: int = 0  # 0 = uitgeschakeld (cost is primair)
    max_iterations: int = 25
    max_tokens_per_task: int = 0  # Max tokens per taak (0 = onbeperkt)
    daily_budget_usd: float = 0.0  # Dagelijks cost limiet in USD (0 = uitgeschakeld)
    max_cost_per_task: float = 0.0  # Max cost per taak in USD (0 = onbeperkt)

    # Platform tokens (optioneel -- worden gelezen door connection adapters)
    discord_bot_token: SecretStr = SecretStr("")

    # Vault
    vault_passphrase: SecretStr = SecretStr("")

    # Sandbox
    sandbox_timeout: int = 30
    sandbox_memory_mb: int = 512
    sandbox_image: str = "python:3.12-slim"
    sandbox_container_name: str = "cortexbot-sandbox"

    # Host execution (OWNER trust level draait direct op host i.p.v. Docker)
    host_execution_enabled: bool = True
    host_execution_timeout: int = 60
    host_env_passthrough: list[str] = []  # Extra env vars voor HostExecutor (bijv. ELEVENLABS_API_KEY)

    # Paden
    workspace_dir: Path = Path(".")
    projects_dir: Path = Path("projects")
    identity_dir: Path = Path("data/identity")
    knowledge_dir: Path = Path("data/knowledge")
    db_path: Path = Path("data/cortexbot.db")
    log_dir: Path = Path("logs")

    # Beschermde bestanden (niet schrijfbaar via filesystem tools)
    protected_patterns: list[str] = [
        ".env",
        "data/cortexbot.db",
        "data/cortexbot.db-wal",
        "data/cortexbot.db-shm",
        "data/identity",
    ]

    # Geheugen
    short_term_ttl_hours: int = 24
    promotion_threshold: int = 3

    # Session & Compaction
    session_min_messages: int = 6  # Minimum berichten in context (3 user/assistant pairs)
    session_context_max_tokens: int = 32000
    compaction_token_threshold: int = 32000
    compaction_message_threshold: int = 60
    compaction_recent_keep: int = 20
    compaction_summary_max_tokens: int = 1500

    # Connections
    connections_config_path: Path = Path("data/connections.json")

    # Circadiaans ritme
    circadian_enabled: bool = True
    circadian_config_path: Path = Path("data/circadian.yaml")

    # Hypothalamus (Purpose Driver)
    purpose_enabled: bool = True
    purpose_pulse_interval: int = 300  # seconden tussen pulses
    daily_purpose_budget: int = 500_000  # apart token budget voor purposes
    purposes_dir: Path = Path("data/purposes")
    purpose_max_concurrent: int = 1

    # Web tools
    search_api_url: str = ""  # SearXNG instance URL (bijv. https://search.example.com)
    search_api_key: str = ""
    web_fetch_max_size_kb: int = 500

    # Attachments
    attachments_dir: Path = Path("data/attachments")
    attachments_max_age_days: int = 7

    # Skills
    skills_dir: Path = Path("data/skills")

    # CBS Flows
    cbs_dir: Path = Path("data/cbs")

    # MCP (Model Context Protocol)
    mcp_enabled: bool = True
    mcp_config_path: Path = Path("data/mcp.json")

    # Memo systeem (receptionist)
    memo_check_interval: int = 300  # Seconden tussen memo checks
    memo_reminder_hours: str = "4,24,48,168"  # Komma-gescheiden uren voor reminders
    memo_expiry_hours: int = 168  # Na hoeveel uur een memo verloopt (1 week)

    # Follow-up tracking ("Vinger aan de Pols")
    followup_enabled: bool = True
    followup_check_interval: int = 300  # Seconden tussen pulse checks
    followup_default_hours: float = 24.0  # Standaard wachttijd voor follow-up
    followup_max_default: int = 2  # Max aantal follow-ups per bericht
    followup_expire_after_days: int = 14  # Na hoeveel dagen een follow-up verloopt
    followup_budget_per_followup: int = 5000  # Token budget per follow-up bericht

    # Extensions
    extensions_enabled: bool = True
    extensions_dir: Path = Path("data/extensions")
    extensions_require_integrity: bool = False  # True = skip extensions zonder valid hashes

    # Consultation (stall recovery)
    consultation_enabled: bool = True
    consultation_models: list[str] = [
        "google/gemini-2.5-flash",
        "openai/gpt-4o",
        "anthropic/claude-sonnet-4-5",
    ]

    # Plan Mode
    plan_mode_enabled: bool = True
    plan_mode_require_approval: bool = True
    plan_reviewer_models: list[str] = [
        "google/gemini-2.5-flash",
        "openai/gpt-4o",
    ]

    # Debounce / batching
    debounce_default_seconds: float = 1.5
    debounce_overrides: dict[str, float] = {"cli": 0.5, "serve-stdin": 0.5}
    debounce_max_wait_seconds: float = 5.0  # Harde limiet: batch wordt geforceerd na max_wait

    # Ambient context (CortexAmbient daemon)
    ambient_url: str = "http://127.0.0.1:7201"

    # Mesh netwerk
    mesh_enabled: bool = False
    mesh_config_path: Path = Path("data/mesh.json")
    mesh_api_port: int = 7200
    mesh_secret: SecretStr = SecretStr("")
    mesh_heartbeat_interval: int = 30  # seconden tussen peer polls
    mesh_task_timeout: int = 300  # max seconden voor gedelegeerde taak
    mesh_bind_host: str = "127.0.0.1"  # Bind adres (127.0.0.1 = alleen lokaal)
    mesh_enable_tls: bool = False  # TLS vereist cert_path en key_path
    mesh_tls_cert_path: Path = Path("")
    mesh_tls_key_path: Path = Path("")
    mesh_tls_ca_path: Path = Path("")  # CA cert voor mTLS (client certificate verificatie)
    mesh_rate_limit_per_min: int = 60  # Max requests per IP per minuut

    # Security: Rate limiting per trust level (berichten per minuut)
    rate_limit_owner: int = 0  # 0 = onbeperkt
    rate_limit_trusted: int = 10
    rate_limit_external: int = 3

    # Sandbox security
    sandbox_src_readonly: bool = True  # src/ en tests/ read-only mounten
    sandbox_network_mode: str = "none"  # none, bridge, of custom network naam

    # System status (periodiek statusblok in serve mode)
    system_status_interval: int = 600  # seconden tussen statusblokken (0 = uitgeschakeld)

    # Hormonaal systeem
    hormonal_enabled: bool = True
    hormonal_owner_only: bool = True  # Alleen actief voor owner trust level
    hormonal_heartbeat_interval: int = 600  # seconden tussen heartbeats

    # Pipeline optimalisatie
    async_post_processing: bool = True  # Learning/reflection als background task (niet-blokkerend)
    hormonal_skip_short_messages: bool = True  # Skip LLM hormonal analyse voor korte berichten

    # Claude Agent SDK (gratis reasoning via Claude Code abonnement)
    claude_code_enabled: bool = False
    claude_code_models: list[str] = [
        "anthropic/claude-opus-4-6",
        "anthropic/claude-sonnet-4-5",
    ]
    claude_code_callers: list[str] = [
        "planner",
        "cerebellum",
        "consultation",
        "compaction",
        "hormonal",
        "evaluator",
        "knowledge_extractor",
        "cbs",
    ]

    # Self-healing
    auto_heal_enabled: bool = True
    auto_heal_min_budget: int = 0  # Minimum tokens over voor healing
    auto_heal_model: str = ""  # Leeg = gebruikt model_light

    # Response evaluatie
    response_evaluation_enabled: bool = True
    response_evaluation_min_budget: int = 500  # Minimum tokens over voor evaluatie

    # Dashboard
    dashboard_enabled: bool = True
    dashboard_port: int = 8420
    dashboard_host: str = "127.0.0.1"
    dashboard_token: str = ""  # API token (leeg = geen auth, veilig op localhost)

    # Runtime settings (kunnen on-the-fly veranderen)
    streaming: bool = True


settings = Settings()
