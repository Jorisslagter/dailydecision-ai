"""Configuratie via Pydantic Settings met CORTEX_ prefix."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CORTEX_",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    # OpenRouter
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Model tiers
    model_heavy: str = "z-ai/glm-5"
    model_medium: str = "z-ai/glm-4.7-flash"
    model_light: str = "meta-llama/llama-4-maverick"

    # Embedding model (voor deduplicatie)
    model_embedding: str = "openai/text-embedding-3-small"

    # Limieten
    daily_token_budget: int = 0  # 0 = uitgeschakeld (cost is primair)
    max_iterations: int = 25
    max_tokens_per_task: int = 0  # 0 = uitgeschakeld (cost is primair)
    daily_budget_usd: float = 10.00  # Dagelijks cost limiet in USD
    max_cost_per_task: float = 0.25  # Max cost per taak in USD (0 = geen limiet)

    # Platform tokens (optioneel -- worden gelezen door connection adapters)
    discord_bot_token: SecretStr = SecretStr("")

    # Sandbox
    sandbox_timeout: int = 30
    sandbox_memory_mb: int = 512
    sandbox_image: str = "python:3.12-slim"
    sandbox_container_name: str = "cortexbot-sandbox"

    # Paden
    workspace_dir: Path = Path(".")
    projects_dir: Path = Path("projects")
    identity_dir: Path = Path("data/identity")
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
    session_context_max_tokens: int = 4000
    compaction_token_threshold: int = 3000
    compaction_message_threshold: int = 30
    compaction_recent_keep: int = 6
    compaction_summary_max_tokens: int = 500

    # Connections
    connections_config_path: Path = Path("data/connections.json")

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

    # Skills
    skills_dir: Path = Path("data/skills")

    # MCP (Model Context Protocol)
    mcp_enabled: bool = True
    mcp_config_path: Path = Path("data/mcp.json")

    # Extensions
    extensions_enabled: bool = True
    extensions_dir: Path = Path("data/extensions")

    # Debounce / batching
    debounce_default_seconds: float = 1.5
    debounce_overrides: dict[str, float] = {"cli": 0.5, "serve-stdin": 0.5}
    debounce_max_wait_seconds: float = 5.0  # Harde limiet: batch wordt geforceerd na max_wait

    # Runtime settings (kunnen on-the-fly veranderen)
    streaming: bool = True


settings = Settings()
