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
    model_heavy: str = "zhipu/glm-5"
    model_medium: str = "zhipu/glm-4-flash"
    model_light: str = "meta-llama/llama-4-maverick"

    # Limieten
    daily_token_budget: int = 500_000
    max_iterations: int = 25
    max_tokens_per_task: int = 100_000

    # Sandbox
    sandbox_timeout: int = 30
    sandbox_memory_mb: int = 512

    # Paden
    workspace_dir: Path = Path(".")
    db_path: Path = Path("data/cortexbot.db")
    log_dir: Path = Path("logs")

    # Geheugen
    short_term_ttl_hours: int = 24
    promotion_threshold: int = 3


settings = Settings()
