"""Gedeelde state voor de Gitea extensie."""

from __future__ import annotations

from pathlib import Path
from typing import Any

gitea_url: str = ""
default_owner: str = ""
token_env: str = "CORTEX_GITEA_TOKEN"
data_dir: Path | None = None
