"""Gitea Git Server extensie."""

import sys
from pathlib import Path

_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

import _gitea_state as gitea_state

from cortexbot.extensions.base import Extension


class GiteaExtension(Extension):
    async def setup(self) -> None:
        config = self.context.config
        gitea_state.gitea_url = config.get("gitea_url", "https://git.jorisslagter.nl").rstrip("/")
        gitea_state.default_owner = config.get("default_owner", "")
        gitea_state.token_env = config.get("token_env", "CORTEX_GITEA_TOKEN")
        gitea_state.data_dir = self.context.data_dir

    async def teardown(self) -> None:
        gitea_state.gitea_url = ""
        gitea_state.default_owner = ""
        gitea_state.data_dir = None
