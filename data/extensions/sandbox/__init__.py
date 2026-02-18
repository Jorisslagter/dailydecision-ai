"""Docker Sandbox Manager extensie."""

import sys
from pathlib import Path

_ext_dir = str(Path(__file__).resolve().parent)
if _ext_dir not in sys.path:
    sys.path.append(_ext_dir)

import _state as sandbox_state

from cortexbot.extensions.base import Extension


class SandboxExtension(Extension):
    async def setup(self) -> None:
        config = self.context.config
        sandbox_state.config = {
            "default_image": config.get("default_image", "ubuntu:24.04"),
            "default_memory": config.get("default_memory", "4g"),
            "default_cpus": config.get("default_cpus", "2"),
            "container_prefix": config.get("container_prefix", "cortex-sandbox-"),
            "exec_timeout": config.get("exec_timeout", 120),
            "create_timeout": config.get("create_timeout", 300),
        }
        sandbox_state.data_dir = self.context.data_dir

    async def teardown(self) -> None:
        sandbox_state.config = None
        sandbox_state.data_dir = None
