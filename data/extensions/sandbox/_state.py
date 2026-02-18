"""Gedeelde state voor de sandbox extensie.

Gezet door SandboxExtension.setup(), gelezen door ManageSandbox tool.
Aparte module zodat __init__.py en tools.py hetzelfde module object delen
(voorkomt dual-import probleem met spec_from_file_location).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

config: dict[str, Any] | None = None
data_dir: Path | None = None
