"""Filesystem tools: read_file, write_file, list_dir -- workspace-restricted."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cortexbot.models.types import PermissionLevel
from cortexbot.security.validation import is_safe_path
from cortexbot.tools.base import Tool


class ReadFile(Tool):
    name = "read_file"
    description = "Lees de inhoud van een bestand binnen de workspace"
    required_permission = PermissionLevel.READ

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, path: str = "", **kwargs: Any) -> str:
        if not path:
            return "Error: pad is vereist"
        if not is_safe_path(path, str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"
        target = Path(path)
        if not target.exists():
            return f"Error: bestand '{path}' bestaat niet"
        if not target.is_file():
            return f"Error: '{path}' is geen bestand"
        try:
            content = target.read_text(encoding="utf-8", errors="replace")
            if len(content) > 50_000:
                content = content[:50_000] + "\n... (afgekapt na 50K tekens)"
            return content
        except OSError as e:
            return f"Error bij lezen: {e}"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Pad naar het bestand (relatief of absoluut binnen workspace)",
                }
            },
            "required": ["path"],
        }


class WriteFile(Tool):
    name = "write_file"
    description = "Schrijf inhoud naar een bestand binnen de workspace"
    required_permission = PermissionLevel.WRITE

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, path: str = "", content: str = "", **kwargs: Any) -> str:
        if not path:
            return "Error: pad is vereist"
        if not is_safe_path(path, str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"
        target = Path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"Bestand geschreven: {path} ({len(content)} tekens)"
        except OSError as e:
            return f"Error bij schrijven: {e}"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Pad naar het bestand",
                },
                "content": {
                    "type": "string",
                    "description": "Te schrijven inhoud",
                },
            },
            "required": ["path", "content"],
        }


class ListDir(Tool):
    name = "list_dir"
    description = "Toon de inhoud van een directory binnen de workspace"
    required_permission = PermissionLevel.READ

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, path: str = ".", **kwargs: Any) -> str:
        if not is_safe_path(path, str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"
        target = Path(path)
        if not target.exists():
            return f"Error: directory '{path}' bestaat niet"
        if not target.is_dir():
            return f"Error: '{path}' is geen directory"
        try:
            entries = sorted(target.iterdir())
            lines = []
            for entry in entries[:100]:  # Max 100 entries
                prefix = "d" if entry.is_dir() else "f"
                lines.append(f"[{prefix}] {entry.name}")
            result = "\n".join(lines)
            if len(entries) > 100:
                result += f"\n... en {len(entries) - 100} meer"
            return result or "(lege directory)"
        except OSError as e:
            return f"Error bij lezen directory: {e}"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Pad naar de directory (standaard: huidige directory)",
                }
            },
        }
