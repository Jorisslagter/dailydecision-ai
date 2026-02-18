"""Search tools: grep_search, glob_find -- zoeken in de workspace."""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any

from cortexbot.models.types import PermissionLevel
from cortexbot.security.validation import is_safe_path
from cortexbot.tools.base import Tool

# Directories die altijd geskipt worden
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache"}

# Max output grootte (20KB)
_MAX_OUTPUT_BYTES = 20_000

# Max bestandsgrootte om te doorzoeken (1MB)
_MAX_FILE_SIZE = 1_000_000


def _is_binary(path: Path) -> bool:
    """Snelle check of een bestand binair is (eerste 8KB)."""
    try:
        with open(path, "rb") as f:
            chunk = f.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def _should_skip_dir(name: str) -> bool:
    return name in _SKIP_DIRS or name.startswith(".")


class GrepSearch(Tool):
    name = "grep_search"
    description = (
        "Zoek met een regex patroon in bestandsinhoud binnen het project. "
        "Skipt automatisch .git, node_modules, __pycache__, .venv en binaire bestanden."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(
        self,
        pattern: str = "",
        glob: str = "",
        output_mode: str = "content",
        context_lines: int = 0,
        max_results: int = 50,
        path: str = ".",
        **kwargs: Any,
    ) -> str:
        if not pattern:
            return "Error: pattern is vereist"

        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return f"Error: ongeldig regex patroon: {e}"

        search_dir = Path(path)
        if not search_dir.is_absolute():
            search_dir = self.workspace / search_dir
        search_dir = search_dir.resolve()

        if not is_safe_path(str(search_dir), str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"
        if not search_dir.exists():
            return f"Error: pad '{path}' bestaat niet"

        max_results = min(max_results, 200)
        context_lines = min(context_lines, 5)
        output_size = 0
        results: list[str] = []
        match_count = 0
        files_searched = 0

        files_with_matches = 0

        # Ondersteun zowel bestanden als directories
        if search_dir.is_file():
            # Enkel bestand: zoek er direct in
            if search_dir.stat().st_size > _MAX_FILE_SIZE or _is_binary(search_dir):
                return f"Error: bestand '{path}' is te groot of binair"
            try:
                lines = search_dir.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError as e:
                return f"Error: kan bestand niet lezen: {e}"
            files_searched = 1
            rel_path = search_dir.relative_to(self.workspace)
            for i, line in enumerate(lines):
                if not regex.search(line):
                    continue
                match_count += 1
                if files_with_matches == 0:
                    files_with_matches = 1
                if output_mode == "files_only":
                    results.append(str(rel_path))
                    break
                elif output_mode != "count":
                    if context_lines > 0:
                        start = max(0, i - context_lines)
                        end = min(len(lines), i + context_lines + 1)
                        snippet = "\n".join(
                            f"  {n + 1}: {lines[n]}" for n in range(start, end)
                        )
                        entry = f"{rel_path}:{i + 1}:\n{snippet}"
                    else:
                        entry = f"{rel_path}:{i + 1}: {line.rstrip()}"
                    output_size += len(entry)
                    if output_size > _MAX_OUTPUT_BYTES:
                        results.append("... (output afgekapt op 20KB)")
                        break
                    results.append(entry)
                    if len(results) >= max_results:
                        results.append(f"... ({match_count}+ matches, afgekapt op {max_results})")
                        break
            if output_mode == "count":
                return f"{match_count} matches in {files_searched} doorzochte bestanden"
            if not results:
                return f"Geen matches gevonden voor '{pattern}' ({files_searched} bestanden doorzocht)"
            summary = self._summary(match_count, files_with_matches, files_searched, output_size)
            return "\n".join(results) + "\n" + summary

        if not search_dir.is_dir():
            return f"Error: '{path}' is geen directory of bestand"

        early_exit = False
        for dirpath, dirnames, filenames in os.walk(search_dir):
            if early_exit:
                break
            # Filter directories in-place
            dirnames[:] = [d for d in dirnames if not _should_skip_dir(d)]

            for filename in filenames:
                filepath = Path(dirpath) / filename

                # Glob filter
                if glob and not fnmatch.fnmatch(filename, glob):
                    continue

                # Skip grote en binaire bestanden
                try:
                    if filepath.stat().st_size > _MAX_FILE_SIZE:
                        continue
                except OSError:
                    continue

                if _is_binary(filepath):
                    continue

                files_searched += 1

                try:
                    lines = filepath.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue

                rel_path = filepath.relative_to(self.workspace)
                file_had_match = False

                for i, line in enumerate(lines):
                    if not regex.search(line):
                        continue

                    match_count += 1
                    if not file_had_match:
                        file_had_match = True
                        files_with_matches += 1

                    if output_mode == "files_only":
                        entry = str(rel_path)
                        if entry not in results:
                            results.append(entry)
                        break  # 1 match per file is genoeg
                    elif output_mode == "count":
                        # Tellen, voegen we later samen
                        pass
                    else:
                        # content mode
                        if context_lines > 0:
                            start = max(0, i - context_lines)
                            end = min(len(lines), i + context_lines + 1)
                            snippet = "\n".join(
                                f"  {n + 1}: {lines[n]}"
                                for n in range(start, end)
                            )
                            entry = f"{rel_path}:{i + 1}:\n{snippet}"
                        else:
                            entry = f"{rel_path}:{i + 1}: {line.rstrip()}"

                        output_size += len(entry)
                        if output_size > _MAX_OUTPUT_BYTES:
                            results.append("... (output afgekapt op 20KB)")
                            early_exit = True
                            break

                        results.append(entry)

                    if len(results) >= max_results:
                        results.append(f"... ({match_count}+ matches, afgekapt op {max_results})")
                        early_exit = True
                        break

        if output_mode == "count":
            return f"{match_count} matches in {files_searched} doorzochte bestanden"

        if not results:
            return f"Geen matches gevonden voor '{pattern}' ({files_searched} bestanden doorzocht)"

        summary = self._summary(match_count, files_with_matches, files_searched, output_size)
        return "\n".join(results) + "\n" + summary

    @staticmethod
    def _summary(match_count: int, files_with_matches: int, files_searched: int, output_bytes: int) -> str:
        """Geef een samenvattingsregel voor de LLM."""
        out_kb = output_bytes / 1024
        max_kb = _MAX_OUTPUT_BYTES / 1024
        return f"[grep: {match_count} matches in {files_with_matches} bestanden, {files_searched} bestanden doorzocht, output: {out_kb:.0f}KB/{max_kb:.0f}KB]"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex patroon om te zoeken",
                },
                "glob": {
                    "type": "string",
                    "description": "Bestandsnaam filter (bijv. '*.py', '*.ts')",
                },
                "output_mode": {
                    "type": "string",
                    "enum": ["content", "files_only", "count"],
                    "description": "Output modus: content (default), files_only, of count",
                },
                "context_lines": {
                    "type": "integer",
                    "description": "Aantal context-regels boven en onder elke match (0-5)",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum aantal resultaten (default 50, max 200)",
                },
                "path": {
                    "type": "string",
                    "description": "Directory of bestand om in te zoeken (default: projectroot)",
                },
            },
            "required": ["pattern"],
        }


class GlobFind(Tool):
    name = "glob_find"
    description = (
        "Zoek bestanden op naam/patroon binnen het project. "
        "Resultaten zijn gesorteerd op laatst gewijzigd (nieuwste eerst)."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, workspace: Path, protected_patterns: list[str] | None = None) -> None:
        self.workspace = workspace
        self.protected_patterns = protected_patterns or []

    def _is_protected_result(self, filepath: Path) -> bool:
        """Check of een zoekresultaat beschermd is en gefilterd moet worden."""
        try:
            rel = filepath.resolve().relative_to(self.workspace.resolve())
        except ValueError:
            return True
        rel_str = str(rel)
        return any(rel_str == p or rel_str.startswith(p + "/") for p in self.protected_patterns)

    async def execute(
        self,
        pattern: str = "",
        path: str = ".",
        max_results: int = 50,
        **kwargs: Any,
    ) -> str:
        if not pattern:
            return "Error: pattern is vereist"

        search_dir = Path(path)
        if not search_dir.is_absolute():
            search_dir = self.workspace / search_dir
        search_dir = search_dir.resolve()

        if not is_safe_path(str(search_dir), str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"
        if not search_dir.is_dir():
            return f"Error: '{path}' is geen directory"

        max_results = min(max_results, 500)
        matches: list[tuple[float, Path]] = []

        for filepath in search_dir.rglob(pattern):
            # Skip verborgen dirs en standaard ignores
            parts = filepath.relative_to(search_dir).parts
            if any(_should_skip_dir(p) for p in parts[:-1]):
                continue

            if filepath.is_file():
                # Filter beschermde bestanden uit resultaten
                if self._is_protected_result(filepath):
                    continue
                try:
                    mtime = filepath.stat().st_mtime
                except OSError:
                    mtime = 0
                matches.append((mtime, filepath))

        # Sorteer op mtime (nieuwste eerst)
        matches.sort(key=lambda x: x[0], reverse=True)

        if not matches:
            return f"Geen bestanden gevonden voor patroon '{pattern}'"

        lines = []
        for mtime, filepath in matches[:max_results]:
            rel = filepath.relative_to(self.workspace)
            lines.append(str(rel))

        result = "\n".join(lines)
        if len(matches) > max_results:
            result += f"\n... en {len(matches) - max_results} meer"
        return result

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob patroon (bijv. '*.py', 'test_*.py', '**/*.ts')",
                },
                "path": {
                    "type": "string",
                    "description": "Subdirectory om in te zoeken (default: projectroot)",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum aantal resultaten (default 50, max 500)",
                },
            },
            "required": ["pattern"],
        }
