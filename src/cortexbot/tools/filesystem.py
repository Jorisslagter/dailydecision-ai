"""Filesystem tools: read_file, write_file, edit_file, list_dir -- workspace = projectroot."""

from __future__ import annotations

import asyncio
import fcntl
import json
import shutil
from pathlib import Path
from typing import Any

from loguru import logger

from cortexbot.models.types import PermissionLevel
from cortexbot.security.validation import is_safe_path
from cortexbot.tools.base import Tool


# Maximale grootte voor JSON-parsing poging (1MB)
_MAX_JSON_PARSE_SIZE = 1_000_000


async def _run_ruff_lint(path: str, workspace: Path) -> str:
    """Draai ruff linter op een bestand en fixeer automatisch waar mogelijk."""
    try:
        # Vind de ruff executable
        venv_ruff = workspace / ".venv" / "bin" / "ruff"
        if venv_ruff.exists():
            ruff_bin = str(venv_ruff)
        else:
            ruff_bin = "ruff"  # Fallback naar system ruff
        
        # Eerst: check voor fouten
        result = await asyncio.create_subprocess_exec(
            ruff_bin, "check", path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await result.communicate()
        
        output = stdout.decode() if stdout else ""
        if stderr:
            output += "\n" + stderr.decode()
        
        if result.returncode == 0:
            return ""  # Geen fouten
        
        # Probeer te fixen met --fix
        fix_result = await asyncio.create_subprocess_exec(
            ruff_bin, "check", path, "--fix",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        fix_stdout, fix_stderr = await fix_result.communicate()
        
        fix_output = fix_stdout.decode() if fix_stdout else ""
        if fix_stderr:
            fix_output += "\n" + fix_stderr.decode()
        
        if fix_output.strip():
            logger.info(f"Ruff auto-fix applied for {path}: {fix_output.strip()[:200]}")
        
        # Retourneer resterende fouten na fix
        return output.strip()
    except Exception as e:
        return f"Lint fout: {e}"


def _extract_code_from_json(content: str) -> str | None:
    """Probeer JSON-geformatteerde code te converteren naar platte tekst.

    Goedkopere LLM's sturen soms code als JSON-structuur. Herkent bekende patronen
    en converteert naar platte tekst. Geeft None terug als het patroon niet herkend wordt.
    """
    if len(content) > _MAX_JSON_PARSE_SIZE:
        return None

    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        # Geen geldige JSON -- gewone code, doorlaten
        return content

    # Patroon 1: List of strings -> join met newlines
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return "\n".join(parsed)

    # Patroon 2: Dict met bekende code keys
    if isinstance(parsed, dict):
        for key in ("code", "content", "source", "text", "body"):
            if key in parsed and isinstance(parsed[key], str):
                return parsed[key]

    # Patroon 3: List of dicts met line/content structuur
    if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
        # Check of items een "content" of "line" + "content" patroon hebben
        if all("content" in item and isinstance(item["content"], str) for item in parsed):
            return "\n".join(item["content"] for item in parsed)

    # Patroon 4: Geneste wrapper met file + content
    if isinstance(parsed, dict) and "file" in parsed:
        for key in ("content", "code", "source", "text", "body"):
            if key in parsed and isinstance(parsed[key], str):
                return parsed[key]

    # Patroon 5 (fallback): Verzamel alle string-waarden uit de JSON-structuur
    # Goedkope LLM's produceren bizarre structuren: nested dicts, booleans als values,
    # code als keys EN values. Best-effort extractie breekt de retry-loop.
    lines: list[str] = []
    _collect_strings(parsed, lines)
    if lines:
        return "\n".join(lines)

    # Geen herkend patroon
    return None


def _collect_strings(obj: object, out: list[str]) -> None:
    """Verzamel recursief alle string-waarden uit een JSON-structuur."""
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            _collect_strings(value, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_strings(item, out)


def _is_protected(path: Path, workspace: Path, patterns: list[str]) -> bool:
    """Check of een pad beschermd is tegen schrijven."""
    try:
        rel = path.resolve().relative_to(workspace.resolve())
    except ValueError:
        return True  # Buiten workspace = beschermd
    rel_str = str(rel)
    return any(rel_str == p or rel_str.startswith(p + "/") for p in patterns)


_MAX_READ_LIMIT = 500  # Max regels per read_file call
_MAX_READ_CHARS = 50_000  # Hard cap op output grootte


class ReadFile(Tool):
    name = "read_file"
    description = (
        "Lees de inhoud van een bestand binnen het project (inclusief broncode). "
        "Gebruik offset en limit om specifieke regels te lezen bij grote bestanden."
    )
    required_permission = PermissionLevel.READ

    def __init__(self, workspace: Path, protected_patterns: list[str] | None = None) -> None:
        self.workspace = workspace
        self.protected_patterns = protected_patterns or []

    async def execute(self, path: str = "", offset: int = 0, limit: int = 0, **kwargs: Any) -> str:
        if not path:
            return "Error: pad is vereist"
        if not is_safe_path(path, str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"

        target = Path(path)
        if not target.is_absolute():
            target = self.workspace / target

        if not target.exists():
            return f"Error: bestand '{path}' bestaat niet"
        if not target.is_file():
            return f"Error: '{path}' is geen bestand"

        # Beschermd bestand check (secrets, databases, identity)
        if _is_protected(target, self.workspace, self.protected_patterns):
            return f"Error: '{path}' is beschermd en kan niet gelezen worden"

        # Validatie: offset en limit moeten niet-negatief zijn
        offset = max(0, int(offset))
        limit = max(0, int(limit))
        if limit > _MAX_READ_LIMIT:
            limit = _MAX_READ_LIMIT
        # limit=0 betekent: lees alles (geen beperking)

        try:
            total_lines = 0
            selected: list[str] = []
            output_chars = 0
            truncated = False

            with open(target, encoding="utf-8", errors="replace") as f:
                for i, line in enumerate(f):
                    total_lines = i + 1
                    # Check of deze regel in het gewenste bereik valt
                    if i < offset:
                        continue
                    if limit > 0 and i >= offset + limit:
                        # We moeten nog doortellen voor total_lines
                        continue
                    # Hard cap op totale output grootte
                    output_chars += len(line)
                    if output_chars > _MAX_READ_CHARS:
                        truncated = True
                        # Stop met toevoegen maar tel door
                        continue
                    selected.append(f"{i + 1}: {line.rstrip()}")

            # Metadata header
            if limit > 0 or offset > 0:
                end_line = min(offset + (limit or total_lines), total_lines)
                header = f"[bestand: {total_lines} regels totaal, toon regels {offset + 1}-{end_line}]"
            else:
                header = f"[bestand: {total_lines} regels totaal]"

            if truncated:
                header += " (afgekapt na 50K tekens)"

            if not selected:
                return f"{header}\n(geen regels in dit bereik)"

            return header + "\n" + "\n".join(selected)
        except OSError as e:
            return f"Error bij lezen: {e}"

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Pad naar het bestand (relatief aan projectroot of absoluut)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Start bij regelnummer (0-indexed, default: 0 = begin van bestand)",
                },
                "limit": {
                    "type": "integer",
                    "description": f"Aantal regels om te lezen (default: 0 = alles, max: {_MAX_READ_LIMIT})",
                },
            },
            "required": ["path"],
        }


class WriteFile(Tool):
    name = "write_file"
    description = "Schrijf inhoud naar een bestand. Gebruik projects/ voor nieuwe projecten, src/cortexbot/ voor eigen code."
    required_permission = PermissionLevel.WRITE

    def __init__(self, workspace: Path, protected_patterns: list[str] | None = None) -> None:
        self.workspace = workspace
        self.protected_patterns = protected_patterns or []

    # Extensies waarbij JSON-achtige content vrijwel zeker fout is
    _CODE_EXTENSIONS = {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".rb",
        ".c", ".cpp", ".h", ".cs", ".sh", ".bash", ".zsh", ".yaml", ".yml",
        ".toml", ".cfg", ".ini", ".html", ".css", ".scss", ".vue", ".svelte",
    }

    async def execute(self, path: str = "", content: str = "", **kwargs: Any) -> str:
        if not path:
            return "Error: pad is vereist"
        # Forceer content naar string -- LLM stuurt soms een dict/list i.p.v. string
        if not isinstance(content, str):
            return (
                f"Error: content moet een string zijn, kreeg {type(content).__name__}. "
                "Stuur de broncode als platte tekst, niet als JSON-structuur."
            )
        # Detecteer JSON-geformatteerde content voor code bestanden
        # LLM stuurt soms code als JSON key-value structuur i.p.v. platte tekst
        ext = Path(path).suffix.lower()
        stripped = content.lstrip()
        if ext in self._CODE_EXTENSIONS and stripped and stripped[0] in "[{":
            # Sta toe als het een geldige data file is (bijv. .yaml met een list)
            # maar converteer JSON-arrays/objects als het broncode zou moeten zijn
            if ext not in {".yaml", ".yml"} or stripped[:2] in ["[{", "[["]:
                extracted = _extract_code_from_json(content)
                if extracted is None:
                    return (
                        "Error: content is JSON-geformateerd maar het patroon wordt niet herkend. "
                        "Stuur de volledige broncode als platte tekst-string, niet als JSON-structuur."
                    )
                if extracted != content:
                    logger.warning(
                        "write_file: JSON-content geconverteerd naar platte tekst voor '{}' "
                        "(origineel {} tekens -> {} tekens)",
                        path,
                        len(content),
                        len(extracted),
                    )
                    content = extracted
        if not is_safe_path(path, str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"

        target = Path(path)
        if not target.is_absolute():
            target = self.workspace / target

        if _is_protected(target, self.workspace, self.protected_patterns):
            return f"Error: '{path}' is beschermd en kan niet overschreven worden"

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            
            # Auto-lint voor Python bestanden
            lint_output = ""
            if target.suffix == ".py":
                lint_output = await _run_ruff_lint(str(target), self.workspace)
                if lint_output:
                    logger.warning(f"Lint warnings for {path}: {lint_output[:200]}")
            
            result_msg = f"Bestand geschreven: {path} ({len(content)} tekens)"
            if lint_output:
                result_msg += f"\n\n⚠️ **Lint warnings:**\n```\n{lint_output[:500]}"
                if len(lint_output) > 500:
                    result_msg += "\n... (meer)"
                result_msg += "```"
            
            return result_msg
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


class EditFile(Tool):
    name = "edit_file"
    description = (
        "Voer een gerichte string-vervanging uit in een bestand. "
        "Veiliger dan write_file omdat alleen het specifieke deel wijzigt. "
        "Geeft een fout als old_string niet gevonden wordt of niet uniek is "
        "(gebruik replace_all=true voor meerdere vervangingen)."
    )
    required_permission = PermissionLevel.WRITE

    def __init__(self, workspace: Path, protected_patterns: list[str] | None = None) -> None:
        self.workspace = workspace
        self.protected_patterns = protected_patterns or []

    async def execute(
        self,
        path: str = "",
        old_string: str = "",
        new_string: str = "",
        replace_all: bool = False,
        **kwargs: Any,
    ) -> str:
        if not path:
            return "Error: pad is vereist"
        if not old_string:
            return "Error: old_string is vereist"
        if old_string == new_string:
            return "Error: old_string en new_string zijn identiek"
        if not is_safe_path(path, str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"

        target = Path(path)
        if not target.is_absolute():
            target = self.workspace / target

        if not target.exists():
            return f"Error: bestand '{path}' bestaat niet"
        if not target.is_file():
            return f"Error: '{path}' is geen bestand"
        if _is_protected(target, self.workspace, self.protected_patterns):
            return f"Error: '{path}' is beschermd en kan niet bewerkt worden"

        try:
            content = target.read_text(encoding="utf-8")
        except OSError as e:
            return f"Error bij lezen: {e}"

        count = content.count(old_string)
        if count == 0:
            return "Error: old_string niet gevonden in het bestand"
        if count > 1 and not replace_all:
            return (
                f"Error: old_string komt {count}x voor. "
                "Geef meer context mee om de match uniek te maken, "
                "of gebruik replace_all=true om alle voorkomens te vervangen."
            )

        # Maak .bak backup voordat we wijzigen
        bak_path = target.with_suffix(target.suffix + ".bak")
        try:
            shutil.copy2(target, bak_path)
        except OSError:
            pass  # Best effort -- ga door als backup mislukt

        # Schrijf met file-lock om race conditions te voorkomen
        new_content = content.replace(old_string, new_string) if replace_all else content.replace(old_string, new_string, 1)
        try:
            with open(target, "w", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                f.write(new_content)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except OSError as e:
            return f"Error bij schrijven: {e}"

        # Auto-lint voor Python bestanden
        lint_output = ""
        if target.suffix == ".py":
            lint_output = await _run_ruff_lint(str(target), self.workspace)
            if lint_output:
                logger.warning(f"Lint warnings for {path}: {lint_output[:200]}")

        # Verwijder backup na succesvolle schrijfactie
        try:
            bak_path.unlink(missing_ok=True)
        except OSError:
            pass

        replacements = count if replace_all else 1
        result_msg = f"Bestand bewerkt: {path} ({replacements} vervanging{'en' if replacements > 1 else ''})"
        if lint_output:
            result_msg += f"\n\n⚠️ **Lint warnings:**\n```\n{lint_output[:500]}"
            if len(lint_output) > 500:
                result_msg += "\n... (meer)"
            result_msg += "```"
        
        return result_msg

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Pad naar het bestand (relatief aan projectroot of absoluut)",
                },
                "old_string": {
                    "type": "string",
                    "description": "De exacte tekst die vervangen moet worden",
                },
                "new_string": {
                    "type": "string",
                    "description": "De nieuwe tekst",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Vervang alle voorkomens (default: false, dan moet old_string uniek zijn)",
                },
            },
            "required": ["path", "old_string", "new_string"],
        }


class ListDir(Tool):
    name = "list_dir"
    description = "Toon de inhoud van een directory binnen het project"
    required_permission = PermissionLevel.READ

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    async def execute(self, path: str = ".", **kwargs: Any) -> str:
        if not is_safe_path(path, str(self.workspace)):
            return f"Error: pad '{path}' valt buiten de workspace"

        target = Path(path)
        if not target.is_absolute():
            target = self.workspace / target

        if not target.exists():
            return f"Error: directory '{path}' bestaat niet"
        if not target.is_dir():
            return f"Error: '{path}' is geen directory"
        try:
            entries = sorted(target.iterdir())
            lines = []
            for entry in entries[:100]:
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
                    "description": "Pad naar de directory (standaard: projectroot)",
                }
            },
        }
