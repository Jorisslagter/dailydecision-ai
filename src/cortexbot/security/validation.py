"""Input sanitization en injection pattern detectie."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Gevaarlijke patronen in gebruikersinvoer (alle tools)
_INJECTION_PATTERNS = [
    re.compile(r";\s*(?:rm|del|format|mkfs|dd)\s", re.IGNORECASE),
    re.compile(r"\|\s*(?:rm|del)\s", re.IGNORECASE),
    re.compile(r"&&\s*(?:rm|del|format)\s", re.IGNORECASE),
    re.compile(r"`[^`]*\b(?:rm|del|curl|wget)\b[^`]*`", re.IGNORECASE),
    re.compile(r"\$\([^)]*\b(?:rm|del|curl|wget)\b[^)]*\)", re.IGNORECASE),
    re.compile(r">\s*/dev/sd[a-z]", re.IGNORECASE),
    re.compile(r"(?:sudo|su)\s+(?:rm|chmod|chown)", re.IGNORECASE),
    # Reverse shell patronen
    re.compile(r"\bbash\s+-i\s+>", re.IGNORECASE),
    re.compile(r"\bnc\s+-[elp]", re.IGNORECASE),
    re.compile(r"/dev/tcp/", re.IGNORECASE),
]

# Shell-specifieke patronen: alleen voor shell_exec (niet voor file tools)
_SHELL_INJECTION_PATTERNS = [
    re.compile(r"\b(?:cat|less|more|head|tail|vim|nano|bat)\s+[^\n]*\.env\b", re.IGNORECASE),
    re.compile(r"\bgrep\s+[^\n]*\.env\b", re.IGNORECASE),
    re.compile(r"\bprintenv\b", re.IGNORECASE),
    re.compile(r"\b(?:env|set)\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"\benv\s*\|", re.IGNORECASE),
    re.compile(r"\bsource\s+[^\n]*\.env\b", re.IGNORECASE),
    re.compile(r"\bexport\s+-p\b", re.IGNORECASE),
]

# Max lengtes
MAX_INPUT_LENGTH = 10_000
MAX_ARGUMENT_LENGTH = 5_000


@dataclass
class InjectionDetectionResult:
    """Resultaat van injection detectie."""
    blocked: bool = False
    warnings: list[str] = field(default_factory=list)
    matched_patterns: list[str] = field(default_factory=list)


def sanitize_input(text: str) -> str:
    """Basis sanitization van gebruikersinvoer."""
    text = text.strip()
    if len(text) > MAX_INPUT_LENGTH:
        text = text[:MAX_INPUT_LENGTH]
    # Verwijder null bytes
    text = text.replace("\x00", "")
    return text


def detect_injection(text: str, *, shell_context: bool = False) -> InjectionDetectionResult:
    """Detecteer en blokkeer injection patronen.

    Als shell_context=True worden ook shell-specifieke patronen
    (.env exfiltratie) gecheckt.

    Retourneert InjectionDetectionResult met blocked=True als gevaarlijke
    patronen gedetecteerd worden.
    """
    result = InjectionDetectionResult()
    patterns = _INJECTION_PATTERNS
    if shell_context:
        patterns = _INJECTION_PATTERNS + _SHELL_INJECTION_PATTERNS
    for pattern in patterns:
        if pattern.search(text):
            result.blocked = True
            result.matched_patterns.append(pattern.pattern[:80])
            result.warnings.append(f"Verdacht patroon gedetecteerd: {pattern.pattern[:50]}")
    return result


def validate_tool_arguments(arguments: dict, *, tool_name: str = "") -> InjectionDetectionResult:
    """Valideer tool argumenten op gevaarlijke waarden.

    Shell-specifieke patronen (.env exfiltratie) worden alleen gecheckt
    voor shell_exec. File tools hebben al protected_patterns bescherming.

    Retourneert InjectionDetectionResult. blocked=True als een argument
    een injection patroon bevat.
    """
    is_shell = tool_name in ("shell_exec",)
    combined = InjectionDetectionResult()
    for key, value in arguments.items():
        if isinstance(value, str):
            if len(value) > MAX_ARGUMENT_LENGTH:
                combined.warnings.append(f"Argument '{key}' overschrijdt max lengte")
            arg_result = detect_injection(value, shell_context=is_shell)
            if arg_result.blocked:
                combined.blocked = True
                combined.matched_patterns.extend(arg_result.matched_patterns)
            combined.warnings.extend(arg_result.warnings)
    return combined


def is_safe_path(path: str, workspace: str) -> bool:
    """Check of een pad binnen de workspace valt, inclusief symlink detectie."""
    from pathlib import Path
    try:
        target = Path(path)
        workspace_resolved = Path(workspace).resolve()

        # Relatieve paden resolven ten opzichte van workspace, niet cwd
        if not target.is_absolute():
            target = workspace_resolved / target

        resolved = target.resolve()
        if not str(resolved).startswith(str(workspace_resolved)):
            return False

        # Extra check: detecteer symlinks die naar buiten wijzen
        current = Path(resolved.anchor)
        for part in target.parts[1:]:
            current = current / part
            if current.exists() and current.is_symlink():
                link_target = current.resolve()
                if not str(link_target).startswith(str(workspace_resolved)):
                    return False

        return True
    except (ValueError, OSError):
        return False
