"""Input sanitization en injection pattern detectie."""

from __future__ import annotations

import re

# Gevaarlijke patronen in gebruikersinvoer
_INJECTION_PATTERNS = [
    re.compile(r";\s*(?:rm|del|format|mkfs|dd)\s", re.IGNORECASE),
    re.compile(r"\|\s*(?:rm|del)\s", re.IGNORECASE),
    re.compile(r"&&\s*(?:rm|del|format)\s", re.IGNORECASE),
    re.compile(r"`[^`]*(?:rm|del|curl|wget)[^`]*`", re.IGNORECASE),
    re.compile(r"\$\([^)]*(?:rm|del|curl|wget)[^)]*\)", re.IGNORECASE),
    re.compile(r">\s*/dev/sd[a-z]", re.IGNORECASE),
    re.compile(r"(?:sudo|su)\s+(?:rm|chmod|chown)", re.IGNORECASE),
]

# Max lengtes
MAX_INPUT_LENGTH = 10_000
MAX_ARGUMENT_LENGTH = 5_000


def sanitize_input(text: str) -> str:
    """Basis sanitization van gebruikersinvoer."""
    text = text.strip()
    if len(text) > MAX_INPUT_LENGTH:
        text = text[:MAX_INPUT_LENGTH]
    # Verwijder null bytes
    text = text.replace("\x00", "")
    return text


def detect_injection(text: str) -> list[str]:
    """Detecteer mogelijke injection patronen. Retourneert lijst van waarschuwingen."""
    warnings: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            warnings.append(f"Verdacht patroon gedetecteerd: {pattern.pattern[:50]}")
    return warnings


def validate_tool_arguments(arguments: dict) -> list[str]:
    """Valideer tool argumenten op gevaarlijke waarden."""
    warnings: list[str] = []
    for key, value in arguments.items():
        if isinstance(value, str):
            if len(value) > MAX_ARGUMENT_LENGTH:
                warnings.append(f"Argument '{key}' overschrijdt max lengte")
            arg_warnings = detect_injection(value)
            warnings.extend(arg_warnings)
    return warnings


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
