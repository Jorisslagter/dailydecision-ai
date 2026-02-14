"""Subprocess sandbox met whitelist, timeout en workspace restrictie."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

# Whitelist van toegestane commando's (review feedback: geen bare-metal exec)
ALLOWED_COMMANDS = frozenset({
    "ls", "cat", "head", "tail", "wc", "grep", "find", "echo",
    "python", "python3", "pip", "uv",
    "git", "diff", "patch",
    "date", "whoami", "pwd", "env",
    "mkdir", "cp", "mv", "touch",
    "curl", "wget",
})


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False


def execute_sandboxed(
    command: str,
    workspace: Path,
    timeout: int = 30,
    max_output: int = 50_000,
) -> SandboxResult:
    """Voer een commando uit in een sandbox met beperkingen."""
    # Parse het basis-commando
    parts = command.strip().split()
    if not parts:
        return SandboxResult("", "Leeg commando", 1)

    base_cmd = parts[0].split("/")[-1]  # Strip pad prefix
    if base_cmd not in ALLOWED_COMMANDS:
        return SandboxResult(
            "", f"Commando '{base_cmd}' staat niet op de whitelist. "
            f"Toegestaan: {', '.join(sorted(ALLOWED_COMMANDS))}", 1
        )

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = result.stdout[:max_output]
        stderr = result.stderr[:max_output]
        if len(result.stdout) > max_output:
            stdout += "\n... (output afgekapt)"
        return SandboxResult(stdout, stderr, result.returncode)
    except subprocess.TimeoutExpired:
        logger.warning("Commando timeout na {}s: {}", timeout, command[:50])
        return SandboxResult("", f"Timeout na {timeout} seconden", 1, timed_out=True)
    except OSError as e:
        return SandboxResult("", f"Uitvoeringsfout: {e}", 1)
