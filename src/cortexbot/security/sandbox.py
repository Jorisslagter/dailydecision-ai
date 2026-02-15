"""Sandbox en host executors voor shell command execution.

DockerSandbox: veilige execution in een Docker container (default).
HostExecutor: directe execution op de host voor OWNER trust level.

Strategie:
- src/ wordt read-write gemount (agent kan eigen code wijzigen)
- tests/ wordt read-write gemount
- pyproject.toml etc. worden read-only gemount
- .env en data/ worden NIET gemount (secrets + database beschermd)
- /sandbox is een writable werkdirectory in de container
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from loguru import logger

# Veilige env vars die naar HostExecutor subprocess mogen.
# Voorkomt dat API keys, tokens etc. uitlekken via `env` / `printenv`.
_HOST_ENV_WHITELIST = frozenset({
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "LC_CTYPE",
    "TERM", "SHELL", "TMPDIR", "XDG_RUNTIME_DIR",
    "EDITOR", "VISUAL", "PAGER",
})


def _truncate_output(text: str, max_length: int = 50_000) -> str:
    """Kap output af als die te lang is."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "\n... (output afgekapt)"


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False


@runtime_checkable
class Executor(Protocol):
    """Protocol voor command executors (Docker sandbox, host, etc.)."""

    def execute(self, command: str, timeout: int | None = None) -> SandboxResult: ...


class DockerSandbox:
    """Beheert een Docker container als sandbox voor shell execution."""

    def __init__(
        self,
        workspace: Path,
        image: str = "python:3.12-slim",
        container_name: str = "cortexbot-sandbox",
        memory_mb: int = 512,
        timeout: int = 30,
        src_readonly: bool = True,
        network_mode: str = "none",
    ) -> None:
        self.workspace = workspace.resolve()
        self.image = image
        self.container_name = container_name
        self.memory_mb = memory_mb
        self.timeout = timeout
        self._src_readonly = src_readonly
        self._network_mode = network_mode
        self._running = False

    def _build_mounts(self) -> list[str]:
        """Bouw de volume mounts. Gevoelige bestanden worden uitgesloten."""
        mounts: list[str] = []
        ws = self.workspace
        ro_suffix = ":ro" if self._src_readonly else ""

        # src/ en tests/ zijn read-only by default (beschermt broncode)
        # projects/ blijft altijd read-write (agent bouwt projecten)
        for code_dir in ["src", "tests"]:
            path = ws / code_dir
            if path.exists():
                mounts.extend(["-v", f"{path}:/workspace/{code_dir}{ro_suffix}"])

        projects_path = ws / "projects"
        if projects_path.exists():
            mounts.extend(["-v", f"{projects_path}:/workspace/projects"])

        # Config bestanden read-only
        for ro_file in ["pyproject.toml", "uv.lock", ".python-version", "README.md"]:
            path = ws / ro_file
            if path.exists():
                mounts.extend(["-v", f"{path}:/workspace/{ro_file}:ro"])

        # logs/ read-only (agent kan logs bekijken)
        logs_path = ws / "logs"
        if logs_path.exists():
            mounts.extend(["-v", f"{logs_path}:/workspace/logs:ro"])

        # data/attachments/ read-only (bestanden verwerken in sandbox)
        attachments_path = ws / "data" / "attachments"
        if attachments_path.exists():
            mounts.extend(["-v", f"{attachments_path}:/workspace/data/attachments:ro"])

        return mounts

    def ensure_running(self) -> bool:
        """Zorg dat de sandbox container draait. Start hem als dat nodig is."""
        # Check of container al draait
        try:
            result = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", self.container_name],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and "true" in result.stdout.strip().lower():
                self._running = True
                return True
        except (subprocess.TimeoutExpired, OSError):
            pass

        # Start nieuwe container
        logger.info("Sandbox container starten: {}", self.container_name)
        try:
            # Verwijder eventuele gestopte container
            subprocess.run(
                ["docker", "rm", "-f", self.container_name],
                capture_output=True, timeout=10,
            )

            cmd = [
                "docker", "run", "-d",
                "--name", self.container_name,
                f"--memory={self.memory_mb}m",
                "--cpus=1",
                f"--network={self._network_mode}",
                *self._build_mounts(),
                "-w", "/workspace",
                self.image,
                "tail", "-f", "/dev/null",
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                logger.error("Container start mislukt: {}", result.stderr)
                return False

            # Maak een writable werkdirectory
            subprocess.run(
                ["docker", "exec", self.container_name, "mkdir", "-p", "/sandbox"],
                capture_output=True, timeout=5,
            )

            self._running = True
            logger.info("Sandbox container draait")
            return True

        except (subprocess.TimeoutExpired, OSError) as e:
            logger.error("Container start fout: {}", e)
            return False

    def execute(self, command: str, timeout: int | None = None) -> SandboxResult:
        """Voer een commando uit in de sandbox container."""
        timeout = timeout or self.timeout

        if not self._running and not self.ensure_running():
            return SandboxResult("", "Sandbox container kon niet gestart worden", 1)

        try:
            result = subprocess.run(
                ["docker", "exec", self.container_name, "sh", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            stdout = _truncate_output(result.stdout)
            stderr = _truncate_output(result.stderr)

            return SandboxResult(stdout, stderr, result.returncode)

        except subprocess.TimeoutExpired:
            logger.warning("Sandbox timeout na {}s: {}", timeout, command[:80])
            return SandboxResult("", f"Timeout na {timeout} seconden", 1, timed_out=True)
        except OSError as e:
            return SandboxResult("", f"Uitvoeringsfout: {e}", 1)

    def start_background(self, command: str) -> subprocess.Popen[str]:
        """Start een commando op de achtergrond in de sandbox container.

        Returns een Popen object dat stdout/stderr streamt.
        """
        if not self._running and not self.ensure_running():
            raise RuntimeError("Sandbox container kon niet gestart worden")

        return subprocess.Popen(
            ["docker", "exec", self.container_name, "sh", "-c", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=os.setsid,
        )

    def stop(self) -> None:
        """Stop en verwijder de sandbox container."""
        try:
            subprocess.run(
                ["docker", "rm", "-f", self.container_name],
                capture_output=True, timeout=10,
            )
            self._running = False
            logger.info("Sandbox container gestopt")
        except (subprocess.TimeoutExpired, OSError):
            pass

    @property
    def is_running(self) -> bool:
        return self._running


class HostExecutor:
    """Voert commando's direct uit op de host (alleen voor OWNER trust level).

    Gebruikt een whitelist van omgevingsvariabelen zodat API keys en tokens
    niet via `env` of `printenv` uitlekken naar de LLM.
    """

    def __init__(
        self,
        workspace: Path,
        timeout: int = 60,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.timeout = timeout
        # Bouw gefilterde environment: alleen whitelisted + eventuele extras
        self._env = {k: v for k, v in os.environ.items() if k in _HOST_ENV_WHITELIST}
        if extra_env:
            self._env.update(extra_env)

    @staticmethod
    def _is_env_access(command: str) -> bool:
        """Defense-in-depth: blokkeer .env / secrets access op host level."""
        import re
        patterns = [
            r"\bcat\s+.*\.env\b", r"\bless\s+.*\.env\b", r"\bhead\s+.*\.env\b",
            r"\btail\s+.*\.env\b", r"\bgrep\s+.*\.env\b", r"\bsource\s+.*\.env\b",
            r"\b(?:printenv|env)\s*[|>]", r"\bexport\s+-p\b",
        ]
        return any(re.search(p, command, re.IGNORECASE) for p in patterns)

    def execute(self, command: str, timeout: int | None = None) -> SandboxResult:
        """Voer een commando uit op de host met gefilterde environment."""
        timeout = timeout or self.timeout

        if self._is_env_access(command):
            logger.warning("HostExecutor .env access geblokkeerd: {}", command[:120])
            return SandboxResult("", "Toegang tot .env bestanden is niet toegestaan", 1)

        try:
            result = subprocess.run(
                ["sh", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.workspace,
                env=self._env,
            )

            stdout = _truncate_output(result.stdout)
            stderr = _truncate_output(result.stderr)

            return SandboxResult(stdout, stderr, result.returncode)

        except subprocess.TimeoutExpired:
            logger.warning("Host executor timeout na {}s: {}", timeout, command[:80])
            return SandboxResult("", f"Timeout na {timeout} seconden", 1, timed_out=True)
        except OSError as e:
            return SandboxResult("", f"Uitvoeringsfout: {e}", 1)

    def start_background(self, command: str) -> subprocess.Popen[str]:
        """Start een commando op de achtergrond op de host.

        Returns een Popen object dat stdout/stderr streamt.
        Raises RuntimeError als het commando .env access probeert.
        """
        if self._is_env_access(command):
            raise RuntimeError("Toegang tot .env bestanden is niet toegestaan")

        return subprocess.Popen(
            ["sh", "-c", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self.workspace,
            env=self._env,
            preexec_fn=os.setsid,
        )
