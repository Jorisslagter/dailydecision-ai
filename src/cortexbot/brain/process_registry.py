"""ProcessRegistry -- in-memory registry voor achtergrondprocessen.

Beheert processen die via shell_exec met background=True gestart zijn.
Gebruikt deque buffers voor geheugen-veilige output capture en atexit
handlers voor cleanup bij onverwachte shutdown.
"""

from __future__ import annotations

import asyncio
import atexit
import os
import signal
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loguru import logger


class ProcessStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    TIMED_OUT = "timed_out"
    KILLED = "killed"


@dataclass
class BackgroundProcess:
    id: str  # "proc-1", "proc-2", etc.
    command: str
    pid: int
    started_at: float
    timeout: float | None
    status: ProcessStatus
    exit_code: int | None = None
    stdout_buffer: deque[str] = field(default_factory=lambda: deque(maxlen=1000))
    stderr_buffer: deque[str] = field(default_factory=lambda: deque(maxlen=1000))
    _popen: subprocess.Popen[str] | None = field(default=None, repr=False)
    _reader_task: asyncio.Task[None] | None = field(default=None, repr=False)
    _timeout_task: asyncio.Task[None] | None = field(default=None, repr=False)


class ProcessRegistry:
    """Registry voor achtergrondprocessen met output streaming en lifecycle management."""

    _MAX_PROCESSES = 10
    _MAX_BUFFER_LINES = 1000

    def __init__(self) -> None:
        self._processes: dict[str, BackgroundProcess] = {}
        self._counter = 0
        self._completed_queue: list[tuple[str, int]] = []  # (id, exit_code)
        self._registered_atexit = False

    def _ensure_atexit(self) -> None:
        """Registreer atexit handler zodat processen opgeruimd worden bij crash."""
        if not self._registered_atexit:
            atexit.register(self._atexit_cleanup)
            self._registered_atexit = True

    def _atexit_cleanup(self) -> None:
        """Synchrone cleanup bij exit -- stop alle lopende processen."""
        for proc in self._processes.values():
            if proc.status == ProcessStatus.RUNNING and proc._popen:
                try:
                    os.killpg(os.getpgid(proc._popen.pid), signal.SIGTERM)
                except (ProcessLookupError, OSError):
                    pass

    async def start(
        self,
        command: str,
        executor_cwd: Any,  # Path
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> BackgroundProcess:
        """Start een commando op de achtergrond.

        Raises ValueError als het maximum aantal processen bereikt is.
        """
        # Controleer limiet
        active = sum(1 for p in self._processes.values() if p.status == ProcessStatus.RUNNING)
        if active >= self._MAX_PROCESSES:
            raise ValueError(
                f"Maximum aantal achtergrondprocessen bereikt ({self._MAX_PROCESSES}). "
                "Stop een bestaand proces eerst."
            )

        self._ensure_atexit()
        self._counter += 1
        proc_id = f"proc-{self._counter}"

        # Start subprocess met eigen procesgroep (voor clean shutdown)
        popen = subprocess.Popen(
            ["sh", "-c", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(executor_cwd),
            env=env,
            preexec_fn=os.setsid,
        )

        proc = BackgroundProcess(
            id=proc_id,
            command=command,
            pid=popen.pid,
            started_at=time.monotonic(),
            timeout=timeout,
            status=ProcessStatus.RUNNING,
            _popen=popen,
        )

        self._processes[proc_id] = proc

        # Start async output readers
        loop = asyncio.get_event_loop()
        proc._reader_task = asyncio.create_task(
            self._read_output(proc, popen, loop)
        )

        # Start timeout task als nodig
        if timeout:
            proc._timeout_task = asyncio.create_task(
                self._timeout_watcher(proc, timeout)
            )

        logger.info("Achtergrondproces gestart: {} (pid={}, cmd={})", proc_id, popen.pid, command[:80])
        return proc

    async def _read_output(
        self,
        proc: BackgroundProcess,
        popen: subprocess.Popen[str],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Lees stdout en stderr in een achtergrond-task zonder de event loop te blokkeren."""
        try:
            # Lees stdout en stderr parallel
            async def _read_stream(
                stream: Any, buffer: deque[str],
            ) -> None:
                while True:
                    line = await loop.run_in_executor(None, stream.readline)
                    if not line:
                        break
                    buffer.append(line.rstrip("\n"))

            await asyncio.gather(
                _read_stream(popen.stdout, proc.stdout_buffer),
                _read_stream(popen.stderr, proc.stderr_buffer),
            )

            # Wacht op exit
            exit_code = await loop.run_in_executor(None, popen.wait)
            proc.exit_code = exit_code

            if proc.status == ProcessStatus.RUNNING:
                proc.status = ProcessStatus.COMPLETED
                self._completed_queue.append((proc.id, exit_code))
                logger.info("Achtergrondproces klaar: {} (exit={})", proc.id, exit_code)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("Fout bij lezen output van {}: {}", proc.id, e)
            proc.status = ProcessStatus.COMPLETED
            proc.exit_code = -1

    async def _timeout_watcher(self, proc: BackgroundProcess, timeout: float) -> None:
        """Kill het proces na timeout seconden."""
        try:
            await asyncio.sleep(timeout)
            if proc.status == ProcessStatus.RUNNING:
                proc.status = ProcessStatus.TIMED_OUT
                if proc._popen:
                    try:
                        os.killpg(os.getpgid(proc._popen.pid), signal.SIGTERM)
                    except (ProcessLookupError, OSError):
                        pass
                proc.exit_code = -1
                self._completed_queue.append((proc.id, -1))
                logger.warning("Achtergrondproces timeout: {} (na {}s)", proc.id, timeout)
        except asyncio.CancelledError:
            pass

    def get(self, process_id: str) -> BackgroundProcess | None:
        """Haal een proces op via ID."""
        return self._processes.get(process_id)

    def get_output(self, process_id: str, tail: int = 50) -> str | None:
        """Haal de laatste N regels output op van een proces."""
        proc = self._processes.get(process_id)
        if proc is None:
            return None

        lines: list[str] = []
        stdout = list(proc.stdout_buffer)
        stderr = list(proc.stderr_buffer)

        if stdout:
            lines.extend(stdout[-tail:])
        if stderr:
            lines.append("--- STDERR ---")
            lines.extend(stderr[-tail:])

        if not lines:
            return "(nog geen output)"

        return "\n".join(lines)

    async def kill(self, process_id: str) -> bool:
        """Stop een lopend proces. Returns True als gestopt, False als niet gevonden."""
        proc = self._processes.get(process_id)
        if proc is None:
            return False

        if proc.status != ProcessStatus.RUNNING:
            return True  # Al gestopt

        proc.status = ProcessStatus.KILLED
        if proc._popen:
            try:
                os.killpg(os.getpgid(proc._popen.pid), signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass

        if proc._reader_task and not proc._reader_task.done():
            proc._reader_task.cancel()
        if proc._timeout_task and not proc._timeout_task.done():
            proc._timeout_task.cancel()

        proc.exit_code = -1
        logger.info("Achtergrondproces gestopt: {}", process_id)
        return True

    async def wait(self, process_id: str, timeout: float = 30) -> BackgroundProcess | None:
        """Wacht tot een proces klaar is (max timeout seconden)."""
        proc = self._processes.get(process_id)
        if proc is None:
            return None

        if proc.status != ProcessStatus.RUNNING:
            return proc

        if proc._reader_task:
            try:
                await asyncio.wait_for(
                    asyncio.shield(proc._reader_task), timeout=timeout
                )
            except asyncio.TimeoutError:
                pass

        return proc

    def drain_completed(self) -> list[tuple[str, int]]:
        """Haal voltooide processen op voor LLM notificaties. Leegt de queue."""
        if not self._completed_queue:
            return []
        result = self._completed_queue[:5]  # Max 5 per keer
        self._completed_queue = self._completed_queue[5:]
        return result

    def list_all(self) -> list[BackgroundProcess]:
        """Geef alle processen terug."""
        return list(self._processes.values())

    async def cleanup(self) -> None:
        """Stop alle lopende processen. Roep aan bij shutdown."""
        for proc_id in list(self._processes.keys()):
            proc = self._processes[proc_id]
            if proc.status == ProcessStatus.RUNNING:
                await self.kill(proc_id)

        # Wacht kort zodat processes echt stoppen
        await asyncio.sleep(0.1)
        logger.info("ProcessRegistry cleanup voltooid ({} processen)", len(self._processes))

    def get_display_lines(self) -> list[str]:
        """Geef ANSI-geformateerde regels voor de ThinkingIndicator."""
        lines: list[str] = []
        for proc in self._processes.values():
            if proc.status != ProcessStatus.RUNNING:
                continue
            elapsed = time.monotonic() - proc.started_at
            cmd_short = proc.command[:40] + "..." if len(proc.command) > 40 else proc.command
            lines.append(
                f"    \033[2m{proc.id}\033[0m "
                f"\033[33m{cmd_short}\033[0m "
                f"\033[2m({elapsed:.0f}s)\033[0m"
            )
        return lines
