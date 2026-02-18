"""Prefetch -- data ophalen voor LLM-call zodat purposes 0 tool calls nodig hebben.

Voert een DAG van stappen uit (command/tool), groepeert per dependency-level,
en injecteert resultaten als variabelen in de prompt template.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from typing import Any

from loguru import logger

# Max gelijktijdige prefetch operaties (voorkom N+1 explosie bij for_each)
_DEFAULT_MAX_CONCURRENCY = 5
_DEFAULT_TIMEOUT = 60


def _parse_items(raw: str) -> list[str]:
    """Parse raw output naar een lijst items.

    Ondersteunt:
    - JSON array van strings: ["a", "b"]
    - JSON array van objects: [{"email": "a"}, ...] -> pakt eerste string-waarde
    - Newline-separated plain text
    """
    raw = raw.strip()
    if not raw:
        return []

    # Probeer JSON
    if raw.startswith("["):
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                items = []
                for item in data:
                    if isinstance(item, str):
                        items.append(item)
                    elif isinstance(item, dict):
                        # Pak eerste string-waarde (typisch 'email' of 'account')
                        for v in item.values():
                            if isinstance(v, str) and v:
                                items.append(v)
                                break
                    else:
                        items.append(str(item))
                return items
        except json.JSONDecodeError:
            pass

    # Fallback: newline-separated
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _validate_dag(steps: dict[str, dict[str, Any]]) -> list[str]:
    """Valideer DAG op cycles. Retourneert lijst van fouten (leeg = OK)."""
    errors: list[str] = []

    # Check dat after/for_each targets bestaan
    for name, step in steps.items():
        for dep_field in ("after", "for_each"):
            dep = step.get(dep_field)
            if dep and dep not in steps:
                errors.append(f"Stap '{name}' verwijst naar onbekende stap '{dep}' via {dep_field}")

    # Cycle detectie via Kahn's
    in_degree: dict[str, int] = {name: 0 for name in steps}
    for name, step in steps.items():
        for dep_field in ("after", "for_each"):
            dep = step.get(dep_field)
            if dep and dep in steps:
                in_degree[name] += 1

    queue = [n for n, d in in_degree.items() if d == 0]
    visited = 0
    temp_in = dict(in_degree)

    while queue:
        node = queue.pop(0)
        visited += 1
        # Vind alle nodes die van deze afhangen
        for name, step in steps.items():
            for dep_field in ("after", "for_each"):
                if step.get(dep_field) == node:
                    temp_in[name] -= 1
                    if temp_in[name] == 0:
                        queue.append(name)

    if visited < len(steps):
        unvisited = [n for n, d in temp_in.items() if d > 0]
        errors.append(f"Circulaire dependency gevonden tussen: {', '.join(unvisited)}")

    return errors


def _topological_levels(steps: dict[str, dict[str, Any]]) -> list[list[str]]:
    """Groepeer stappen in levels via topological sort (Kahn's algoritme).

    Level 0 = geen dependencies (parallel), level 1+ = wacht op vorige levels.
    """
    if not steps:
        return []

    # Bouw dependency graph
    in_degree: dict[str, int] = {name: 0 for name in steps}
    dependents: dict[str, list[str]] = defaultdict(list)

    for name, step in steps.items():
        for dep_field in ("after", "for_each"):
            dep = step.get(dep_field)
            if dep and dep in steps:
                in_degree[name] += 1
                dependents[dep].append(name)

    levels: list[list[str]] = []
    queue = [n for n, d in in_degree.items() if d == 0]

    while queue:
        levels.append(sorted(queue))  # sorted voor determinisme
        next_queue: list[str] = []
        for node in queue:
            for dep in dependents[node]:
                in_degree[dep] -= 1
                if in_degree[dep] == 0:
                    next_queue.append(dep)
        queue = next_queue

    return levels


async def _run_command(command: str, timeout: int = 30) -> str:
    """Voer een shell command uit via asyncio subprocess.

    Valideert dat het commando begint met een verwacht prefix (gog).
    """
    # Input validatie: alleen gog commando's toegestaan
    if not command.strip().startswith("gog "):
        return f"[prefetch fout: alleen gog commando's toegestaan, kreeg: {command[:50]}]"

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
        output = stdout.decode().strip()
        if proc.returncode != 0:
            err = stderr.decode().strip() or output
            return f"[prefetch fout: {err[:200]}]"
        return output
    except asyncio.TimeoutError:
        return f"[prefetch fout: command timeout na {timeout}s]"
    except Exception as e:
        return f"[prefetch fout: {e}]"


async def _run_tool(tool_name: str, args: dict[str, Any], registry: Any) -> str:
    """Voer een tool direct uit via de ToolRegistry."""
    tool = registry.get(tool_name)
    if not tool:
        return f"[prefetch fout: tool '{tool_name}' niet gevonden]"

    try:
        result = await tool.execute(**args)
        return str(result)
    except Exception as e:
        return f"[prefetch fout: tool '{tool_name}' faalde: {e}]"


async def _execute_step(
    name: str,
    step: dict[str, Any],
    results: dict[str, str],
    registry: Any,
    semaphore: asyncio.Semaphore,
    step_timeout: int = 30,
) -> str:
    """Voer een enkele prefetch stap uit."""
    async with semaphore:
        if "command" in step:
            result = await _run_command(step["command"], timeout=step_timeout)
        elif "tool" in step:
            args = dict(step.get("args", {}))
            result = await _run_tool(step["tool"], args, registry)
        else:
            result = f"[prefetch fout: stap '{name}' heeft geen command of tool]"

        logger.debug("Prefetch '{}' -> {} chars", name, len(result))
        return result


async def _execute_for_each(
    name: str,
    step: dict[str, Any],
    source_result: str,
    results: dict[str, str],
    registry: Any,
    semaphore: asyncio.Semaphore,
    step_timeout: int = 30,
) -> str:
    """Voer een stap uit voor elk item uit de source dependency.

    Vervangt `{item}` in command/args met het huidige item.
    """
    items = _parse_items(source_result)
    if not items:
        return "[prefetch fout: for_each bron is leeg of niet parseerbaar]"

    async def run_one(item: str) -> str:
        async with semaphore:
            if "command" in step:
                cmd = step["command"].replace("{item}", item)
                # Voeg --account toe als het een gog command is en {item} lijkt op een email
                if "@" in item and "--account" not in cmd:
                    cmd = f"{cmd} --account {item}"
                return await _run_command(cmd, timeout=step_timeout)
            elif "tool" in step:
                args = {}
                for k, v in step.get("args", {}).items():
                    args[k] = v.replace("{item}", item) if isinstance(v, str) else v
                return await _run_tool(step["tool"], args, registry)
            return f"[prefetch fout: stap '{name}' heeft geen command of tool]"

    sub_results = await asyncio.gather(*(run_one(item) for item in items))
    # Combineer resultaten
    return "\n".join(sub_results)


def inject_prefetch_results(template: str, results: dict[str, str]) -> str:
    """Vervang {var_name} placeholders in template met prefetch resultaten.

    Gebruikt <prefetch-data> tags om data te scheiden van instructies,
    wat prompt injection risico vermindert.
    """
    for name, value in results.items():
        placeholder = f"{{{name}}}"
        if placeholder in template:
            # Wrap in XML-achtig format voor data/instructie scheiding
            wrapped = f"<prefetch-data name=\"{name}\">\n{value}\n</prefetch-data>"
            template = template.replace(placeholder, wrapped)
    return template


async def execute_prefetch(
    steps: dict[str, dict[str, Any]],
    registry: Any,
    timeout: int = _DEFAULT_TIMEOUT,
    max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
) -> dict[str, str]:
    """Voer alle prefetch stappen uit in dependency-volgorde.

    Args:
        steps: Dict van stap-naam -> stap config (command/tool/after/for_each/args).
        registry: ToolRegistry voor tool-gebaseerde stappen.
        timeout: Globale timeout in seconden.
        max_concurrency: Max gelijktijdige operaties.

    Returns:
        Dict van stap-naam -> resultaat string.
    """
    if not steps:
        return {}

    # Valideer DAG
    errors = _validate_dag(steps)
    if errors:
        logger.error("Prefetch DAG validatie fouten: {}", errors)
        return {name: f"[prefetch fout: {'; '.join(errors)}]" for name in steps}

    results: dict[str, str] = {}
    semaphore = asyncio.Semaphore(max_concurrency)
    levels = _topological_levels(steps)

    try:
        async with asyncio.timeout(timeout):
            for level_idx, level in enumerate(levels):
                logger.debug("Prefetch level {} stappen: {}", level_idx, level)

                async def run_step(name: str) -> tuple[str, str]:
                    step = steps[name]
                    step_timeout = step.get("timeout", 30)

                    # for_each: herhaal voor elk item uit de source
                    for_each_source = step.get("for_each")
                    if for_each_source and for_each_source in results:
                        result = await _execute_for_each(
                            name, step, results[for_each_source],
                            results, registry, semaphore, step_timeout,
                        )
                    else:
                        result = await _execute_step(
                            name, step, results, registry, semaphore, step_timeout,
                        )

                    if result.startswith("[prefetch fout:"):
                        logger.warning("Prefetch '{}' fout: {}", name, result)
                    else:
                        logger.info("Prefetch '{}' OK ({} chars)", name, len(result))

                    return name, result

                # Voer alle stappen in dit level parallel uit
                pairs = await asyncio.gather(*(run_step(n) for n in level))
                for name, result in pairs:
                    results[name] = result

    except TimeoutError:
        logger.error("Prefetch globale timeout na {}s", timeout)
        # Vul ontbrekende stappen met error
        for name in steps:
            if name not in results:
                results[name] = f"[prefetch fout: globale timeout na {timeout}s]"

    return results
