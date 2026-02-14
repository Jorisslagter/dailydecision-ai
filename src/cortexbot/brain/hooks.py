"""Hook Registry -- pluggable pipeline extensie via hook points."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine

from loguru import logger

# Type alias voor async hook callables
HookCallable = Callable[..., Coroutine[Any, Any, "HookResult"]]


class HookPoint(str, Enum):
    PRE_TOOL_CALL = "pre_tool_call"
    POST_TOOL_CALL = "post_tool_call"
    PRE_RESPONSE = "pre_response"
    POST_TASK = "post_task"
    ON_ERROR = "on_error"


@dataclass
class HookResult:
    """Resultaat van een hook executie."""

    modified: bool = False
    data: Any = None
    block: bool = False
    reason: str = ""


@dataclass
class Hook:
    """Een geregistreerde hook."""

    name: str
    point: HookPoint
    callback: HookCallable
    priority: int = 50  # 0-100, lager = eerder
    enabled: bool = True
    extension_id: str = ""  # lege string = core hook


class HookRegistry:
    """Registreer en emit hooks op pipeline-punten."""

    def __init__(self) -> None:
        self._hooks: dict[HookPoint, list[Hook]] = {p: [] for p in HookPoint}
        self._hooks_by_name: dict[str, Hook] = {}

    def register(
        self,
        point: HookPoint,
        callback: HookCallable,
        name: str,
        priority: int = 50,
        extension_id: str = "",
    ) -> None:
        """Registreer een hook. Priority 0-100, lager draait eerst."""
        if name in self._hooks_by_name:
            logger.warning("Hook '{}' bestaat al, wordt overschreven", name)
            self.unregister(point, name)

        hook = Hook(
            name=name,
            point=point,
            callback=callback,
            priority=max(0, min(100, priority)),
            extension_id=extension_id,
        )
        self._hooks[point].append(hook)
        self._hooks[point].sort(key=lambda h: h.priority)
        self._hooks_by_name[name] = hook

    def unregister(self, point: HookPoint, name: str) -> bool:
        """Verwijder een hook. Retourneert True als gevonden."""
        hook = self._hooks_by_name.pop(name, None)
        if not hook:
            return False
        self._hooks[point] = [h for h in self._hooks[point] if h.name != name]
        return True

    async def emit(self, point: HookPoint, **kwargs: Any) -> HookResult:
        """Voer alle hooks uit voor een hook point, in priority-volgorde.

        Hooks ontvangen alle kwargs plus een 'data' key die door de chain
        wordt doorgegeven. Bij block=True stopt de chain direct.
        Bij modified=True wordt data doorgegeven aan de volgende hook.
        Fouten in hooks worden gelogd maar stoppen de chain niet.
        """
        hooks = self._hooks[point]
        if not hooks:
            return HookResult()

        combined = HookResult()
        data = kwargs.get("data")

        for hook in hooks:
            if not hook.enabled:
                continue
            try:
                result = await hook.callback(data=data, **{k: v for k, v in kwargs.items() if k != "data"})
                if result.block:
                    return HookResult(block=True, reason=result.reason, data=data)
                if result.modified:
                    data = result.data
                    combined.modified = True
                    combined.data = data
            except Exception as e:
                logger.error("Hook '{}' fout bij {}: {}", hook.name, point.value, e)

        if combined.modified:
            combined.data = data
        return combined

    def list_hooks(self, point: HookPoint | None = None) -> list[Hook]:
        """Lijst alle hooks, optioneel gefilterd op hook point."""
        if point is not None:
            return list(self._hooks[point])
        return [h for hooks in self._hooks.values() for h in hooks]

    def disable(self, name: str) -> bool:
        """Schakel een hook uit. Retourneert True als gevonden."""
        hook = self._hooks_by_name.get(name)
        if hook:
            hook.enabled = False
            return True
        return False

    def enable(self, name: str) -> bool:
        """Schakel een hook in. Retourneert True als gevonden."""
        hook = self._hooks_by_name.get(name)
        if hook:
            hook.enabled = True
            return True
        return False

    def unregister_by_extension(self, extension_id: str) -> int:
        """Verwijder alle hooks van een specifieke extension. Retourneert aantal."""
        to_remove = [
            h for h in self._hooks_by_name.values() if h.extension_id == extension_id
        ]
        for hook in to_remove:
            self.unregister(hook.point, hook.name)
        return len(to_remove)
