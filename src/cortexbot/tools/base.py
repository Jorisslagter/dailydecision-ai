"""Abstract Tool base class met OpenAI function schema generatie."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from cortexbot.models.context import get_current_context
from cortexbot.models.types import PermissionLevel

if TYPE_CHECKING:
    from cortexbot.models.context import ExecutionContext


class Tool(ABC):
    """Base class voor alle CortexBot tools."""

    name: str = ""
    description: str = ""
    required_permission: PermissionLevel = PermissionLevel.READ
    is_interactive: bool = False  # True voor tools die user input vereisen of sub-loops starten

    @property
    def ctx(self) -> ExecutionContext | None:
        """Haal de ExecutionContext op voor de huidige async task."""
        return get_current_context()

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        """Voer de tool uit en retourneer het resultaat als string."""

    @abstractmethod
    def parameters_schema(self) -> dict[str, Any]:
        """Retourneer JSON Schema voor de tool parameters."""

    def to_schema(self) -> dict[str, Any]:
        """Genereer OpenAI function calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema(),
            },
        }
