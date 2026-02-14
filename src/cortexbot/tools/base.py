"""Abstract Tool base class met OpenAI function schema generatie."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from cortexbot.models.types import PermissionLevel


class Tool(ABC):
    """Base class voor alle CortexBot tools."""

    name: str = ""
    description: str = ""
    required_permission: PermissionLevel = PermissionLevel.READ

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
