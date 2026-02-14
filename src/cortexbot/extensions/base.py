"""Base class voor extensions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cortexbot.extensions.context import ExtensionContext


class Extension(ABC):
    """Abstract base class voor CortexBot extensions.

    Subclasses moeten setup() implementeren om hooks en tools te registreren.
    """

    def __init__(self, context: ExtensionContext) -> None:
        self.context = context

    @abstractmethod
    async def setup(self) -> None:
        """Initialiseer de extension. Wordt aangeroepen bij laden."""
        ...

    async def teardown(self) -> None:
        """Ruim op bij unloaden. Optioneel te implementeren."""

    async def on_reload(self) -> None:
        """Wordt aangeroepen bij hot-reload. Default: teardown + setup."""
        await self.teardown()
        await self.setup()
