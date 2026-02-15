"""VaultBackend ABC en HybridBackend implementatie."""

from __future__ import annotations

from abc import ABC, abstractmethod

from loguru import logger


class VaultBackend(ABC):
    """Abstract base class voor vault backends."""

    @abstractmethod
    async def get(self, key: str, category: str = "default") -> str | None:
        """Haal een secret op. Retourneert None als niet gevonden."""

    @abstractmethod
    async def set(self, key: str, value: str, category: str = "default") -> None:
        """Sla een secret op of update een bestaand secret."""

    @abstractmethod
    async def delete(self, key: str, category: str = "default") -> bool:
        """Verwijder een secret. Retourneert True als gevonden en verwijderd."""

    @abstractmethod
    async def list_keys(self, category: str = "") -> list[str]:
        """Lijst alle keys, optioneel gefilterd op category."""

    @abstractmethod
    async def exists(self, key: str, category: str = "default") -> bool:
        """Check of een secret bestaat."""


class HybridBackend(VaultBackend):
    """Local-first backend met best-effort sync naar 1Password.

    Leest en schrijft altijd naar local. Bij set/delete probeert het
    ook naar 1Password te synchen, maar faalt stil als dat niet lukt.
    """

    def __init__(self, local: VaultBackend, remote: VaultBackend) -> None:
        self._local = local
        self._remote = remote

    async def get(self, key: str, category: str = "default") -> str | None:
        return await self._local.get(key, category)

    async def set(self, key: str, value: str, category: str = "default") -> None:
        await self._local.set(key, value, category)
        try:
            await self._remote.set(key, value, category)
        except Exception as e:
            logger.warning("Vault sync naar 1Password mislukt voor '{}': {}", key, e)

    async def delete(self, key: str, category: str = "default") -> bool:
        result = await self._local.delete(key, category)
        try:
            await self._remote.delete(key, category)
        except Exception as e:
            logger.warning("Vault delete sync naar 1Password mislukt voor '{}': {}", key, e)
        return result

    async def list_keys(self, category: str = "") -> list[str]:
        return await self._local.list_keys(category)

    async def exists(self, key: str, category: str = "default") -> bool:
        return await self._local.exists(key, category)
