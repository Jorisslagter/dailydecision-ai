"""Agent profiles, trust levels en connection configuratie modellen."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from cortexbot.models.types import PermissionLevel


class TrustLevel(str, Enum):
    """Wie is de gebruiker achter een connectie."""

    OWNER = "owner"  # Jij -- volledige toegang
    TRUSTED = "trusted"  # Bekenden -- beperkte tools
    EXTERNAL = "external"  # Onbekenden -- alleen lezen + basis interactie


class ConnectionScope(str, Enum):
    """Wanneer reageert een adapter op berichten."""

    DM = "dm"
    CHANNEL = "channel"
    MENTION = "mention"
    ALL = "all"


@dataclass
class AgentProfile:
    """Rechten en beperkingen van een agent-instantie.

    TrustLevel bepaalt *wie* de gebruiker is (eigenaar, bekende, onbekende).
    PermissionLevel bepaalt *wat* de agent mag doen (lezen, schrijven, uitvoeren, admin).
    Deze twee zijn orthogonaal: een TRUSTED user kan EXECUTE rechten hebben,
    terwijl een EXTERNAL user op READ staat.
    """

    name: str  # "main", "public", "assistant"
    description: str = ""  # Korte beschrijving van de rol/specialisatie
    trust_level: TrustLevel = TrustLevel.OWNER
    permission_level: PermissionLevel = PermissionLevel.EXECUTE
    allowed_tools: list[str] | None = None  # None = alles, lijst = whitelist
    blocked_tools: list[str] = field(default_factory=list)  # Blacklist
    can_spawn_agents: list[str] = field(default_factory=list)
    can_contact: list[str] | None = None  # None = alle agents, lijst = whitelist
    max_iterations: int = 25
    max_tokens_per_task: int = 0  # 0 = onbeperkt (daily cost budget is vangnet)
    max_cost_per_task: float = 0.0  # USD, 0 = gebruik globale instelling
    model_override: str | None = None  # Bypast router; forceert dit model voor alle LLM-calls


@dataclass
class SubAgentResult:
    """Resultaat van een subagent executie."""

    success: bool
    response: str
    tokens_used: int = 0
    iterations: int = 0
    duration_ms: int = 0
    role: str = "default"
    error: str | None = None


@dataclass
class ConnectionPermissions:
    """Wat een connectie mag doen op het platform."""

    read: bool = True  # Kan berichten ontvangen
    write: bool = True  # Kan antwoorden sturen
    trigger: bool = True  # Kan agent acties triggeren
    signal: bool = False  # Kan signalen naar andere connecties sturen


@dataclass
class ConnectionConfig:
    """Configuratie van een enkele connectie-instantie."""

    id: str  # "discord-main", "cli"
    adapter_type: str  # "discord", "cli"
    agent: str  # Verwijst naar AgentProfile naam
    enabled: bool = True
    scope: ConnectionScope = ConnectionScope.ALL
    permissions: ConnectionPermissions = field(default_factory=ConnectionPermissions)
    interrupt_policy: str = "always"  # "always", "urgent-only", "never"
    settings: dict = field(default_factory=dict)  # Adapter-specifiek
