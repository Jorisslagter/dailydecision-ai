"""Kern datamodellen en enums voor CortexBot."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


# --- Enums ---


class ModelTier(str, Enum):
    APEX = "apex"
    EXPERT = "expert"
    HEAVY = "heavy"
    MEDIUM = "medium"
    LIGHT = "light"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class StrategyType(str, Enum):
    ZERO_SHOT = "zero_shot"
    TEST_FIRST = "test_first"
    DECOMPOSE = "decompose"


class PermissionLevel(str, Enum):
    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    ADMIN = "admin"


class ExecutionMode(str, Enum):
    """CLI mode die bepaalt hoe taken verwerkt worden."""
    AUTO = "auto"
    PLAN = "plan"
    CHAT = "chat"

    def next(self) -> ExecutionMode:
        """Cycle naar de volgende mode."""
        modes = list(ExecutionMode)
        idx = modes.index(self)
        return modes[(idx + 1) % len(modes)]


# --- Dataclasses ---


@dataclass
class Attachment:
    """Een bijlage bij een bericht."""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    filename: str = ""
    content_type: str = ""  # MIME type: image/jpeg, audio/ogg, application/pdf, etc.
    url: str = ""  # URL naar de bijlage (indien extern)
    data: str = ""  # Base64-encoded data (indien inline)
    size_bytes: int = 0
    width: int = 0  # Voor afbeeldingen
    height: int = 0  # Voor afbeeldingen
    duration_seconds: float = 0.0  # Voor audio/video
    extracted_text: str = ""  # OCR/transcriptie resultaat
    file_path: str = ""  # Pad naar opgeslagen bestand op disk
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Task:
    description: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    intent: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    attachments: list[Attachment] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    # Oorspronkelijke gebruikersinvoer (voor router classificatie, niet overschreven door skills)
    original_description: str = ""


@dataclass
class Memory:
    content: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    layer: str = "short_term"
    importance: float = 0.5
    access_count: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    expires_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Signal:
    """Intern signaal tussen brain componenten."""
    source: str
    target: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    tokens_used: int = 0
    cost_usd: float = 0.0
    finish_reason: str = ""


@dataclass
class RoutedRequest:
    messages: list[dict[str, Any]]
    model: str
    tier: ModelTier
    tools: list[dict[str, Any]] = field(default_factory=list)
    temperature: float = 0.7
    max_tokens: int = 4096


@dataclass
class CycleResult:
    task_id: str
    success: bool
    response: str = ""
    strategy: str = ""
    tier: str = ""
    risk_level: str = ""
    tokens_used: int = 0
    consultation_tokens: int = 0
    cost_usd: float = 0.0
    iterations: int = 0
    duration_ms: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tool_history: list[tuple[str, dict]] = field(default_factory=list)
    is_healing_cycle: bool = False
    # True als de huidige executie-poging gestopt is door een uitgeput budget.
    # Slaat alleen op de huidige cycle (niet cumulatief over meerdere cycles).
    budget_exhausted: bool = False
    perf_metrics: dict[str, float] = field(default_factory=dict)
    step_failure_context: str = ""   # Leeg als er geen stap-fouten zijn
    step_resume_prompt: str = ""     # Leeg als er niets te hervatten is
    step_failure_index: int = -1     # -1 = geen plan-modus of geen fout
    resume_plan: Any = None          # Plan object voor healing retry (task-gebonden)


@dataclass
class PermissionRequest:
    tool_name: str
    arguments: dict[str, Any]
    required_level: PermissionLevel
    risk_level: RiskLevel = RiskLevel.LOW


@dataclass
class BudgetState:
    # Token limieten (0 = uitgeschakeld)
    daily_limit: int = 500_000
    daily_used: int = 0
    task_limit: int = 0
    task_used: int = 0

    # Monetaire limieten in USD (0.0 = uitgeschakeld)
    daily_cost_limit: float = 0.0
    daily_cost_used: float = 0.0
    task_cost_limit: float = 0.0
    task_cost_used: float = 0.0

    # Budget volledig uitgeschakeld voor huidige taak
    suspended: bool = False

    @property
    def daily_remaining(self) -> int:
        return max(0, self.daily_limit - self.daily_used) if self.daily_limit > 0 else 999_999_999

    @property
    def task_remaining(self) -> int:
        return max(0, self.task_limit - self.task_used) if self.task_limit > 0 else 999_999_999

    @property
    def daily_cost_remaining(self) -> float:
        return max(0.0, self.daily_cost_limit - self.daily_cost_used) if self.daily_cost_limit > 0 else float("inf")

    @property
    def task_cost_remaining(self) -> float:
        return max(0.0, self.task_cost_limit - self.task_cost_used) if self.task_cost_limit > 0 else float("inf")

    @property
    def effective_remaining(self) -> int:
        return min(self.daily_remaining, self.task_remaining)

    @property
    def cost_exhausted(self) -> bool:
        """True als een actief cost limiet is overschreden."""
        # 0 betekent onbeperkt, dus check of limiet actief is (> 0)
        if self.daily_cost_limit > 0 and self.daily_cost_used >= self.daily_cost_limit:
            return True
        if self.task_cost_limit > 0 and self.task_cost_used >= self.task_cost_limit:
            return True
        return False

    @property
    def cost_budget_pct(self) -> float:
        """Percentage resterend van het strengste actieve cost limiet (0.0 - 1.0)."""
        ratios: list[float] = []
        if self.daily_cost_limit > 0:
            ratios.append(self.daily_cost_remaining / self.daily_cost_limit)
        if self.task_cost_limit > 0:
            ratios.append(self.task_cost_remaining / self.task_cost_limit)
        return min(ratios) if ratios else 1.0

    def can_afford(self, tokens: int) -> bool:
        if self.suspended:
            return True
        # 0 betekent onbeperkt - check of er een actief limiet is
        if self.cost_exhausted:
            return False
        # Check of er een actief cost limiet is ( > 0 )
        has_cost_limit = self.daily_cost_limit > 0 or self.task_cost_limit > 0
        has_token_limit = self.daily_limit > 0 or self.task_limit > 0
        if has_cost_limit or has_token_limit:
            return tokens <= self.effective_remaining
        return True

    def consume(self, tokens: int, cost_usd: float = 0.0) -> None:
        self.daily_used += tokens
        self.task_used += tokens
        self.daily_cost_used += cost_usd
        self.task_cost_used += cost_usd


@dataclass
class Insight:
    """Een geleerde les uit eerdere taakuitvoeringen."""
    content: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    category: str = "general"
    source_task_id: str = ""
    importance: float = 0.5
    access_count: int = 0
    applied_count: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Feedback:
    """Gebruikersfeedback op een taakresultaat."""
    task_id: str
    rating: int = 0  # -1 (slecht), 0 (neutraal), 1 (goed)
    comment: str = ""
    session_id: str = ""
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ResolvedMention:
    """Een geresolvede @mention uit een bericht."""
    raw: str           # "@contact:joris"
    mention_type: str  # "contact", "agent", "memory"
    key: str           # "joris"
    resolved: str      # "Joris Slagter (developer, Discord)"
    metadata: dict[str, Any] = field(default_factory=dict)
