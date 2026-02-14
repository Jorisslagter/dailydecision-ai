"""Kern datamodellen en enums voor CortexBot."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


# --- Enums ---


class ModelTier(str, Enum):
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


# --- Dataclasses ---


@dataclass
class Task:
    description: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    intent: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)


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
    iterations: int = 0
    duration_ms: int = 0


@dataclass
class PermissionRequest:
    tool_name: str
    arguments: dict[str, Any]
    required_level: PermissionLevel
    risk_level: RiskLevel = RiskLevel.LOW


@dataclass
class BudgetState:
    daily_limit: int = 500_000
    daily_used: int = 0
    task_limit: int = 100_000
    task_used: int = 0

    @property
    def daily_remaining(self) -> int:
        return max(0, self.daily_limit - self.daily_used)

    @property
    def task_remaining(self) -> int:
        return max(0, self.task_limit - self.task_used)

    @property
    def effective_remaining(self) -> int:
        return min(self.daily_remaining, self.task_remaining)

    def can_afford(self, tokens: int) -> bool:
        return tokens <= self.effective_remaining

    def consume(self, tokens: int) -> None:
        self.daily_used += tokens
        self.task_used += tokens
