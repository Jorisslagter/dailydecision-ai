"""Token bucket rate limiter per session met trust-level limieten."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from loguru import logger


@dataclass
class RateLimitResult:
    """Resultaat van een rate limit check."""
    allowed: bool
    remaining: int = 0  # Resterende tokens in deze window
    retry_after: float = 0.0  # Seconden tot volgende token beschikbaar


@dataclass
class _Bucket:
    """Token bucket voor een enkele session."""
    tokens: float
    max_tokens: int
    last_refill: float = field(default_factory=time.monotonic)

    def refill(self, now: float) -> None:
        """Vul tokens aan op basis van verstreken tijd."""
        elapsed = now - self.last_refill
        if elapsed <= 0:
            return
        # Refill rate: max_tokens per 60 seconden
        refill = elapsed * (self.max_tokens / 60.0)
        self.tokens = min(self.max_tokens, self.tokens + refill)
        self.last_refill = now

    def consume(self) -> bool:
        """Probeer 1 token te consumeren. Retourneert True bij succes."""
        self.refill(time.monotonic())
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


@runtime_checkable
class RateLimiterStore(Protocol):
    """Protocol voor rate limit opslag (in-memory, Redis, etc.)."""

    def check_and_consume(self, key: str, limit_per_min: int) -> RateLimitResult: ...
    def reset(self, key: str) -> None: ...


class MemoryRateLimiterStore:
    """In-memory token bucket store. Geschikt voor single-instance deployments."""

    def __init__(self) -> None:
        self._buckets: dict[str, _Bucket] = {}

    def check_and_consume(self, key: str, limit_per_min: int) -> RateLimitResult:
        if limit_per_min <= 0:
            return RateLimitResult(allowed=True, remaining=999)

        if key not in self._buckets:
            self._buckets[key] = _Bucket(tokens=float(limit_per_min), max_tokens=limit_per_min)

        bucket = self._buckets[key]
        # Update max als limiet verandert (bijv. profiel-upgrade)
        if bucket.max_tokens != limit_per_min:
            bucket.max_tokens = limit_per_min

        bucket.refill(time.monotonic())

        if bucket.consume():
            return RateLimitResult(allowed=True, remaining=int(bucket.tokens))

        # Bereken retry_after
        tokens_needed = 1.0 - bucket.tokens
        refill_rate = limit_per_min / 60.0
        retry_after = tokens_needed / refill_rate if refill_rate > 0 else 60.0

        return RateLimitResult(allowed=False, remaining=0, retry_after=retry_after)

    def reset(self, key: str) -> None:
        self._buckets.pop(key, None)


class ConnectionRateLimiter:
    """Rate limiter voor connection adapters met trust-level support."""

    def __init__(
        self,
        store: RateLimiterStore | None = None,
        owner_limit: int = 0,
        trusted_limit: int = 10,
        external_limit: int = 3,
    ) -> None:
        self._store = store or MemoryRateLimiterStore()
        self._limits = {
            "owner": owner_limit,
            "trusted": trusted_limit,
            "external": external_limit,
        }

    def check(self, session_id: str, trust_level: str) -> RateLimitResult:
        """Check rate limit voor een sessie.

        Args:
            session_id: Unieke identifier (Discord user ID, WhatsApp JID, etc.)
            trust_level: "owner", "trusted", of "external"

        Returns:
            RateLimitResult met allowed, remaining, retry_after
        """
        limit = self._limits.get(trust_level, self._limits["external"])
        if limit <= 0:
            return RateLimitResult(allowed=True, remaining=999)

        result = self._store.check_and_consume(session_id, limit)
        if not result.allowed:
            logger.warning(
                "Rate limit hit: session={}, trust={}, retry_after={:.1f}s",
                session_id, trust_level, result.retry_after,
            )
        return result

    def reset(self, session_id: str) -> None:
        """Reset rate limit voor een sessie (bijv. na trust upgrade)."""
        self._store.reset(session_id)
