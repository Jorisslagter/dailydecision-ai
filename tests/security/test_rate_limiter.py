"""Tests voor security/rate_limiter.py."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from cortexbot.security.rate_limiter import (
    ConnectionRateLimiter,
    MemoryRateLimiterStore,
    RateLimitResult,
)


class TestMemoryRateLimiterStore:
    def test_allows_within_limit(self) -> None:
        store = MemoryRateLimiterStore()
        for _ in range(5):
            result = store.check_and_consume("user1", 5)
            assert result.allowed

    def test_blocks_over_limit(self) -> None:
        store = MemoryRateLimiterStore()
        for _ in range(3):
            store.check_and_consume("user1", 3)
        result = store.check_and_consume("user1", 3)
        assert not result.allowed
        assert result.retry_after > 0

    def test_separate_keys(self) -> None:
        store = MemoryRateLimiterStore()
        for _ in range(3):
            store.check_and_consume("user1", 3)
        # user2 heeft eigen bucket
        result = store.check_and_consume("user2", 3)
        assert result.allowed

    def test_refill_after_time(self) -> None:
        store = MemoryRateLimiterStore()
        # Verbruik alle tokens
        for _ in range(2):
            store.check_and_consume("user1", 2)
        result = store.check_and_consume("user1", 2)
        assert not result.allowed

        # Simuleer 60 seconden later (volledige refill)
        with patch("cortexbot.security.rate_limiter.time") as mock_time:
            mock_time.monotonic.return_value = time.monotonic() + 61
            result = store.check_and_consume("user1", 2)
            assert result.allowed

    def test_zero_limit_always_allows(self) -> None:
        store = MemoryRateLimiterStore()
        result = store.check_and_consume("user1", 0)
        assert result.allowed

    def test_reset_clears_bucket(self) -> None:
        store = MemoryRateLimiterStore()
        for _ in range(3):
            store.check_and_consume("user1", 3)
        assert not store.check_and_consume("user1", 3).allowed
        store.reset("user1")
        assert store.check_and_consume("user1", 3).allowed

    def test_remaining_decreases(self) -> None:
        store = MemoryRateLimiterStore()
        r1 = store.check_and_consume("user1", 5)
        r2 = store.check_and_consume("user1", 5)
        assert r1.remaining > r2.remaining


class TestConnectionRateLimiter:
    def test_owner_unlimited(self) -> None:
        limiter = ConnectionRateLimiter(owner_limit=0, trusted_limit=3, external_limit=1)
        for _ in range(100):
            result = limiter.check("owner-session", "owner")
            assert result.allowed

    def test_external_limited(self) -> None:
        limiter = ConnectionRateLimiter(owner_limit=0, trusted_limit=10, external_limit=2)
        limiter.check("ext-session", "external")
        limiter.check("ext-session", "external")
        result = limiter.check("ext-session", "external")
        assert not result.allowed

    def test_trusted_limit(self) -> None:
        limiter = ConnectionRateLimiter(owner_limit=0, trusted_limit=3, external_limit=1)
        for _ in range(3):
            limiter.check("trusted-session", "trusted")
        result = limiter.check("trusted-session", "trusted")
        assert not result.allowed

    def test_unknown_trust_defaults_to_external(self) -> None:
        limiter = ConnectionRateLimiter(owner_limit=0, trusted_limit=10, external_limit=1)
        limiter.check("unknown-session", "unknown_trust")
        result = limiter.check("unknown-session", "unknown_trust")
        assert not result.allowed

    def test_reset_allows_again(self) -> None:
        limiter = ConnectionRateLimiter(external_limit=1)
        limiter.check("session1", "external")
        assert not limiter.check("session1", "external").allowed
        limiter.reset("session1")
        assert limiter.check("session1", "external").allowed
