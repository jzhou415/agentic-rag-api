"""In-memory per-key token-bucket rate limiting (pure, unit-tested).

This is deliberately simple: one bucket per API key, refilled continuously.
It protects a single-process deployment against accidental floods. For
multi-replica deployments, replace this with a shared store (e.g. Redis)
behind the same `allow(key)` interface — the middleware does not care.
"""

from __future__ import annotations

import threading
import time


class TokenBucket:
    """Token bucket: `capacity` bursts, refilled at `refill_per_second`."""

    def __init__(self, capacity: int, refill_per_second: float) -> None:
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self._tokens = float(capacity)
        self._updated_at = time.monotonic()
        self._lock = threading.Lock()

    def allow(self, n: int = 1) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._updated_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_per_second)
            self._updated_at = now
            if self._tokens >= n:
                self._tokens -= n
                return True
            return False


class RateLimiter:
    """One token bucket per key, created lazily."""

    def __init__(self, per_minute: int, burst: int | None = None) -> None:
        self.per_minute = per_minute
        self.burst = burst if burst is not None else per_minute
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = TokenBucket(
                    capacity=self.burst,
                    refill_per_second=self.per_minute / 60.0,
                )
                self._buckets[key] = bucket
        return bucket.allow()
