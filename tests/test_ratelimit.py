"""Unit tests for the token-bucket rate limiter (no I/O, no sleeps)."""

from agentic_rag.ratelimit import RateLimiter, TokenBucket


def test_bucket_allows_up_to_capacity():
    bucket = TokenBucket(capacity=3, refill_per_second=0)
    assert bucket.allow()
    assert bucket.allow()
    assert bucket.allow()
    assert not bucket.allow()


def test_limiter_scopes_buckets_per_key():
    limiter = RateLimiter(per_minute=2, burst=2)
    assert limiter.allow("key-a")
    assert limiter.allow("key-a")
    assert not limiter.allow("key-a")
    # A different key gets its own bucket.
    assert limiter.allow("key-b")
    assert limiter.allow("key-b")
    assert not limiter.allow("key-b")
