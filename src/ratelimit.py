"""Per-user rate limiting with a token bucket.

Why: every /ask can cost an LLM call. Without a limit, one user (or a leaked
token, or a buggy client in a retry loop) can burn the whole provider quota
and run up the bill for everyone.

Token bucket: each user has a bucket holding up to `capacity` tokens. It
refills continuously at `rate` tokens per second. Each request takes one
token; an empty bucket means HTTP 429 Too Many Requests, with a Retry-After
header saying when a token will be available. Unlike a fixed "10 per
calendar minute" window, it allows short bursts without the double burst at
window boundaries.

This lives in process memory, so it's per server instance. With several
replicas behind a load balancer you'd keep the buckets in Redis, so all
instances share one count.
"""
import threading
import time


class TokenBucketLimiter:
    def __init__(self, per_minute: int):
        self.capacity = per_minute
        self.rate = per_minute / 60.0                  # tokens per second
        self.buckets = {}                              # key -> (tokens, last_refill_time)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        with self._lock:
            now = time.monotonic()                     # monotonic: immune to system clock changes
            tokens, last = self.buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self.buckets[key] = (tokens - 1, now)
                return True, 0.0
            self.buckets[key] = (tokens, now)
            return False, (1 - tokens) / self.rate
