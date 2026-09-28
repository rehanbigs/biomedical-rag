"""The single gateway to the hosted LLM: caching, rate-limit pacing, retries, usage.

Every LLM call in the project goes through LLMClient.chat(). Putting this in
one place means each cross-cutting concern is solved once:

1. RESPONSE CACHE (SQLite on disk)
   key = sha256(model + messages + parameters). If we've sent this exact
   request before, return the stored answer: 0 tokens, 0 latency, 0 credits.
   Only temperature-0 calls are cached. At temperature 0 the model is
   (near-)deterministic, so a cached answer is what it would say anyway.
   At temperature > 0 you asked for variety, and a cache would remove it.
   Why SQLite rather than a JSON file: atomic writes (a crash mid-write
   can't corrupt it), safe with several threads, and no need to rewrite
   the whole file on every call.

2. CLIENT-SIDE RATE LIMITING (token bucket over a sliding 60 s window)
   Groq's free tier allows ~8,000 tokens/minute per model. Rather than firing
   requests and eating HTTP 429 errors, we track tokens used in the last 60 s
   and sleep just long enough to stay under the limit. Being polite to the
   provider is cheaper than retrying.

3. RETRIES WITH EXPONENTIAL BACKOFF
   Networks fail and providers have bad seconds. The openai SDK retries
   429/5xx/timeouts with exponential backoff and honours the server's
   Retry-After header; we raise max_retries to 5. Never retry 4xx errors like
   400/401: they will fail identically every time.

4. USAGE ACCOUNTING (observability)
   Every response reports prompt/completion tokens and latency. We log them
   and keep running totals, so you can say "the 50-question eval cost
   N tokens and 0 dollars" with evidence.

The provider speaks the OpenAI wire format, so the same code works against
Groq, OpenAI, a local Ollama server or vLLM: only base_url and model change.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from openai import OpenAI

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_CACHE_PATH, LLM_TOKENS_PER_MINUTE

log = logging.getLogger("rag.llm")


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cached: bool


class _ResponseCache:
    """A tiny persistent key-value store: request hash -> response JSON."""

    def __init__(self, path):
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT, created REAL)")
        self._conn.commit()
        self._lock = threading.Lock()   # one writer at a time (FastAPI runs handlers in a thread pool)

    def get(self, key: str):
        with self._lock:
            row = self._conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict):
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (key, json.dumps(value), time.time())
            )
            self._conn.commit()


class _TokenRateLimiter:
    """Sliding-window limiter: block until (tokens used in last 60 s + next request) <= budget."""

    def __init__(self, tokens_per_minute: int):
        self.budget = tokens_per_minute
        self.events = defaultdict(deque)   # model -> deque[(timestamp, tokens)]
        self._lock = threading.Lock()

    def wait(self, model: str, estimated_tokens: int):
        while True:
            with self._lock:
                window = self.events[model]
                now = time.time()
                while window and now - window[0][0] > 60:   # forget events older than 60 s
                    window.popleft()
                used = sum(t for _, t in window)
                if used + estimated_tokens <= self.budget or not window:
                    window.append((now, estimated_tokens))  # reserve now; corrected after the call
                    return
                sleep_for = 60 - (now - window[0][0]) + 0.1  # until the oldest event expires
            log.info("rate limit pacing: %s used %d/%d tokens, sleeping %.1fs", model, used, self.budget, sleep_for)
            time.sleep(sleep_for)

    def correct(self, model: str, estimated: int, actual: int):
        """Replace our estimate with the real token count the API reported."""
        with self._lock:
            window = self.events[model]
            for i in range(len(window) - 1, -1, -1):
                ts, tok = window[i]
                if tok == estimated:
                    window[i] = (ts, actual)
                    break


# Shared across all LLMClient instances in a process: the provider's limits are
# per API key and model, not per Python object.
_CACHE = None
_LIMITER = _TokenRateLimiter(LLM_TOKENS_PER_MINUTE)
USAGE = defaultdict(lambda: {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0})


def _cache():
    global _CACHE
    if _CACHE is None:
        _CACHE = _ResponseCache(LLM_CACHE_PATH)
    return _CACHE


class LLMClient:
    def __init__(self, model: str = LLM_MODEL, use_cache: bool = True):
        if not LLM_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.model = model
        self.use_cache = use_cache
        # timeout: never let one hung request freeze the pipeline.
        self._client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, max_retries=5, timeout=60)

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 512, **extra) -> LLMResponse:
        # extra_body carries provider-specific options (e.g. reasoning_effort).
        # It's part of the request, so it must be part of the cache key too.
        extra_body = extra.pop("extra_body", None)
        params = {"model": self.model, "messages": messages, "temperature": temperature,
                  "max_tokens": max_tokens, **extra}
        key = hashlib.sha256(json.dumps({**params, "extra_body": extra_body}, sort_keys=True).encode()).hexdigest()
        cacheable = self.use_cache and temperature == 0

        if cacheable and (hit := _cache().get(key)):
            USAGE[self.model]["cache_hits"] += 1
            return LLMResponse(**{**hit, "latency_s": 0.0, "cached": True})

        # Rough token estimate before the call: ~4 characters per token for the
        # prompt, plus the most the completion could use.
        chars = sum(len(m["content"]) for m in messages)
        estimate = chars // 4 + max_tokens
        _LIMITER.wait(self.model, estimate)

        t0 = time.perf_counter()
        r = self._client.chat.completions.create(**params, extra_body=extra_body)
        latency = time.perf_counter() - t0

        usage = r.usage
        _LIMITER.correct(self.model, estimate, usage.total_tokens)
        resp = LLMResponse(
            text=(r.choices[0].message.content or "").strip(),
            model=self.model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_s=round(latency, 3),
            cached=False,
        )
        u = USAGE[self.model]
        u["calls"] += 1
        u["prompt_tokens"] += usage.prompt_tokens
        u["completion_tokens"] += usage.completion_tokens
        log.info("llm call model=%s prompt=%d completion=%d latency=%.2fs",
                 self.model, usage.prompt_tokens, usage.completion_tokens, latency)

        if cacheable:
            _cache().put(key, {k: v for k, v in resp.__dict__.items() if k not in ("latency_s", "cached")})
        return resp


def usage_report() -> str:
    lines = []
    for model, u in USAGE.items():
        lines.append(f"{model}: {u['calls']} API calls, {u['cache_hits']} cache hits, "
                     f"{u['prompt_tokens']:,} prompt + {u['completion_tokens']:,} completion tokens")
    return "\n".join(lines) or "no LLM calls"
