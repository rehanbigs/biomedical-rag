"""Stage 9b: the RAG pipeline as an authenticated, rate-limited, cached HTTP API.

Run:   uvicorn app:app --app-dir src --port 8000
Docs:  http://localhost:8000/docs  (Swagger UI: click "Authorize" to log in)

    curl -s -X POST localhost:8000/token -d "username=researcher&password=researcher-pass"
    curl -s -X POST localhost:8000/ask -H "Authorization: Bearer $TOKEN" \
         -H "Content-Type: application/json" -d '{"question": "Which bacteria caused plague?"}'

Request path for POST /ask:
  middleware (request id, timing, structured log)
    -> auth: valid JWT with the "ask" scope?               401 / 403
    -> per-user token-bucket rate limit                      429 + Retry-After
    -> Pydantic validation of the JSON body                  422
    -> answer cache (exact, then semantic)                   hit: return instantly
    -> RAG pipeline (guardrails -> retrieve -> LLM -> guardrails)
    -> LLM provider down?                                    503, never a stack trace

Production principles shown here
--------------------------------
* Load once at startup (lifespan): the embedding model, FAISS index and BM25
  index take seconds and hundreds of MB. Loading them per request would make
  every request slow. Readiness (/ready) is reported only once they're in memory.
* Sync endpoint for blocking work: /ask is `def`, not `async def`, so FastAPI
  runs it in a thread pool. Blocking CPU/network work inside an `async def`
  would freeze the event loop for every other request.
* Liveness vs readiness: /health = "the process is up" (restart me if this
  fails); /ready = "I can serve traffic" (don't route to me yet).
* Structured logs: one JSON line per request with request id, user, status
  and latency, but NOT the question text, which may contain personal data.
* Typed contracts: Pydantic models validate input and document the API
  (OpenAPI/Swagger is generated from them).
"""
from __future__ import annotations

import json
import logging
import statistics
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from auth import authenticate, create_access_token, get_current_claims, revoke
from config import ACCESS_TOKEN_MINUTES, RATE_LIMIT_PER_MINUTE
from ratelimit import TokenBucketLimiter
from semantic_cache import SemanticCache, make_key_terms_fn

log = logging.getLogger("rag.api")
logging.basicConfig(level=logging.INFO, format="%(message)s")

# Process-wide state. Tests put a fake pipeline in here before startup.
state: dict = {}
METRICS = {"requests": Counter(), "outcomes": Counter(), "latencies_ms": deque(maxlen=1000)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "pipeline" not in state:
        from rag import RAGPipeline
        t0 = time.time()
        state["pipeline"] = RAGPipeline()
        log.info(json.dumps({"event": "startup", "load_s": round(time.time() - t0, 1)}))
    p = state["pipeline"]
    state.setdefault("cache", SemanticCache(p.embedder, make_key_terms_fn(p.bm25)))
    state.setdefault("limiter", TokenBucketLimiter(RATE_LIMIT_PER_MINUTE))
    yield
    state.clear()


app = FastAPI(title="Biomedical RAG", version="1.0.0", lifespan=lifespan,
              description="Hybrid-retrieval question answering over BioASQ with citations and guardrails.")


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    response.headers["X-Request-ID"] = request_id          # lets a user quote an id in a bug report
    METRICS["requests"][f"{request.method} {request.url.path} {response.status_code}"] += 1
    log.info(json.dumps({"event": "request", "id": request_id, "method": request.method,
                         "path": request.url.path, "status": response.status_code, "ms": ms,
                         "user": getattr(request.state, "user", None)}))
    return response


# ---------------------------------------------------------------- schemas
class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["Which bacteria caused plague?"])
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    k: int = Field(5, ge=1, le=10, description="passages given to the LLM")


class Citation(BaseModel):
    id: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    blocked_reason: str | None
    flags: list[str]
    cache: str | None = Field(None, description='"exact", "semantic:<similarity>", or null for a fresh answer')
    timings_ms: dict
    disclaimer: str
    prompt_version: str


# ---------------------------------------------------------------- endpoints
STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", include_in_schema=False)
def chat_ui():
    """A ChatGPT-style page. It's plain HTML+JS that calls /token and /ask like any other client."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
def ready():
    if "pipeline" not in state:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "loading")
    return {"status": "ready"}


@app.post("/token", response_model=TokenResponse, tags=["auth"])
def login(form: OAuth2PasswordRequestForm = Depends()):
    user = authenticate(form.username, form.password)
    if not user:
        # Same message for "no such user" and "wrong password": don't help attackers enumerate users.
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect username or password",
                            headers={"WWW-Authenticate": "Bearer"})
    return TokenResponse(access_token=create_access_token(user, form.scopes or None),
                         expires_in=ACCESS_TOKEN_MINUTES * 60)


@app.post("/logout", tags=["auth"])
def logout(claims: dict = Security(get_current_claims)):
    revoke(claims)
    return {"status": "token revoked"}


@app.post("/ask", response_model=AskResponse, tags=["rag"])
def ask(body: AskRequest, request: Request, claims: dict = Security(get_current_claims, scopes=["ask"])):
    user = claims["sub"]
    request.state.user = user

    allowed, retry_after = state["limiter"].allow(user)
    if not allowed:
        METRICS["outcomes"]["rate_limited"] += 1
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded",
                            headers={"Retry-After": str(int(retry_after) + 1)})

    t0 = time.perf_counter()
    namespace = f"{body.mode}:{body.k}"
    cached = state["cache"].get(body.question, namespace)
    if cached:
        result, how = cached
        METRICS["outcomes"]["cache_hit"] += 1
        return {**result, "cache": how}

    pipeline = state["pipeline"]
    try:
        res = pipeline.answer(body.question, k=body.k, mode=body.mode)
    except Exception as e:
        # Graceful degradation: the provider is down or over quota. Log the
        # detail server-side; give the client a clean, retryable error.
        log.error(json.dumps({"event": "pipeline_error", "error": f"{type(e).__name__}: {e}"[:300]}))
        METRICS["outcomes"]["error"] += 1
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Answer service temporarily unavailable",
                            headers={"Retry-After": "30"})

    payload = {
        "answer": res.answer,
        "citations": [{"id": pid, "snippet": pipeline.lookup[pid][:300]} for pid in res.citations],
        "refused": res.refused, "blocked_reason": res.blocked_reason, "flags": res.flags,
        "timings_ms": res.timings_ms, "disclaimer": res.disclaimer, "prompt_version": res.prompt_version,
    }
    METRICS["outcomes"]["blocked" if res.blocked_reason else ("refused" if res.refused else "answered")] += 1
    METRICS["latencies_ms"].append((time.perf_counter() - t0) * 1000)
    if not res.blocked_reason:                 # never cache blocked inputs
        state["cache"].put(body.question, payload, namespace)
    return {**payload, "cache": None}


@app.get("/metrics", tags=["ops"])
def metrics(claims: dict = Security(get_current_claims, scopes=["admin"])):
    from llm import USAGE
    lat = sorted(METRICS["latencies_ms"])
    return {
        "requests": dict(METRICS["requests"]),
        "outcomes": dict(METRICS["outcomes"]),
        "answer_latency_ms": {"p50": round(statistics.median(lat)) if lat else None,
                              "p95": round(lat[int(0.95 * (len(lat) - 1))]) if lat else None,
                              "n": len(lat)},
        "answer_cache": state["cache"].stats,
        "llm_usage": dict(USAGE),
    }


@app.delete("/cache", tags=["ops"])
def clear_cache(claims: dict = Security(get_current_claims, scopes=["admin"])):
    state["cache"].clear()
    return {"status": "cleared"}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.error(json.dumps({"event": "unhandled", "path": request.url.path, "error": type(exc).__name__}))
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
