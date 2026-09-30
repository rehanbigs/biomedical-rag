"""Shared paths and settings: the one place every other file reads constants from.

Everything else in src/ imports from here so there is one place that knows
where data lives and which LLM to call.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder containing src/
ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

# --- Paths (data/ is gitignored; these files get rebuilt, not committed) ---
DATA_DIR = ROOT / "data"
NOTES_DIR = ROOT / "notes"
RESULTS_DIR = ROOT / "results"

INDEX_PATH = DATA_DIR / "bioasq.faiss"      # Stage 3
IDS_PATH = DATA_DIR / "ids.npy"             # Stage 3
EMBEDDINGS_PATH = DATA_DIR / "passages.npy" # Stage 2/3

for d in (DATA_DIR, NOTES_DIR, RESULTS_DIR):
    d.mkdir(exist_ok=True)

# --- Dataset ---
DATASET = "enelpol/rag-mini-bioasq"
CORPUS_CONFIG = "text-corpus"               # 40,181 passages
QA_CONFIG = "question-answer-passages"      # 707 question/answer pairs

# --- Embedding model (Stage 2) ---
EMBED_MODEL = "all-MiniLM-L6-v2"            # 384-dimensional vectors

# --- LLM (Stage 5+). Set these in .env, not here. ---
LLM_API_KEY = os.getenv("GROQ_API_KEY", "")
# Generator: small, cheap, no hidden reasoning tokens, cites as plain [id].
# (llama-3.1-8b-instant was retired from Groq; checked 2026-11-29.)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
# Judge (Stage 7): a DIFFERENT model family from the generator, so it isn't
# grading its own writing. Separate model = separate Groq rate-limit quota.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b")
LLM_CACHE_PATH = DATA_DIR / "llm_cache.sqlite"  # every response cached: reruns cost 0 calls
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
# Input guardrail classifier (tiny, 86M params): scores prompt-injection risk.
GUARD_MODEL = os.getenv("GUARD_MODEL", "meta-llama/llama-prompt-guard-2-86m")
# Groq free tier: 8,000 tokens/minute per model. The client paces itself
# below this so we never burn calls on 429 "rate limited" errors.
LLM_TOKENS_PER_MINUTE = int(os.getenv("LLM_TOKENS_PER_MINUTE", "7000"))

# --- Retrieval (Stages 2-6) ---
CANDIDATES_K = 50       # each retriever returns this many before fusion
FINAL_K = 5             # passages that go into the prompt
RRF_K = 60              # Reciprocal Rank Fusion constant (from the original paper)
# BM25 beat dense head-to-head on this corpus (311 vs 84 questions), so its
# ranking counts 1.5x in the fusion. Chosen by the ablation in eval_retrieval.py.
RRF_WEIGHT_DENSE = 1.0
RRF_WEIGHT_BM25 = 1.5
BM25_K1 = 1.5           # term-frequency saturation
BM25_B = 0.75           # document-length normalisation strength

# --- Guardrails (Stage 5) ---
MAX_QUESTION_CHARS = 500        # longer inputs are rejected before any model call
# Best cosine below this -> "not in my corpus", no LLM call. Calibrated in
# eval_retrieval.py: wrongly refuses 5/707 real questions, catches 6/8 off-topic.
MIN_DENSE_SCORE = 0.30
INJECTION_THRESHOLD = 0.50      # prompt-guard score above this -> block

# --- API auth (Stage 9). Override JWT_SECRET in .env for anything real. ---
JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-change-me")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = 30
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))

# --- Fail fast in production. The defaults above exist so the project runs
# out of the box locally; a public deployment running with them would accept
# forged tokens (anyone can sign a JWT with "dev-only-change-me") and a
# guessable admin password. Refuse to boot instead of serving insecurely.
APP_ENV = os.getenv("APP_ENV", "dev")
if APP_ENV == "production":
    _missing = [n for n in ("GROQ_API_KEY", "JWT_SECRET", "ADMIN_PASSWORD") if not os.getenv(n)]
    if _missing:
        raise RuntimeError(f"APP_ENV=production but {_missing} not set; refusing to start with dev defaults")
