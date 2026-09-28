"""Shared paths and settings. Boilerplate - you don't need to change this.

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
LLM_CACHE_PATH = DATA_DIR / "llm_cache.json"  # every response cached: reruns cost 0 calls
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
