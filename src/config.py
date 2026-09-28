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
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
