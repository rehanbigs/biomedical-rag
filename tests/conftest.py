"""Make src/ importable from tests, and give tests a dummy API key so config loads."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
os.environ.setdefault("GROQ_API_KEY", "test-key")
