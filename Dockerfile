# Biomedical RAG API: CPU-only image.
#
# Local:  docker build -t biomedical-rag .
#         docker run --env-file .env -v "$PWD/data:/app/data" -p 8000:8000 biomedical-rag
# Deploy: GitHub Actions builds this file, pushes it to GitHub Container
#         Registry and rolls it out to Azure Container Apps (.github/workflows/).
#
# The FAISS index (~62 MB) is never in git. Locally you mount data/. For the
# deployed image, pass --build-arg INDEX_URL=<release download URL> and the build
# downloads the index from that GitHub Release (an artifact store, versioned
# separately from the code), checks its SHA-256, and bakes it into the image.

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# 1) Dependencies FIRST. Docker caches each layer and reuses it until its
#    inputs change. requirements.txt changes rarely and src/ changes all the
#    time, so copying requirements alone means code edits don't trigger a
#    10-minute reinstall. CPU torch first, so pip doesn't pull the multi-GB CUDA build.
#    pip is upgraded (and pinned) first: the pip 23.0.1 that ships with
#    python:3.10-slim rejects the PyTorch index's wheels for typing-extensions
#    over a name-spelling mismatch, falls back to building from source, and
#    fails because that index has no flit_core. Newer pip accepts the wheels.
COPY requirements.txt .
RUN pip install pip==26.3 \
 && pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# 2) Bake in the embedding model and dataset, so container start-up never
#    depends on reaching Hugging Face.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
 && python -c "from datasets import load_dataset; d='enelpol/rag-mini-bioasq'; load_dataset(d,'text-corpus'); load_dataset(d,'question-answer-passages')"

# 3) The prebuilt index, only when INDEX_URL is given. It changes rarely, so
#    it sits before the code: code edits reuse this cached layer.
ARG INDEX_URL=""
COPY deploy/fetch_index.py deploy/
RUN if [ -n "$INDEX_URL" ]; then python deploy/fetch_index.py "$INDEX_URL" data; fi

# 4) Code LAST: the layer that changes most often.
COPY src/ src/

# Don't run as root: if the app is compromised, the attacker isn't root in the container.
RUN useradd --create-home --uid 1000 appuser && mkdir -p data notes results && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
