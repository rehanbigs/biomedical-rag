# Biomedical RAG API: CPU-only image.
#
# Build:  docker build -t biomedical-rag .
# Run:    docker run --env-file .env -v "$PWD/data:/app/data" -p 8000:8000 biomedical-rag
#
# The FAISS index (data/, ~120 MB) is NOT baked in: build it once with
# `python src/index.py --build` and mount it. Large, rebuildable artifacts stay
# out of the image and out of git, and the image doesn't need rebuilding when
# the index changes.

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
COPY requirements.txt .
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# 2) Bake in the embedding model and dataset, so container start-up never
#    depends on reaching Hugging Face.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
 && python -c "from datasets import load_dataset; d='enelpol/rag-mini-bioasq'; load_dataset(d,'text-corpus'); load_dataset(d,'question-answer-passages')"

# 3) Code LAST: the layer that changes most often.
COPY src/ src/

# Don't run as root: if the app is compromised, the attacker isn't root in the container.
RUN useradd --create-home appuser && mkdir -p data notes results && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
