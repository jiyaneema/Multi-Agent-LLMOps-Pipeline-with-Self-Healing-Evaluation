# syntax=docker/dockerfile:1

# Two stages so the uv binary, the lockfile and the build cache never ship in the
# runtime image: only the resolved .venv crosses the boundary.
FROM python:3.14-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build

# Dependencies resolve from the lockfile alone, so this layer stays cached until
# a dependency actually changes rather than on every source edit.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project --no-dev

# all-MiniLM-L6-v2 is downloaded at build time so the container needs no network
# on first boot and the first question is not blocked on a model download.
ENV HF_HOME=/opt/hf
RUN /opt/venv/bin/python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"


FROM python:3.14-slim AS runtime

# libgomp1 is torch's OpenMP runtime and is not in the slim base image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf

WORKDIR /app
COPY agents/ ./agents/
COPY api/ ./api/
COPY eval/ ./eval/
COPY frontend/ ./frontend/
COPY pipeline/ ./pipeline/
COPY rag/ ./rag/
COPY data/ ./data/
COPY .streamlit/ ./.streamlit/
# The self-hosted woff2 files the [[theme.fontFaces]] urls point at. Without
# them the container falls back to the system sans-serif instead of Outfit.
COPY static/ ./static/
COPY app.py ./

# Qdrant takes an exclusive lock on its directory, so it must be writable by the
# non-root user and must not be a read-only mount.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/qdrant_db \
    && chown -R app:app /app /opt/hf
USER app

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py"]
