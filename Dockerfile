# Slim Python base. We run as a non-root user.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System deps:
#  - build-essential: building wheels for some scientific deps
#  - libpq-dev: psycopg/asyncpg native bits (asyncpg actually ships static, but harmless)
#  - curl: used by docker-compose healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching)
COPY pyproject.toml /app/
RUN pip install --upgrade pip && \
    pip install -e .

# Copy source last so code changes don't bust the deps layer
COPY src/ /app/src/
COPY tests/ /app/tests/
COPY fixtures/ /app/fixtures/

# Pre-fetch the cross-encoder reranker so cold-start in production is fast.
# Building once at image-bake time is preferable to first-request latency.
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" || true

# Non-root user for runtime.
RUN useradd --create-home --shell /bin/bash app && chown -R app:app /app
USER app

EXPOSE 8080

# uvicorn is invoked via the package's main module so reload-free production startup is consistent.
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
