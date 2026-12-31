# Production image for the Agentic RAG API.
# Also the Hugging Face Space image: Spaces route to port 7860, so the
# server listens on $PORT (7860 here). FastAPI exposes GET /health — the
# HEALTHCHECK uses it so orchestrators only route to ready workers.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY agentic_rag ./agentic_rag
COPY server.py client.py ingest.py entrypoint.sh ./
COPY eval ./eval
COPY ui ./ui
# No corpus in the image: corpus/documents is git-ignored (local data).
# Create the empty dir so ingestion uploads and entrypoint have a target;
# the Space starts web-only until documents are uploaded via /ingest.
RUN mkdir -p corpus/documents data

# NOTE: no VOLUME directive on purpose. An anonymous volume is created
# owned by root, and this image runs as non-root `appuser` — Chroma would
# fail to write the index there and the Space would silently degrade to
# web-only. The index lives on the container filesystem (rebuilt by the
# entrypoint on each fresh start); compose bind-mounts ./data for local use.

RUN useradd -m appuser && chown -R appuser:appuser /app \
    && chmod +x entrypoint.sh
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT:-7860}/health || exit 1

ENTRYPOINT ["./entrypoint.sh"]
