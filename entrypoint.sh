#!/bin/sh
# Container entrypoint (used by the Dockerfile, incl. Hugging Face Spaces).
# 1. Index corpus/documents if present and the Chroma collection is
#    empty, so a fresh Space answers corpus questions out of the box.
# 2. Start the API server.
# Ingest is best-effort: if it fails (e.g. no OPENAI_API_KEY), the server
# still starts and runs web-only.
set -e

COUNT=$(python -c "from agentic_rag.config import Settings; from agentic_rag.vectorstore import CorpusStore; print(CorpusStore(Settings.from_env()).count())" 2>/dev/null || echo 0)

if [ "$COUNT" = "0" ]; then
  echo "Corpus empty — ingesting corpus/documents..."
  python ingest.py || echo "Ingest failed (no corpus/documents or OPENAI_API_KEY) — continuing web-only."
else
  echo "Corpus ready: $COUNT chunks indexed."
fi

exec python server.py
