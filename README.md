---
title: Agentic RAG API
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Agentic RAG API — production-hardened

A CrewAI research crew (Researcher + Writer agents) served as an HTTP API by
LitServe — taken from a 95-line demo in
[patchy631/ai-engineering-hub](https://github.com/patchy631/ai-engineering-hub)
(`deploy-agentic-rag`, MIT) and productionized across the five modules that
separate a demo from a service: **security, guardrails, observability,
evaluation, and deployment** — plus the document-RAG layer the demo's name
promised but its code never had.

## What the demo did — and what it didn't

`POST {"query": "..."}` → crew researches the web → writer returns a report.
No auth, no input checks, no logging beyond `verbose=True`, no tests, no
evaluation, run by hand with `python server.py`.

And despite the name, the demo had **no document RAG at all**: no ingestion,
no chunking, no embeddings, no vector store. The Researcher only searched
the web via Serper. This scaffold adds a real retrieval layer (below) — the
crew now searches the user's own documents first and the web second.

## What production added

| Module | Implementation |
|---|---|
| **Security** | `X-API-Key` auth in Starlette middleware (`agentic_rag/middleware.py`, pure check in `auth.py`), per-key token-bucket rate limiting (`ratelimit.py`), secrets only from env, non-root Docker user, fail-closed when no key is configured |
| **Guardrails** | Input screen — empty/oversized queries, prompt-injection patterns, accidental PII (`guardrails.screen_input`); output check — empty/sourceless answers flagged (`guardrails.check_output`). Warn-only by default (`GUARDRAILS_ENFORCE=1` to block) |
| **Observability** | One JSON log line per request (method, path, status, latency, request id), structured guardrail events, optional OpenTelemetry export (`OTEL_ENABLED=1` + `[otel]` extras) |
| **Evaluation** | Golden set (`eval/golden.yaml`, 8 questions as checkable facts) + LLM-as-judge (faithfulness + relevance, `eval/judge.py`) + runner that writes a JSON report and exits non-zero below the pass threshold (`eval/run_eval.py`). CI runs it as a gate when secrets exist |
| **Deployment** | `Dockerfile` (slim Python, healthcheck on LitServe's built-in `/health`), `docker-compose.yml`, GitHub Actions CI (lint → unit tests → docker build → eval gate) |

## Quickstart

```bash
cp .env.example .env   # fill in API_KEY, SERPER_API_KEY, OPENAI_API_KEY
pip install -r requirements.txt
python server.py
```

```bash
API_KEY=your-key python client.py --query "What is Qwen3?"
# or: curl -X POST localhost:8000/predict -H "X-API-Key: your-key" \
#        -H "Content-Type: application/json" -d '{"query": "What is Qwen3?"}'
```

Health (unauthenticated, for load balancers): `GET /health`.

## Demo on Hugging Face

The repo is Space-ready: the frontmatter above declares the Docker SDK on
port 7860, and the entrypoint indexes the sample corpus on first boot, so a
fresh Space answers corpus questions out of the box. Opening the Space URL
shows the demo page (`ui/index.html`, served at `GET /`); the API is at
`POST /predict` on the same URL.

Create the Space (about 5 minutes once the code is pushed):

```bash
# 1. Create an empty Space at huggingface.co/new-space
#    (SDK: Docker, visibility: Public or Private — your choice)
# 2. Push this repo into it:
git clone https://huggingface.co/spaces/<username>/<space-name>
cp -r <this project>/. <space-name>/   # incl. Dockerfile, entrypoint.sh, ui/
cd <space-name> && git add . && git commit -m "Agentic RAG API" && git push
```

Then set these in the Space → Settings → Variables and secrets:

| Secret | Purpose |
|---|---|
| `OPENAI_API_KEY` | Model + embeddings (required — the crew and ingest need it) |
| `SERPER_API_KEY` | Web search fallback (required for web questions) |
| `AUTH_ENABLED` = `0` | Public demo mode: no API key required, rate-limited per IP |
| `RATE_LIMIT_PER_MINUTE` | Optional; default 30 |

Notes:

- Secrets live only in the Space settings — never in the repo (`.env` is
  git-ignored and not copied into the image).
- The first build takes several minutes (CrewAI + Chroma are heavy). The
  Space then starts in ~1–2 minutes; the entrypoint ingests the two sample
  docs before the server comes up.
- A free CPU Space is enough: all model work happens through the OpenAI API,
  nothing runs locally except the web search and the vector store.
- Keep `AUTH_ENABLED=0` only for the public demo. For a private deployment,
  leave auth on and set `API_KEY` instead.
- To demo with auth on instead, set `API_KEY` in the Space secrets and type
  it into the demo page's key field.

## Document RAG

Pipeline — same stack shape as the RagBenchmarkPlatform:

```
corpus/*.md|*.txt|*.pdf
  -> ingestion.py      (load; one Document per file, per PDF page)
  -> chunking.py       (LangChain RecursiveCharacterTextSplitter, 1000/200)
  -> embeddings.py     (OpenAI text-embedding-3-small)
  -> vectorstore.py    (persistent local Chroma collection)
  -> retrieval.py      (Chroma cosine top-k + BM25 top-k, RRF-fused)
  -> tools.py          (search_corpus CrewAI tool, cited [1], [2], ...)
```

Index documents with:

```bash
python ingest.py --docs ./corpus            # index the sample corpus
python ingest.py --docs ./my-docs --reset   # rebuild from scratch
```

The server loads the index at startup; with an empty or missing corpus it
logs a warning and runs web-only, exactly like the demo. The sample corpus
(`corpus/project-overview.md`, `corpus/deployment-notes.md`) describes this
project itself, so the pipeline is runnable out of the box. Score
corpus-grounded answers with the separate golden set:

```bash
python -m eval.run_eval --golden eval/golden_corpus.yaml --api-key $API_KEY
```

Chroma persists under `data/` (git-ignored, compose-mounted as a volume).

## Tests and eval

```bash
python -m pytest -q        # unit tests — pure functions, no keys or network
ruff check .               # lint
python -m eval.run_eval --api-key $API_KEY        # against a running server
python -m eval.run_eval --direct                  # crew in-process, no server
```

Eval reports land in `eval/results/<timestamp>.json`. The pass threshold is
0.7 mean faithfulness per question by default (`--min-pass-rate`).

## Local-model path

Set `USE_OLLAMA=1` (and `OLLAMA_MODEL=ollama/qwen3`) with Ollama running, or
use the commented-out `ollama` service in `docker-compose.yml`. The README's
"100% private" claim only holds on this path — the default path calls hosted
OpenAI + Serper.

## Layout

```
server.py / client.py / ingest.py   entrypoints (serve / query / index)
agentic_rag/
  config.py                  env-based settings (incl. RAG settings)
  crew.py                    the demo's two-agent crew, model pinned explicitly
  api.py                     LitServe LitAPI: decode -> predict -> encode
  auth.py / middleware.py    API-key auth + request logging (Starlette)
  ratelimit.py               per-key token bucket
  guardrails.py              input screening + output checks
  telemetry.py               JSON logging + optional OpenTelemetry
  ingestion.py               .txt/.md/.pdf loading
  chunking.py                1000/200 splitter, p<page>_c<nn> chunk ids
  embeddings.py              text-embedding-3-small
  vectorstore.py             persistent local Chroma collection
  retrieval.py               hybrid vector + BM25, RRF fusion
  tools.py                   search_corpus CrewAI tool
corpus/                      sample corpus (project docs)
eval/
  golden.yaml                golden questions as checkable facts (web)
  golden_corpus.yaml         golden questions answered from the corpus
  judge.py                   LLM-as-judge (faithfulness, relevance)
  run_eval.py                runner + JSON report
tests/                       unit tests (no network, no keys)
Dockerfile / docker-compose.yml / .github/workflows/ci.yml
```

## Known TODOs (honest list)

- LitServe surfaces `decode_request` errors as 5xx; a proper 400-mapping for
  bad input is not wired yet.
- Rate limiting is in-memory per process; multi-replica deployments need a
  shared store behind the same `allow(key)` interface.
- The BM25 index is built from the store at server start; re-ingesting while
  the server runs requires a restart to pick up new chunks.
- The output grounding check is a smoke check (citation/URL presence), not a
  faithfulness verdict — that is what the eval harness measures.
- The golden set is small (8 web + 3 corpus questions) and web-dependent;
  grow it with stable, non-time-sensitive facts as the service evolves.
