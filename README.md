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

A corrective-RAG (CRAG) service served by FastAPI: a LangGraph workflow
routes each question, retrieves from your own documents, grades the
evidence with an LLM judge, falls back to web search when the evidence is
weak, rewrites and retries once, and abstains honestly instead of
guessing. It started from a 95-line CrewAI demo in
[patchy631/ai-engineering-hub](https://github.com/patchy631/ai-engineering-hub)
(`deploy-agentic-rag`, MIT) and was productionized across the modules that
separate a demo from a service: **security, guardrails, observability,
evaluation, and deployment** — plus the document-RAG layer the demo's name
promised but its code never had. The original CrewAI crew remains
available as a legacy mode for A/B comparison.

## What the demo did — and what it didn't

`POST {"query": "..."}` → crew researches the web → writer returns a report.
No auth, no input checks, no logging beyond `verbose=True`, no tests, no
evaluation, run by hand with `python server.py`.

And despite the name, the demo had **no document RAG at all**: no ingestion,
no chunking, no embeddings, no vector store. The Researcher only searched
the web via Tavily. This service adds a real retrieval layer, a
code-owned corrective workflow around it, a browser workspace that shows
every step of a run, and pages for ingesting documents and evaluating
answers — all behind the same API.

## What production added

| Module | Implementation |
|---|---|
| **Workflow** | LangGraph CRAG graph (`agentic_rag/workflow.py`): route → hybrid retrieve → set-level LLM evidence grading (GOOD/WEAK, with relied-on source markers) → web fallback → rewrite/retry → abstain. Every response carries a `meta` block with per-node measured timings, verdicts, and named sources |
| **Retrieval** | Chroma cosine + BM25, RRF-fused (k=60, top-5); 1000/200 chunking; `text-embedding-3-small`; optional relevance-gate floors on raw similarity/BM25 (off by default, calibrate before enabling) |
| **Ingestion** | Folder upload page (`GET /ingest`) and CLI (`ingest.py`) sharing one incremental sync: SHA-256 content-hash per file — unchanged files skipped, changed files re-indexed, removed files pruned. No reset needed. Optional DeepEval golden-set generation after ingestion |
| **Security** | `X-API-Key` auth in Starlette middleware, per-key token-bucket rate limiting (per-IP in public-demo mode), secrets only from env, non-root Docker user, fail-closed when no key is configured. In public-demo mode query and evaluation are open, but the ingestion API always requires a valid key |
| **Guardrails** | Input screen — empty/oversized queries, prompt-injection patterns, accidental PII; output check — empty/sourceless answers flagged. Warn-only by default (`GUARDRAILS_ENFORCE=1` to block) |
| **Observability** | One JSON log line per request (method, path, status, latency, request id), structured per-node workflow events in every response, optional OpenTelemetry export (`OTEL_ENABLED=1` + `[otel]` extras) |
| **Evaluation** | Evaluation page (`GET /eval`) and CLI: pick a golden set from `eval/`, run it against the workflow as a background job, get a DeepEval report (answer relevancy, contextual relevancy, correctness, faithfulness) saved server-side with JSON download. Legacy fact-check runner (`eval/run_eval.py`) kept for crew-vs-CRAG A/B; CI runs it as a gate when secrets exist |
| **Deployment** | `Dockerfile` (slim Python, healthcheck on `/health`, non-root), `docker-compose.yml`, GitHub Actions CI (lint → unit tests → docker build → eval gate), Hugging Face Space-ready frontmatter |

## Quickstart

Python 3.12 (CrewAI/LangChain pin `numpy<2`).

```bash
cp .env.example .env   # fill in API_KEY, TAVILY_API_KEY, OPENAI_API_KEY
python -m pip install -r requirements.txt
python server.py
```

Open http://localhost:8000 — the agent workspace. Enter your API key,
ask a question, and watch the 10-step trace (authenticate → rate limit →
guardrails → route → retrieve → grade → web fallback → rewrite/retry →
generate/abstain) fill in with measured timings and verdicts. From the
workspace you can open **Add company documents** (`/ingest`) and
**Run evaluation** (`/eval`).

API directly:

```bash
API_KEY=your-key python client.py --query "What is Qwen3?"
# or: curl -X POST localhost:8000/predict -H "X-API-Key: your-key" \
#        -H "Content-Type: application/json" -d '{"query": "What is Qwen3?"}'
```

`POST /predict` returns `{output, guardrails, meta}` — the answer with
inline citation markers, the guardrail verdicts, and the full run trace
(route, evidence source, grades, retries, per-node events, sources).
Health (unauthenticated, for load balancers): `GET /health`.

## Document ingestion

The corpus lives in `corpus/documents/` and is **git-ignored** — a fresh
clone starts web-only until you add documents. Two ways in, same sync:

- **Page:** open `/ingest`, enter the API key, choose a folder from your
  computer. Before you start, the page hashes every file in the browser
  and reports new / changed / unchanged against the store. Starting the
  job uploads the folder to `corpus/documents/<folder>/` and syncs:
  unchanged files are skipped (content-hash check), changed files are
  re-indexed, new files added, files removed from the folder pruned.
  Choosing the `documents` folder itself syncs the corpus root. Caps:
  500 files, 10 MB each, 50 MB total. When the job finishes, the running
  server hot-reloads its retriever — no restart.
- **CLI:** `python ingest.py` syncs `corpus/documents`;
  `python ingest.py --docs ./my-docs` syncs another folder;
  `--reset` rebuilds the collection from scratch.

Supported types: `.md`, `.txt`, `.pdf` (one document per PDF page).
Chunking is 1000 chars with 200 overlap; embeddings are OpenAI
`text-embedding-3-small`; Chroma persists under `data/` (git-ignored,
compose-mounted as a volume). Optionally, the ingestion job can generate
a DeepEval golden dataset from the folder it just ingested and save it
into `eval/` for the evaluation page.

## CRAG workflow (default)

`WORKFLOW_MODE=crag` (the default) runs a code-owned LangGraph graph —
corrective RAG with conditional edges:

```
route ── direct ──> answer            (greetings/small talk, no retrieval)
  │
  kb ──> retrieve ──> grade KB evidence ── GOOD ──> generate from KB
                            │
                           WEAK ──> Tavily search ──> grade web evidence
                                                            │        │
                                                          GOOD      WEAK
                                                            │        │
                                                    generate web   rewrite query
                                                                     + retry loop
                                                                     (bounded), then
                                                                     abstain honestly
```

The LLM makes every judgment (routing, evidence grading, rewriting,
generation); the graph decides when each judgment happens and what each
verdict triggers. Evidence grading is set-level LLM-as-judge with a
strict sufficiency bar — the grader must name the passages it relied on,
and empty evidence is WEAK without spending an LLM call. A retry re-runs
the full loop with the rewritten query (`WORKFLOW_MAX_RETRIES`, default
1); when retries run out the API abstains instead of generating from
evidence already graded weak. Generation cites sources with markers that
resolve to named sources in `meta.sources`, and a citation guardrail
verifies the answer only cites evidence it was given.

`WORKFLOW_MODE=crew` runs the original CrewAI Researcher + Writer crew
(LLM-directed tool choice) for A/B comparison; it is scheduled for
removal once the comparison is settled. `eval/run_eval.py --direct`
honours the same setting, so both modes score against the same golden
set.

## Evaluation

**Page:** open `/eval`, enter the API key, pick a golden set from the
dropdown (files in `eval/`, with question counts; invalid files are
shown with their validation error), and start. The run executes as a
background job — one at a time, shared with ingestion — and the report
renders in the page with per-question scores and a JSON download.
Reports are saved server-side under `eval/results/`. Evaluation is open
in public-demo mode (`AUTH_ENABLED=0`) — note a run spends LLM quota,
bounded by the per-IP rate limit and one job at a time.

**CLI:** the same DeepEval scoring without the server:

```bash
python -m eval.run_eval_with_deepeval            # judge defaults to gpt-6-luna
python -m eval.run_eval_with_deepeval --golden eval/golden_generated.yaml
```

Metrics: answer relevancy, contextual relevancy, correctness (G-Eval),
and faithfulness, threshold 0.7. The report records per-question scores,
reasons, evidence source, and means over successful measurements only.

**Golden sets:** `eval/golden_generated.yaml` (10 questions) was generated
from the corpus with DeepEval's synthesizer. Generate your own after
ingesting documents, either from the ingestion page checkbox or:

```bash
python -m eval.gen_golden_set_from_context --context corpus/documents --count 10
```

Golden files may use either schema — `question` + `expected_output`
(DeepEval) or `question-id` + `expected-answer` (hand-written) — the
loader accepts both. The legacy runner (`eval/run_eval.py`, fact-support
judging via `eval/judge.py`) remains for crew-vs-CRAG A/B and the CI
gate; it defaults to the same generated golden set.

## Tests

```bash
python -m pytest -q        # 114 unit tests — no keys or network
ruff check .               # lint
```

## Demo on Hugging Face

The repo is Space-ready: the frontmatter above declares the Docker SDK on
port 7860. The image contains no corpus (`corpus/documents` is
git-ignored local data); the entrypoint indexes it on first boot if
present, otherwise the Space starts web-only and documents can be added
through `/ingest`. Opening the Space URL shows the agent workspace; the
API is at `POST /predict` on the same URL.

Create the Space (about 5 minutes once the code is pushed):

```bash
# 1. Create an empty Space at huggingface.co/new-space
#    (SDK: Docker, visibility: Public or Private — your choice)
# 2. Push this repo into it:
git clone https://huggingface.co/spaces/<username>/<space-name>
cp -r <this project>/. <space-name>/   # incl. Dockerfile, entrypoint.sh, ui/, eval/
cd <space-name> && git add . && git commit -m "Agentic RAG API" && git push
```

Then set these in the Space → Settings → Variables and secrets:

| Secret | Purpose |
|---|---|
| `OPENAI_API_KEY` | Model + embeddings (required) |
| `TAVILY_API_KEY` | Web search fallback (required for web questions) |
| `AUTH_ENABLED` = `0` | Public demo mode: query/eval open, rate-limited per IP |
| `API_KEY` | Still set it: ingestion always requires this key, even in public mode |
| `RATE_LIMIT_PER_MINUTE` | Optional; default 30, use 10 for a public Space |

Notes:

- Secrets live only in the Space settings — never in the repo (`.env` is
  git-ignored and not copied into the image).
- The first build takes several minutes (CrewAI + Chroma are heavy).
- A free CPU Space is enough: all model work happens through the OpenAI
  API; nothing runs locally except web search and the vector store.
- Keep `AUTH_ENABLED=0` only for the public demo. For a private
  deployment, leave auth on and set `API_KEY` instead; the workspace,
  ingestion, and evaluation pages all take the key in a masked field.

## Configuration

All settings come from the environment (`.env` locally); see
`.env.example` for the annotated list. The ones that matter most:

| Variable | Default | Purpose |
|---|---|---|
| `API_KEY` / `API_KEYS` | — | Key(s) clients send as `X-API-Key` (fail-closed if unset) |
| `OPENAI_API_KEY`, `TAVILY_API_KEY` | — | Model/embeddings, web search |
| `CREW_LLM_MODEL` | `openai/gpt-6-luna` | Workflow/crew model |
| `WORKFLOW_MODE` | `crag` | `crag` (LangGraph) or `crew` (legacy CrewAI) |
| `WORKFLOW_MAX_RETRIES` | `1` | Rewrite-and-retry bound before abstaining |
| `AUTH_ENABLED` | `1` | `0` = public demo, per-IP rate limiting |
| `RATE_LIMIT_PER_MINUTE` | `30` | Per-key (or per-IP) token bucket |
| `CORPUS_DIR` | `corpus/documents` | Corpus root the sync manages |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunking |
| `RETRIEVAL_TOP_K` | `5` | Chunks passed to grading/generation |
| `RETRIEVAL_MIN_SIMILARITY` / `RETRIEVAL_MIN_BM25` | `0` (off) | Relevance-gate floors; calibrate first |
| `GUARDRAILS_ENFORCE` | `0` | `1` blocks bad inputs instead of warning |

Local-model path: set `USE_OLLAMA=1` (and `OLLAMA_MODEL=ollama/qwen3`)
with Ollama running, or use the commented-out `ollama` service in
`docker-compose.yml`. Privacy claims only hold on that path — the default
path calls hosted OpenAI + Tavily.

## Layout

```
server.py / client.py / ingest.py   entrypoints (serve / query / sync corpus)
agentic_rag/
  config.py                  env-based settings
  api.py                     FastAPI app: /predict, /health, /eval, /ingest
  workflow.py                LangGraph CRAG graph (default)
  crew.py / tools.py         legacy CrewAI crew + search_corpus tool
  grader.py                  LLM-as-judge evidence grader (GOOD/WEAK)
  ingestion_service.py       incremental content-hash sync + job manager
  ingestion.py               .txt/.md/.pdf loading
  chunking.py                1000/200 splitter, chunk ids with file hash
  embeddings.py              text-embedding-3-small
  vectorstore.py             persistent local Chroma collection
  retrieval.py               hybrid vector + BM25, RRF fusion
  auth.py / middleware.py    API-key auth + request logging (Starlette)
  ratelimit.py               per-key token bucket
  guardrails.py              input screening + output checks
  telemetry.py               JSON logging + optional OpenTelemetry
ui/                          workspace (index.html), eval.html, ingest.html
corpus/documents/            your corpus (git-ignored)
eval/
  golden_generated.yaml      DeepEval-generated golden questions
  run_eval_with_deepeval.py  DeepEval scoring (page + CLI)
  gen_golden_set_from_context.py  golden-set generation
  run_eval.py / judge.py     legacy fact-check runner (A/B + CI gate)
tests/                       114 unit tests (no network, no keys)
Dockerfile / docker-compose.yml / .github/workflows/ci.yml
```

## Known TODOs (honest list)

- Rate limiting is in-memory per process; multi-replica deployments need
  a shared store behind the same `allow(key)` interface.
- The output grounding check is a smoke check (citation/URL presence),
  not a faithfulness verdict — that is what the eval harness measures.
- Contextual relevancy is the weakest eval metric: generation sees all
  5 retrieved chunks, so irrelevant context dilutes the score. Filtering
  generation context to the grader's relied-on chunks is the planned fix.
- The golden set is small (10 generated questions); grow it with stable,
  non-time-sensitive facts as the corpus evolves.
- CrewAI legacy mode and its dependencies are removed once the A/B
  comparison is settled.
