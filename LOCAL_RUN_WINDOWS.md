# Run it locally (Windows)

All commands in PowerShell, from the project folder.

## 1. Prerequisites

- Python 3.12 (`py -3.12 --version`). Get it from python.org and
  tick "Add Python to PATH" during install. **Do not use 3.13 or newer
  for this project:** LangChain caps numpy at <2, and numpy 1.26.4 has no
  prebuilt wheel for 3.13+, so pip tries to build numpy from source and
  fails with a Meson error unless a C compiler is installed. CI and the
  smoke test both run on 3.12.

## 2. Install dependencies

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Notes:

- If you already created `.venv` with a newer Python, delete it first:
  `rmdir /s .venv` (from the project folder), then run the commands above.
- Use `python -m pip`, **not** bare `pip`: on this machine Device Guard
  blocks `pip.exe`, and `python -m pip` goes around it.
- If `Activate.ps1` is blocked by the execution policy, run this first
  (applies to the current shell only):
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
  Or skip activation and call the venv Python directly:
  `.venv\Scripts\python.exe -m pip install -r requirements.txt`
- The install takes several minutes — CrewAI and Chroma are heavy.
  If a big wheel (e.g. pyarrow) stalls on download, retry the same command;
  pip resumes partial downloads.

## 3. Configure keys

```powershell
copy .env.example .env
notepad .env
```

Fill in:

| Variable | Value | Where to get it |
|---|---|---|
| `API_KEY` | any long random string you invent | this is the key *clients* must send |
| `TAVILY_API_KEY` | your Tavily key | tavily.com (free tier exists) |
| `OPENAI_API_KEY` | your OpenAI key | platform.openai.com/api-keys |

## 4. Index your documents

```powershell
python ingest.py
```

This syncs `corpus\documents` incrementally: unchanged files are skipped
(content-hash check), changed files re-indexed. Or use the ingestion page
at http://127.0.0.1:8000/ingest to upload a folder. The index lives in
`data/` (git-ignored). Rebuild any time with `python ingest.py --reset`.

## 5. Start the server

```powershell
python server.py
```

- Demo page: http://localhost:8000/ (ask questions in the browser)
- Health: http://localhost:8000/health (should return 200)
- API: `POST http://localhost:8000/predict`

Leave this window running. Open a second PowerShell window for the tests below.

## 6. Test it end to end

```powershell
$env:API_KEY = "<the key from your .env>"
python client.py --query "How do I connect to the company VPN from home?"
python client.py --query "What is Qwen3?"
```

- The first question is answered from your corpus if it covers it (check
  the citations). The second goes to the web. First run can take 1–3 minutes
  while the two agents work; later ones are similar — this is a research
  crew, not a single LLM call.
- `401` means the client key doesn't match the server's `API_KEY`.
- `429` means the rate limit (30/min default) tripped.

## 7. Run the eval

```powershell
python -m eval.run_eval --api-key $env:API_KEY
```

Reports land in `eval/results/<timestamp>.json`. Exit code is non-zero when
the pass rate is below 0.7. Direct mode (no server needed) also works:
`python -m eval.run_eval --direct`.

## 8. Try the LangGraph CRAG workflow

Default mode is the CrewAI crew (`WORKFLOW_MODE=crew`). To run the
corrective-RAG graph instead, add this line to `.env` and restart the
server:

```
WORKFLOW_MODE=crag
```

Then ask the question that started this design — the corpus has
nothing about China, so the graph should grade the KB evidence WEAK,
fall back to Tavily, and answer from the web:

```powershell
python client.py --query "What is the capital city of China?"
```

`client.py` prints the workflow `meta` block (route, evidence source,
grades, retries) after the answer — that block is how you verify the
graph took the path you expect. Remove the `.env` line (or set it back
to `crew`) to return to the crew.

A/B the two modes on the same golden set, in-process. PowerShell does
not support the bash `VAR=value command` prefix, so set the variable
in its own statement:

```powershell
$env:WORKFLOW_MODE = "crew"; python -m eval.run_eval --direct
$env:WORKFLOW_MODE = "crag"; python -m eval.run_eval --direct
Remove-Item Env:WORKFLOW_MODE
```

Compare the two reports in `eval/results/` before flipping the default.

## 9. Run the unit tests

```powershell
python -m pytest -q
```

56 tests, all pure functions — no keys or network needed.

## Troubleshooting

- **Port 8000 in use**: set `PORT=8001` in `.env` and use
  http://localhost:8001/ instead.
- **Chroma errors after changing chunking**: `python ingest.py --reset`.
- **Server starts but answers are web-only**: the corpus wasn't ingested —
  run step 4 and restart the server (the index loads at startup).
- **Hugging Face deploy comes later** — this local run is the first gate.
  The Space deploy is documented in the README's "Demo on Hugging Face"
  section.
