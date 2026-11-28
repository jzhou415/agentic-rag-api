"""Eval runner: score the API against the golden set and write a report.

Two modes:
  HTTP (default): POST each golden question to a running server.
      python -m eval.run_eval --url http://localhost:8000/predict --api-key $API_KEY
  Direct: run the crew in-process (no server needed, slower to start).
      python -m eval.run_eval --direct

Writes eval/results/<timestamp>.json and prints a summary. Exits non-zero
when the pass rate is below --min-pass-rate (default 0.7), so CI can gate
on it — see .github/workflows/ci.yml.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentic_rag.telemetry import get_logger
from eval.judge import QuestionResult, aggregate, judge_answer

logger = get_logger(__name__)


def load_golden(path: Path) -> list[dict]:
    with open(path) as f:
        return yaml.safe_load(f)


def ask_http(url: str, api_key: str, question: str) -> str:
    resp = httpx.post(
        url, json={"query": question}, headers={"X-API-Key": api_key}, timeout=300
    )
    resp.raise_for_status()
    return resp.json().get("output", "")


def ask_direct(crew, question: str) -> str:
    result = crew.kickoff(inputs={"query": question})
    return getattr(result, "raw", None) or str(result)


def build_direct_crew():  # type: ignore[no-untyped-def]
    """Build the crew for --direct mode, with the corpus retriever when available."""
    from agentic_rag.config import Settings
    from agentic_rag.crew import build_crew
    from agentic_rag.retrieval import Retriever

    settings = Settings.from_env()
    retriever = None
    try:
        candidate = Retriever(settings)
        if candidate.count > 0:
            retriever = candidate
    except Exception as exc:  # noqa: BLE001 -- any corpus failure degrades to web-only
        logger.warning(f"corpus unavailable, running web-only: {exc}")
    return build_crew(settings, retriever=retriever)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Agentic RAG API")
    parser.add_argument("--golden", default=str(Path(__file__).parent / "golden.yaml"))
    parser.add_argument("--url", default="http://localhost:8000/predict")
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument("--direct", action="store_true", help="run the crew in-process")
    parser.add_argument("--min-pass-rate", type=float, default=0.7)
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()

    if not args.direct and not args.api_key:
        print("error: --api-key or API_KEY is required for HTTP mode", file=sys.stderr)
        return 2

    golden = load_golden(Path(args.golden))
    direct_crew = build_direct_crew() if args.direct else None
    results: list[QuestionResult] = []
    for item in golden:
        qid = item["id"]
        print(f"[{qid}] {item['question']}", flush=True)
        try:
            answer = ask_direct(direct_crew, item["question"]) if args.direct else ask_http(
                args.url, args.api_key, item["question"]
            )
        except Exception as exc:  # noqa: BLE001 -- one bad question must not kill the eval run
            results.append(
                QuestionResult(
                    id=qid, question=item["question"], answer="",
                    expected_count=len(item["expected_facts"]),
                    error=f"request failed: {exc}",
                )
            )
            continue
        judged = judge_answer(item["question"], item["expected_facts"], answer)
        judged.id = qid
        results.append(judged)
        print(f"    faithfulness={judged.faithfulness:.2f} relevance={judged.relevance:.2f} "
              f"passed={judged.passed} {judged.notes}", flush=True)

    summary = aggregate(results)
    summary["by_question"] = [
        {
            "id": r.id,
            "faithfulness": round(r.faithfulness, 3),
            "relevance": round(r.relevance, 3),
            "passed": r.passed,
            "error": r.error,
        }
        for r in results
    ]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"eval-{stamp}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n{json.dumps({k: v for k, v in summary.items() if k != 'by_question'}, indent=2)}")
    print(f"report: {out_path}")
    return 0 if summary["pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())
