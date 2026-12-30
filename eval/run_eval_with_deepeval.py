"""Score golden_generated.yaml against the CRAG workflow using DeepEval.

    python -m eval.run_eval_with_deepeval --model gpt-4o-mini

Writes per-question answers, retrieved evidence, metric scores, and means to JSON.
Requires the eval extra, model credentials, and an ingested corpus.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic_rag.config import Settings

METRIC_NAMES = ("answer_relevancy", "contextual_relevancy", "correctness", "faithfulness")
CONTEXT_METRICS = {"contextual_relevancy", "faithfulness"}


def build_metrics(model: str | None = None) -> dict:
    """Create fresh metric instances so failed measurements cannot reuse old scores."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.test_case import SingleTurnParams

    options = {"model": model} if model else {}
    return {
        "answer_relevancy": AnswerRelevancyMetric(threshold=0.7, **options),
        "contextual_relevancy": ContextualRelevancyMetric(threshold=0.7, **options),
        "correctness": GEval(
            name="Correctness",
            criteria=(
                "Determine whether the actual output is factually correct based on the expected output"
            ),
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
            **options,
        ),
        "faithfulness": FaithfulnessMetric(threshold=0.7, **options),
    }


def build_workflow_ask(settings: Settings | None = None):
    """Run the CRAG graph and return its answer with the evidence used to generate it."""
    from agentic_rag.retrieval import Retriever
    from agentic_rag.workflow import build_workflow

    settings = settings if settings is not None else Settings.from_env()
    retriever = Retriever(settings)
    if retriever.count == 0:
        raise ValueError("corpus is empty; run python ingest.py before evaluating corpus questions")
    graph = build_workflow(settings, retriever=retriever)

    def ask(question: str) -> dict:
        state = graph.invoke(
            {"query": question, "attempts": 0, "rewritten_queries": []},
            config={"recursion_limit": 50},
        )
        source = state.get("evidence_source", "none")
        if source in ("kb", "web"):
            evidence = [state.get(f"{source}_evidence", "")]
        else:
            # Abstentions can still have retrieved evidence, even though no answer was generated.
            evidence = [state.get("kb_evidence", ""), state.get("web_evidence", "")]
        return {
            "actual_output": state.get("answer", ""),
            "retrieval_context": [text for text in evidence if text.strip()],
            "evidence_source": source,
        }

    return ask


def load_questions(path: Path) -> list[dict]:
    items = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("golden file must contain a nonempty list of questions")
    normalized = []
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise TypeError(f"golden item {index} must be an object")
        # Accept the hand-written golden-dataset schema as aliases:
        # question-id -> id, expected-answer -> expected_output.
        item = dict(item)
        if "id" not in item and "question-id" in item:
            item["id"] = item["question-id"]
        if "expected_output" not in item and "expected-answer" in item:
            item["expected_output"] = item["expected-answer"]
        for field in ("question", "expected_output"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"golden item {index} needs a nonempty {field}")
        normalized.append(item)
    return normalized


def is_configuration_error(exc: Exception) -> bool:
    """Recognize permanent API configuration failures, including wrapped SDK errors."""
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        body = getattr(current, "body", None)
        details = body.get("error", body) if isinstance(body, dict) else {}
        if not isinstance(details, dict):
            details = {}
        code = getattr(current, "code", None) or details.get("code")
        if getattr(current, "status_code", None) in (401, 403, 404) or code in {
            "unsupported_value", "unsupported_parameter", "model_not_found", "invalid_api_key",
            "insufficient_permissions",
        }:
            return True
        # Some integrations preserve only the original SDK error text.
        text = str(current).lower()
        if any(marker in text for marker in (
            "unsupported_value", "unsupported_parameter", "model_not_found", "invalid_api_key",
        )) or ("temperature" in text and "only the default" in text):
            return True
        current = current.__cause__ or current.__context__
    return False


def evaluate_questions(items: list[dict], ask, metric_factory=build_metrics,
                       test_case_factory=None, progress=None) -> list[dict]:
    if test_case_factory is None:
        from deepeval.test_case import LLMTestCase

        test_case_factory = LLMTestCase
    results = []
    abort_reason = None
    for index, item in enumerate(items, 1):
        row = {
            "id": item.get("id", f"q{index:03d}"),
            "question": item["question"],
            "expected_output": item["expected_output"],
            "context": item.get("context", []),
            "actual_output": None,
            "retrieval_context": [],
            "metrics": {
                name: {"status": "skipped", "score": None, "threshold": None,
                       "passed": None, "reason": None, "error": None,
                       "skip_reason": "question_not_completed"}
                for name in METRIC_NAMES
            },
            "error": None,
            "error_stage": None,
            "fatal_error": False,
            "status": "pending",
            "skip_reason": None,
        }
        if abort_reason is not None:
            row.update(status="skipped", skip_reason=f"run aborted: {abort_reason}")
            for entry in row["metrics"].values():
                entry["skip_reason"] = "run_aborted"
            results.append(row)
            continue
        print(f"[{index}/{len(items)}] {row['id']}: {row['question']}", flush=True)
        if progress is not None:
            progress(index - 1, len(items), row["id"])
        stage = "workflow"
        try:
            response = ask(item["question"])
            answer = response["actual_output"]
            retrieval_context = response["retrieval_context"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("workflow returned an empty actual_output")
            if not isinstance(retrieval_context, list) or any(
                not isinstance(text, str) or not text.strip() for text in retrieval_context
            ):
                raise ValueError("retrieval_context must be a list of nonempty strings")
            row.update(actual_output=answer, retrieval_context=retrieval_context,
                       evidence_source=response.get("evidence_source"))
            stage = "evaluation_setup"
            test_case = test_case_factory(
                input=item["question"], actual_output=answer,
                expected_output=item["expected_output"],
                context=item.get("context") or None,
                retrieval_context=retrieval_context,
            )
            metrics = metric_factory()
            row["status"] = "completed"
            for name in METRIC_NAMES:
                measured = row["metrics"][name]
                if abort_reason is not None:
                    measured["skip_reason"] = "run_aborted"
                    continue
                if name in CONTEXT_METRICS and not retrieval_context:
                    measured["skip_reason"] = "no_retrieved_evidence"
                    continue
                try:
                    metric = metrics[name]
                    measured["threshold"] = metric.threshold
                    measured["evaluation_model"] = getattr(metric, "evaluation_model", None)
                    metric.measure(test_case)
                    score = float(metric.score)
                    if not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError(f"invalid metric score: {score}")
                    measured.update(status="scored", skip_reason=None,
                                    score=score, reason=metric.reason,
                                    passed=bool(metric.is_successful()))
                except Exception as exc: # noqa: BLE001
                    measured.update(status="error", score=None, passed=None,
                                    skip_reason=None, error=str(exc))
                    if is_configuration_error(exc):
                        abort_reason = str(exc)
                        row["fatal_error"] = True
        except Exception as exc: # noqa: BLE001
            row.update(status="error", error=str(exc), error_stage=stage,
                       fatal_error=is_configuration_error(exc))
            for entry in row["metrics"].values():
                entry["skip_reason"] = f"{stage}_failed"
            if row["fatal_error"]:
                abort_reason = str(exc)
        results.append(row)
    return results


def summarize(results: list[dict]) -> dict:
    """Means exclude failed measurements; counts make incomplete runs explicit."""
    summary = {
        "question_count": len(results),
        "attempted_count": sum(row["status"] != "skipped" for row in results),
        "question_errors": sum(bool(row["error"]) for row in results),
        "workflow_errors": sum(row["error_stage"] == "workflow" for row in results),
        "question_skipped": sum(row["status"] == "skipped" for row in results),
        "metrics": {},
    }
    for name in METRIC_NAMES:
        measurements = [row["metrics"].get(name, {}) for row in results]
        valid = [entry for entry in measurements if entry.get("status") == "scored"]
        summary["metrics"][name] = {
            "mean": sum(entry["score"] for entry in valid) / len(valid) if valid else None,
            "scored_count": len(valid),
            "error_count": sum(entry.get("status") == "error" for entry in measurements),
            "skipped_count": sum(entry.get("status") == "skipped" for entry in measurements),
            "passed_count": sum(bool(entry["passed"]) for entry in valid),
        }
    summary["run_status"] = (
        "aborted" if any(row["fatal_error"] for row in results) else
        "incomplete" if summary["question_errors"] or any(
            entry["error_count"] or entry["skipped_count"]
            for entry in summary["metrics"].values()
        ) else "completed"
    )
    return summary


def save_report(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = out_dir / f"deepeval-{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path,
                        default=Path(__file__).with_name("golden_generated.yaml"))
    parser.add_argument("--model", default="gpt-6-luna",
                        help="judge model (default: gpt-6-luna); workflow uses CREW_LLM_MODEL")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args(argv)
    try:
        items = load_questions(args.golden)
        settings = Settings.from_env()
        ask = build_workflow_ask(settings)
        started = datetime.now(UTC).isoformat()
        results = evaluate_questions(items, ask, metric_factory=lambda: build_metrics(args.model))
        summary = summarize(results)
        report = {
            "schema_version": 2,
            "started_at": started,
            "finished_at": datetime.now(UTC).isoformat(),
            "golden_file": str(args.golden.resolve()),
            "workflow": "crag",
            "workflow_model": settings.llm_model.removeprefix("openai/"),
            "workflow_temperature": None,
            "judge_model": args.model or "DeepEval default (see per-metric evaluation_model)",
            "mean_policy": "arithmetic mean of successful measurements; failures excluded",
            "summary": summary,
            "by_question": results,
        }
        path = save_report(report, args.out_dir)
    except Exception as exc: # noqa: BLE001
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    print(f"report: {path}")
    return 0 if summary["run_status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
