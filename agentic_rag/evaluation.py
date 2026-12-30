"""Background evaluation jobs for the /eval endpoints.

Wraps eval/run_eval_with_deepeval.py in a one-at-a-time background job:
an evaluation run takes minutes (workflow + judge LLM calls per
question), so POST /eval/run starts a thread and returns a job id the
UI polls. Golden files are chosen from the server's eval/ directory by
name only — the browser never supplies filesystem paths — and reports
are saved server-side under eval/results/ by the existing save_report.

The runner is injectable so API tests run with fakes and never spend
LLM quota.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .config import Settings
from .telemetry import get_logger, log_event

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"
DEFAULT_JUDGE_MODEL = "gpt-6-luna"


def list_golden_files(eval_dir: Path = EVAL_DIR) -> list[dict]:
    """Golden-set YAML files available for selection, with question counts.

    Files that fail validation are listed with their error instead of
    being hidden, so a broken golden set is visible in the UI.
    """
    from eval.run_eval_with_deepeval import load_questions

    entries = []
    for path in sorted(eval_dir.glob("*.yaml")):
        entry: dict = {"name": path.name, "question_count": None, "error": None}
        try:
            entry["question_count"] = len(load_questions(path))
        except Exception as exc:  # noqa: BLE001 -- surface, don't hide
            entry["error"] = str(exc)
        entries.append(entry)
    return entries


def resolve_golden_file(name: str, eval_dir: Path = EVAL_DIR) -> Path:
    """Resolve a browser-supplied golden file *name* inside eval/.

    Only a bare filename is accepted: any path separator or parent
    reference is rejected, so the endpoint cannot be used to read
    arbitrary files.
    """
    if not name or Path(name).name != name or not name.endswith(".yaml"):
        raise ValueError(f"invalid golden file name: {name!r}")
    path = (eval_dir / name).resolve()
    if path.parent != eval_dir.resolve() or not path.is_file():
        raise FileNotFoundError(f"golden file not found: {name}")
    return path


def run_evaluation(
    settings: Settings,
    golden_path: Path,
    judge_model: str,
    progress=None,  # type: ignore[no-untyped-def]
) -> tuple[dict, Path]:
    """Default runner: DeepEval scoring of one golden file, saved to disk.

    Always evaluates the CRAG graph (matching the CLI), regardless of
    the serving workflow mode. Raises on an empty corpus or an invalid
    golden file; the job manager records that as the job's error.
    """
    from eval.run_eval_with_deepeval import (
        build_metrics,
        build_workflow_ask,
        evaluate_questions,
        load_questions,
        save_report,
        summarize,
    )

    items = load_questions(golden_path)
    ask = build_workflow_ask(settings)
    started = datetime.now(UTC).isoformat()
    results = evaluate_questions(
        items, ask,
        metric_factory=lambda: build_metrics(judge_model),
        progress=progress,
    )
    report = {
        "schema_version": 2,
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "golden_file": golden_path.name,
        "workflow": "crag",
        "workflow_model": settings.llm_model.removeprefix("openai/"),
        "workflow_temperature": None,
        "judge_model": judge_model,
        "mean_policy": "arithmetic mean of successful measurements; failures excluded",
        "summary": summarize(results),
        "by_question": results,
    }
    return report, save_report(report, RESULTS_DIR)


@dataclass
class EvalJob:
    id: str
    golden_file: str
    judge_model: str
    status: str = "running"  # running | completed | failed
    progress_done: int = 0
    progress_total: int = 0
    current_question: str | None = None
    summary: dict | None = None
    report: dict | None = field(default=None, repr=False)
    report_path: str | None = None
    error: str | None = None
    started_at: str = ""
    finished_at: str | None = None

    def public_dict(self) -> dict:
        """Job status for the polling UI (report body served separately)."""
        return {
            "job_id": self.id,
            "status": self.status,
            "golden_file": self.golden_file,
            "judge_model": self.judge_model,
            "progress": {
                "done": self.progress_done,
                "total": self.progress_total,
                "current_question": self.current_question,
            },
            "summary": self.summary,
            "report_path": self.report_path,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class EvalJobManager:
    """Runs at most one evaluation at a time, in a daemon thread."""

    def __init__(self, settings: Settings, runner=None) -> None:  # type: ignore[no-untyped-def]
        self.settings = settings
        self.runner = runner or run_evaluation
        self._lock = threading.Lock()
        self._jobs: dict[str, EvalJob] = {}
        self._running_id: str | None = None

    def start(self, golden_path: Path, judge_model: str) -> EvalJob:
        """Start a job, or raise RuntimeError when one is already running."""
        with self._lock:
            if self._running_id is not None:
                raise RuntimeError("an evaluation is already running")
            job = EvalJob(
                id=uuid.uuid4().hex[:12],
                golden_file=golden_path.name,
                judge_model=judge_model,
                started_at=datetime.now(UTC).isoformat(),
            )
            self._jobs[job.id] = job
            self._running_id = job.id
        thread = threading.Thread(
            target=self._run, args=(job, golden_path), daemon=True
        )
        thread.start()
        log_event(logger, "eval_job_started", job_id=job.id,
                  golden_file=job.golden_file, judge_model=judge_model)
        return job

    def get(self, job_id: str) -> EvalJob | None:
        return self._jobs.get(job_id)

    def _run(self, job: EvalJob, golden_path: Path) -> None:
        def progress(done: int, total: int, question_id: str) -> None:
            job.progress_done = done
            job.progress_total = total
            job.current_question = question_id

        try:
            report, path = self.runner(
                self.settings, golden_path, job.judge_model, progress
            )
            job.report = report
            job.summary = report.get("summary")
            job.report_path = str(path)
            job.progress_done = job.progress_total
            job.current_question = None
            job.status = "completed"
            log_event(logger, "eval_job_completed", job_id=job.id,
                      report_path=str(path))
        except Exception as exc:  # noqa: BLE001 -- job records its failure
            job.status = "failed"
            job.error = str(exc)
            logger.warning(f"eval job {job.id} failed: {exc}")
        finally:
            job.finished_at = datetime.now(UTC).isoformat()
            with self._lock:
                if self._running_id == job.id:
                    self._running_id = None
