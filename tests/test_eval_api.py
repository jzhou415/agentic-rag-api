"""Tests for the /eval endpoints, job manager, and golden-file safety.

The evaluation runner is faked: no DeepEval, no LLM calls, no quota.
"""

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.evaluation import resolve_golden_file
from eval.run_eval_with_deepeval import load_questions

KEY = {"X-API-Key": "test-key"}


def _fake_report():
    return {
        "golden_file": "golden_generated.yaml",
        "judge_model": "gpt-6-luna",
        "workflow_model": "gpt-6-luna",
        "summary": {
            "run_status": "completed",
            "question_count": 2,
            "metrics": {
                "answer_relevancy": {"mean": 0.9, "scored_count": 2,
                                     "passed_count": 2, "error_count": 0,
                                     "skipped_count": 0},
            },
        },
        "by_question": [],
    }


def _client(runner, **settings_overrides):
    settings = Settings(api_keys={"test-key"}, workflow_mode="crag",
                        **settings_overrides)
    return TestClient(create_app(settings, eval_runner=runner))


def _wait_done(client, job_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/eval/jobs/{job_id}", headers=KEY).json()
        if body["status"] != "running":
            return body
        time.sleep(0.02)
    raise AssertionError("eval job did not finish")


# --- golden file safety -------------------------------------------------------


def test_resolve_golden_file_rejects_paths():
    for bad in ("../.env", "eval/golden_generated.yaml", "/etc/passwd.yaml",
                "..\\golden.yaml", "golden.txt", ""):
        with pytest.raises((ValueError, FileNotFoundError)):
            resolve_golden_file(bad)


def test_resolve_golden_file_accepts_bare_name():
    path = resolve_golden_file("golden_generated.yaml")
    assert path.name == "golden_generated.yaml"
    assert path.is_file()


def test_load_questions_accepts_expected_answer_alias(tmp_path):
    golden = tmp_path / "g.yaml"
    golden.write_text(
        "- question-id: q01\n  question: Hi?\n  expected-answer: Hello.\n",
        encoding="utf-8",
    )
    items = load_questions(golden)
    assert items[0]["id"] == "q01"
    assert items[0]["expected_output"] == "Hello."


# --- endpoints ------------------------------------------------------------------


def test_golden_files_listed_with_counts():
    client = _client(runner=lambda *a: (_fake_report(), Path("x.json")))
    resp = client.get("/eval/golden-files", headers=KEY)
    assert resp.status_code == 200
    files = {f["name"]: f for f in resp.json()["files"]}
    assert files["golden_generated.yaml"]["question_count"] == 10


def test_eval_endpoints_require_auth():
    client = _client(runner=lambda *a: (_fake_report(), Path("x.json")))
    assert client.get("/eval/golden-files").status_code == 401
    assert client.post("/eval/run",
                       json={"golden_file": "golden_generated.yaml"}
                       ).status_code == 401


def test_run_job_lifecycle_and_report(tmp_path):
    report_path = tmp_path / "deepeval-test.json"
    report_path.write_text("{}", encoding="utf-8")

    def runner(settings, golden_path, judge_model, progress):
        progress(0, 2, "q01")
        progress(1, 2, "q02")
        return _fake_report(), report_path

    client = _client(runner)
    resp = client.post("/eval/run",
                       json={"golden_file": "golden_generated.yaml"}, headers=KEY)
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    body = _wait_done(client, job_id)
    assert body["status"] == "completed"
    assert body["summary"]["run_status"] == "completed"
    assert body["report_path"] == str(report_path)

    report = client.get(f"/eval/jobs/{job_id}/report", headers=KEY)
    assert report.status_code == 200
    assert report.json()["golden_file"] == "golden_generated.yaml"

    download = client.get(f"/eval/jobs/{job_id}/report?download=true",
                          headers=KEY)
    assert download.status_code == 200
    assert "attachment" in download.headers["content-disposition"]


def test_second_run_while_running_conflicts():
    release = threading.Event()

    def runner(settings, golden_path, judge_model, progress):
        release.wait(timeout=5)
        return _fake_report(), Path("x.json")

    client = _client(runner)
    first = client.post("/eval/run",
                        json={"golden_file": "golden_generated.yaml"}, headers=KEY)
    assert first.status_code == 202
    second = client.post("/eval/run",
                         json={"golden_file": "golden_generated.yaml"}, headers=KEY)
    assert second.status_code == 409
    release.set()
    _wait_done(client, first.json()["job_id"])


def test_failed_job_records_error():
    def runner(settings, golden_path, judge_model, progress):
        raise ValueError("corpus is empty; run python ingest.py")

    client = _client(runner)
    resp = client.post("/eval/run",
                       json={"golden_file": "golden_generated.yaml"}, headers=KEY)
    body = _wait_done(client, resp.json()["job_id"])
    assert body["status"] == "failed"
    assert "corpus is empty" in body["error"]


def test_run_rejects_traversal_and_unknown_file():
    client = _client(runner=lambda *a: (_fake_report(), Path("x.json")))
    assert client.post("/eval/run", json={"golden_file": "../.env"},
                       headers=KEY).status_code == 400
    assert client.post("/eval/run", json={"golden_file": "nope.yaml"},
                       headers=KEY).status_code == 404


def test_run_allowed_in_public_demo_mode():
    # Query and evaluation are public in demo mode; only ingestion
    # forces an API key.
    client = _client(runner=lambda *a: (_fake_report(), Path("x.json")),
                     auth_enabled=False)
    resp = client.post("/eval/run", json={"golden_file": "golden_generated.yaml"})
    assert resp.status_code == 202


def test_eval_page_served():
    client = _client(runner=lambda *a: (_fake_report(), Path("x.json")))
    resp = client.get("/eval")
    assert resp.status_code == 200
    assert "Run evaluation" in resp.text
