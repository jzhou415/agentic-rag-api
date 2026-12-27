"""DeepEval runner tests use fake judges and workflow responses; no paid calls."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from eval import run_eval_with_deepeval as runner


def items():
    return [
        {"id": "q1", "question": "Question 1?", "expected_output": "Fact 1",
         "context": ["Reference context"]},
        {"id": "q2", "question": "Question 2?", "expected_output": "Fact 2"},
    ]


def metric(score=0.8, error=None):
    def measure(case):
        if error:
            raise RuntimeError(error)
    return SimpleNamespace(score=score, reason="Judge reason", threshold=0.7,
                           measure=Mock(side_effect=measure),
                           is_successful=lambda: score >= 0.7)


def metrics(score=0.8):
    return {name: metric(score) for name in runner.METRIC_NAMES}


def ask(question):
    return {"actual_output": "Generated answer", "retrieval_context": ["Actual evidence"],
            "evidence_source": "kb"}


def test_metric_configuration(monkeypatch):
    constructors = {name: Mock() for name in (
        "AnswerRelevancyMetric", "ContextualRelevancyMetric", "FaithfulnessMetric", "GEval",
    )}
    params = SimpleNamespace(ACTUAL_OUTPUT="actual", EXPECTED_OUTPUT="expected")
    monkeypatch.setitem(sys.modules, "deepeval", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "deepeval.metrics", SimpleNamespace(**constructors))
    monkeypatch.setitem(sys.modules, "deepeval.test_case", SimpleNamespace(SingleTurnParams=params))
    runner.build_metrics("judge-model")
    for name in ("AnswerRelevancyMetric", "ContextualRelevancyMetric", "FaithfulnessMetric"):
        constructors[name].assert_called_once_with(threshold=0.7, model="judge-model")
    correctness = constructors["GEval"].call_args.kwargs
    assert correctness["name"] == "Correctness"
    assert correctness["evaluation_params"] == ["actual", "expected"]
    assert "factually correct" in correctness["criteria"]
    assert "threshold" not in correctness  # Preserve GEval's default as requested.


def test_every_question_and_metric_scored_with_runtime_evidence():
    factory = Mock(side_effect=[metrics(0.6), metrics(1.0)])
    cases = Mock(side_effect=lambda **kw: SimpleNamespace(**kw))
    results = runner.evaluate_questions(items(), ask, factory, cases)
    assert factory.call_count == 2
    assert cases.call_args_list[0].kwargs["context"] == ["Reference context"]
    assert cases.call_args_list[0].kwargs["retrieval_context"] == ["Actual evidence"]
    assert cases.call_args_list[0].kwargs["actual_output"] == "Generated answer"
    assert cases.call_args_list[0].kwargs["expected_output"] == "Fact 1"
    summary = runner.summarize(results)
    for entry in summary["metrics"].values():
        assert entry == {"mean": 0.8, "scored_count": 2, "error_count": 0,
                         "skipped_count": 0, "passed_count": 1}


def test_metric_failure_does_not_stop_other_measurements():
    first = metrics()
    first["correctness"] = metric(error="judge failed")
    factory = Mock(side_effect=[first, metrics(0.4)])
    results = runner.evaluate_questions(items(), ask, factory, SimpleNamespace)
    summary = runner.summarize(results)
    assert results[0]["metrics"]["correctness"]["error"] == "judge failed"
    assert summary["metrics"]["correctness"] == {
        "mean": 0.4, "scored_count": 1, "error_count": 1,
        "skipped_count": 0, "passed_count": 0,
    }
    assert summary["metrics"]["faithfulness"]["scored_count"] == 2


def test_request_failure_continues_and_records_missing_scores():
    ask_mock = Mock(side_effect=[RuntimeError("workflow failed"), ask("q")])
    results = runner.evaluate_questions(items(), ask_mock, metrics, SimpleNamespace)
    summary = runner.summarize(results)
    assert results[0]["error"] == "workflow failed"
    assert summary["question_errors"] == 1
    assert summary["metrics"]["answer_relevancy"]["scored_count"] == 1
    assert summary["metrics"]["answer_relevancy"]["error_count"] == 0
    assert summary["metrics"]["answer_relevancy"]["skipped_count"] == 1
    assert summary["workflow_errors"] == 1


def test_missing_evidence_does_not_substitute_golden_context():
    response = {"actual_output": "Answer", "retrieval_context": []}
    judged = metrics()
    results = runner.evaluate_questions(items()[:1], lambda q: response,
                                        lambda: judged, SimpleNamespace)
    for name in runner.CONTEXT_METRICS:
        assert results[0]["metrics"][name]["score"] is None
        assert results[0]["metrics"][name]["status"] == "skipped"
        assert results[0]["metrics"][name]["skip_reason"] == "no_retrieved_evidence"
        judged[name].measure.assert_not_called()
    assert results[0]["metrics"]["correctness"]["score"] == 0.8


def test_report_saved_as_reusable_json(tmp_path):
    results = runner.evaluate_questions(items(), ask, metrics, SimpleNamespace)
    report = {"summary": runner.summarize(results), "by_question": results}
    path = runner.save_report(report, tmp_path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == report
    assert loaded["by_question"][0]["retrieval_context"] == ["Actual evidence"]


def test_main_loops_yaml_and_saves_report(tmp_path, monkeypatch):
    golden = tmp_path / "golden.yaml"
    golden.write_text(yaml.safe_dump(items()), encoding="utf-8")
    monkeypatch.setattr(runner, "build_workflow_ask", lambda settings: ask)
    monkeypatch.setattr(runner.Settings, "from_env",
                        lambda: runner.Settings(llm_model="openai/workflow-model"))
    monkeypatch.setattr(runner, "build_metrics", lambda model: metrics())
    monkeypatch.setitem(sys.modules, "deepeval", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "deepeval.test_case", SimpleNamespace(LLMTestCase=SimpleNamespace))
    assert runner.main(["--golden", str(golden), "--out-dir", str(tmp_path / "results")]) == 0
    reports = list((tmp_path / "results").glob("deepeval-*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["summary"]["question_count"] == 2
    assert report["schema_version"] == 2
    assert report["workflow_model"] == "workflow-model"
    assert report["judge_model"] == "gpt-6-luna"
    assert report["workflow_temperature"] is None
    assert all(entry["mean"] == 0.8 for entry in report["summary"]["metrics"].values())


@pytest.mark.parametrize("raw", [[], {}, [{"question": "q"}]])
def test_invalid_golden_file_rejected(tmp_path, raw):
    path = tmp_path / "golden.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        runner.load_questions(path)


class FakeAPIError(Exception):
    def __init__(self, status_code, code):
        super().__init__(f"API error {status_code}: {code}")
        self.status_code = status_code
        self.body = {"error": {"code": code}}


@pytest.mark.parametrize("error", [
    FakeAPIError(400, "unsupported_value"),
    FakeAPIError(400, "unsupported_parameter"),
    FakeAPIError(401, "invalid_api_key"),
    FakeAPIError(403, "insufficient_permissions"),
    FakeAPIError(404, "model_not_found"),
    RuntimeError("Unsupported value: 'temperature'. Only the default (1) value is supported."),
])
def test_configuration_error_stops_workflow_and_preserves_skipped_rows(error):
    ask_mock = Mock(side_effect=error)
    factory = Mock()
    results = runner.evaluate_questions(items(), ask_mock, factory, SimpleNamespace)
    ask_mock.assert_called_once()
    factory.assert_not_called()
    assert len(results) == 2
    assert results[0]["error_stage"] == "workflow"
    assert results[0]["fatal_error"] is True
    assert results[1]["status"] == "skipped"
    summary = runner.summarize(results)
    assert summary["run_status"] == "aborted"
    assert summary["attempted_count"] == 1
    assert summary["workflow_errors"] == 1
    assert summary["question_skipped"] == 1
    for entry in summary["metrics"].values():
        assert entry["mean"] is None
        assert entry["error_count"] == 0
        assert entry["skipped_count"] == 2


@pytest.mark.parametrize("error", [
    FakeAPIError(429, "rate_limit_exceeded"), FakeAPIError(500, "server_error"),
    TimeoutError("timed out"),
])
def test_transient_failure_continues_to_next_question(error):
    ask_mock = Mock(side_effect=[error, ask("q")])
    results = runner.evaluate_questions(items(), ask_mock, metrics, SimpleNamespace)
    assert ask_mock.call_count == 2
    assert results[1]["metrics"]["correctness"]["status"] == "scored"
    assert runner.summarize(results)["run_status"] == "incomplete"


def test_wrapped_configuration_error_recognized():
    wrapped = RuntimeError("workflow request failed")
    wrapped.__cause__ = FakeAPIError(400, "unsupported_value")
    assert runner.is_configuration_error(wrapped)


def test_judge_configuration_error_stops_remaining_metrics_and_questions():
    judged = metrics()
    judged["answer_relevancy"].measure.side_effect = FakeAPIError(400, "unsupported_parameter")
    ask_mock = Mock(side_effect=ask)
    results = runner.evaluate_questions(items(), ask_mock, lambda: judged, SimpleNamespace)
    ask_mock.assert_called_once()
    judged["correctness"].measure.assert_not_called()
    summary = runner.summarize(results)
    assert summary["run_status"] == "aborted"
    assert summary["workflow_errors"] == 0
    assert summary["metrics"]["answer_relevancy"]["error_count"] == 1
    assert summary["metrics"]["answer_relevancy"]["skipped_count"] == 1
    assert summary["metrics"]["correctness"]["skipped_count"] == 2


def test_aborted_run_still_saves_report(tmp_path, monkeypatch):
    golden = tmp_path / "golden.yaml"
    golden.write_text(yaml.safe_dump(items()), encoding="utf-8")
    ask_mock = Mock(side_effect=FakeAPIError(400, "unsupported_value"))
    monkeypatch.setattr(runner, "build_workflow_ask", lambda settings: ask_mock)
    monkeypatch.setitem(sys.modules, "deepeval", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "deepeval.test_case", SimpleNamespace(LLMTestCase=SimpleNamespace))
    assert runner.main(["--golden", str(golden), "--out-dir", str(tmp_path / "results")]) == 1
    report_path, = (tmp_path / "results").glob("deepeval-*.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["run_status"] == "aborted"
    assert len(report["by_question"]) == 2
    ask_mock.assert_called_once()


def test_model_help_matches_default_and_separates_workflow(capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "default: gpt-6-luna" in help_text
    assert "CREW_LLM_MODEL" in help_text
