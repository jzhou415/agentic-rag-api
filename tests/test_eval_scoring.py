"""Unit tests for eval aggregation (pure math, no judge calls)."""

from eval.judge import QuestionResult, aggregate


def _result(fid: str, supported: list[bool], relevance: float) -> QuestionResult:
    return QuestionResult(
        id=fid, question="q", answer="a",
        supported=supported, expected_count=len(supported), relevance=relevance,
    )


def test_aggregate_all_pass():
    results = [_result("q1", [True, True], 0.9), _result("q2", [True, False], 0.8)]
    summary = aggregate(results)
    assert summary["n"] == 2
    assert summary["mean_faithfulness"] == 0.75  # (1.0 + 0.5) / 2
    assert summary["mean_relevance"] == 0.85
    assert summary["pass_rate"] == 0.5  # only q1 clears the 0.7 threshold
    assert summary["errors"] == 0


def test_aggregate_empty():
    assert aggregate([])["n"] == 0


def test_aggregate_counts_errors():
    ok = _result("q1", [True, True], 1.0)
    bad = QuestionResult(id="q2", question="q", answer="", expected_count=2,
                         error="judge failed")
    summary = aggregate([ok, bad])
    assert summary["errors"] == 1
    assert summary["pass_rate"] == 0.5


def test_faithfulness_property():
    assert _result("q1", [True, False, False], 0.0).faithfulness == 1 / 3
