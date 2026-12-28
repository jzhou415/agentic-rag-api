"""Tests for the FastAPI app (create_app): health, docs, auth, validation,
and the /predict contract — using Starlette's TestClient, no server needed.

The crew is stubbed: the app is built, then app.state.crew is replaced with
a fake before requests are made, so no LLM call happens. (Without a
TestClient context manager the lifespan does not run, so the real crew is
never built in these tests. The lifespan test stubs its dependency builders.)
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings


class _FakeResult:
    raw = (
        "This project is an agentic RAG API [1]. It answers questions from "
        "its own documents first, then searches the web when the corpus "
        "has nothing relevant."
    )


class _FakeCrew:
    def kickoff(self, inputs):  # type: ignore[no-untyped-def]
        assert inputs == {"query": "What is this project?"}
        return _FakeResult()


def _make_client(**overrides) -> TestClient:
    # These tests install a fake crew, so select the matching execution mode.
    overrides.setdefault("workflow_mode", "crew")
    settings = Settings(
        api_keys={"test-key"},
        auth_enabled=True,
        **overrides,
    )
    app = create_app(settings)
    app.state.crew = _FakeCrew()
    return TestClient(app)


def test_health_is_public() -> None:
    client = _make_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_docs_are_public() -> None:
    client = _make_client()
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_predict_requires_key() -> None:
    client = _make_client()
    assert client.post("/predict", json={"query": "What is this project?"}).status_code == 401
    assert (
        client.post(
            "/predict",
            json={"query": "What is this project?"},
            headers={"X-API-Key": "wrong-key"},
        ).status_code
        == 401
    )


def test_predict_rejects_missing_query() -> None:
    client = _make_client()
    resp = client.post("/predict", json={}, headers={"X-API-Key": "test-key"})
    assert resp.status_code == 422


def test_predict_rejects_empty_query() -> None:
    client = _make_client()
    resp = client.post("/predict", json={"query": "   "}, headers={"X-API-Key": "test-key"})
    assert resp.status_code == 422


def test_predict_rejects_non_string_query() -> None:
    client = _make_client()
    resp = client.post("/predict", json={"query": 123}, headers={"X-API-Key": "test-key"})
    assert resp.status_code == 422


def test_predict_returns_answer_and_guardrails() -> None:
    client = _make_client()
    resp = client.post(
        "/predict",
        json={"query": "What is this project?"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["output"].startswith("This project is an agentic RAG API")
    assert body["guardrails"]["input_issues"] == []
    assert body["guardrails"]["output_issues"] == []
    assert body["guardrails"]["enforced"] is False
    assert body["meta"]["mode"] == "crew"


def test_predict_blocks_long_query_when_enforced() -> None:
    client = _make_client(guardrails_enforce=True, max_query_chars=10)
    resp = client.post(
        "/predict",
        json={"query": "this query is far too long"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 400
    assert "guardrail" in resp.json()["detail"]


def test_predict_warns_but_serves_long_query_when_not_enforced() -> None:
    client = _make_client(guardrails_enforce=False, max_query_chars=10)
    resp = client.post(
        "/predict",
        json={"query": "What is this project?"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 200
    assert resp.json()["guardrails"]["input_issues"]


def test_lifespan_builds_crew(monkeypatch) -> None:
    retriever = SimpleNamespace(count=1)
    fake_crew = _FakeCrew()
    build_crew = Mock(return_value=fake_crew)
    monkeypatch.setattr("agentic_rag.api.Retriever", Mock(return_value=retriever))
    monkeypatch.setattr("agentic_rag.api.build_crew", build_crew)
    settings = Settings(api_keys={"test-key"}, workflow_mode="crew")
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert app.state.crew is fake_crew
        assert app.state.workflow is None
        build_crew.assert_called_once_with(settings, retriever=retriever)
