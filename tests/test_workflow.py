"""Tests for the LangGraph CRAG workflow, evidence grader, and relevance gate.

Everything runs on fakes: a scripted LLM (structured verdicts + text), a
preset retriever, and a preset Tavily client. No network, no API keys.
"""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.grader import GradeVerdict, grade_evidence
from agentic_rag.retrieval import RetrievedChunk, Retriever
from agentic_rag.workflow import _build_llm, build_workflow, run_workflow


class FakeLLM:
    """Scripted chat model.

    grade_queue: verdicts returned in order for GradeVerdict calls.
    route: verdict for the router classifier.
    Text calls are dispatched on the system prompt: rewrite / generate /
    direct.
    """

    def __init__(self, grade_queue=None, route="kb"):
        self.grade_queue = list(grade_queue or [])
        self.route = route
        self.structured_calls = 0
        self.text_calls = []

    def with_structured_output(self, schema):
        outer = self

        class _Runnable:
            def invoke(self, messages):
                outer.structured_calls += 1
                if schema is GradeVerdict:
                    verdict = outer.grade_queue.pop(0)
                    return GradeVerdict(
                        verdict=verdict, reason=f"scripted {verdict}", relied_on=["[1]"]
                    )
                return schema(route=outer.route, reason="scripted route")

        return _Runnable()

    def invoke(self, messages):
        system = messages[0].content
        self.text_calls.append(system)
        if "rewrite search queries" in system:
            return SimpleNamespace(content="rewritten specific query")
        if "grounded strictly" in system:
            return SimpleNamespace(
                content="The capital city of China is Beijing [1], a major "
                "political and cultural center."
            )
        return SimpleNamespace(content="Hello! How can I help?")


class FakeRetriever:
    def __init__(self, chunks_by_query=None, default=None):
        self.chunks_by_query = chunks_by_query or {}
        self.default = default or []
        self.queries = []

    def retrieve(self, query, k=None):
        self.queries.append(query)
        return self.chunks_by_query.get(query, self.default)


class FakeTavily:
    def __init__(self, results=None):
        self.results = results or []
        self.queries = []

    def search(self, query, max_results=5):
        self.queries.append(query)
        return {"results": self.results}


def _chunk(text="Beijing is the capital of China."):
    return RetrievedChunk(
        id="notes_c00", text=text, source="corpus/notes.md", page=-1,
        score=0.03, via="both", vector_similarity=0.8, bm25_score=2.0,
    )


def _graph(llm, retriever=None, tavily=None, **settings_overrides):
    settings = Settings(workflow_mode="crag", **settings_overrides)
    return build_workflow(
        settings, retriever=retriever, llm=llm, tavily_client=tavily or FakeTavily()
    )


# --- grader ---------------------------------------------------------------


def test_workflow_llm_omits_temperature_from_real_request_payload(monkeypatch):
    # Construct the real adapter with a dummy key; inspect its payload without sending it.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-no-network")
    llm = _build_llm(Settings(llm_model="openai/gpt-6-luna"))
    assert llm is not None
    payload = llm._get_request_payload("Test question")
    assert payload["model"] == "gpt-6-luna"
    assert "temperature" not in payload


def test_grader_empty_evidence_is_weak_without_llm_call():
    llm = FakeLLM()
    verdict = grade_evidence(llm, "any question", "", source="kb")
    assert verdict.verdict == "WEAK"
    assert llm.structured_calls == 0


def test_grader_returns_llm_verdict():
    llm = FakeLLM(grade_queue=["GOOD"])
    verdict = grade_evidence(llm, "q", "[1] evidence", source="web")
    assert verdict.verdict == "GOOD"
    assert llm.structured_calls == 1


# --- workflow paths ---------------------------------------------------------


def test_greeting_routes_direct_without_retrieval():
    retriever = FakeRetriever(default=[_chunk()])
    tavily = FakeTavily()
    graph = _graph(FakeLLM(), retriever=retriever, tavily=tavily)
    result = run_workflow(graph, "hello!")
    assert result.route == "direct"
    assert result.evidence_source == "direct"
    assert retriever.queries == []
    assert tavily.queries == []


def test_kb_good_generates_from_kb_and_skips_web():
    tavily = FakeTavily()
    graph = _graph(
        FakeLLM(grade_queue=["GOOD"]),
        retriever=FakeRetriever(default=[_chunk()]),
        tavily=tavily,
    )
    result = run_workflow(graph, "what is the capital city of China")
    assert result.evidence_source == "kb"
    assert result.kb_grade == "GOOD"
    assert result.web_grade is None
    assert "Beijing" in result.answer
    assert tavily.queries == []


def test_kb_weak_falls_back_to_web():
    tavily = FakeTavily(results=[{"title": "Beijing", "url": "https://x.test", "content": "capital"}])
    graph = _graph(
        FakeLLM(grade_queue=["WEAK", "GOOD"]),
        retriever=FakeRetriever(default=[_chunk("unrelated project notes")]),
        tavily=tavily,
    )
    result = run_workflow(graph, "what is the capital city of China")
    assert result.evidence_source == "web"
    assert result.kb_grade == "WEAK"
    assert result.web_grade == "GOOD"
    assert len(tavily.queries) == 1


def test_both_weak_rewrites_and_retries_full_loop():
    retriever = FakeRetriever(
        chunks_by_query={"rewritten specific query": [_chunk()]},
        default=[_chunk("unrelated")],
    )
    graph = _graph(
        FakeLLM(grade_queue=["WEAK", "WEAK", "GOOD"]),
        retriever=retriever,
        tavily=FakeTavily(results=[{"title": "t", "url": "https://x.test", "content": "c"}]),
    )
    result = run_workflow(graph, "capital of china?")
    assert result.retries == 1
    assert result.rewritten_queries == ["rewritten specific query"]
    assert retriever.queries == ["capital of china?", "rewritten specific query"]
    assert result.evidence_source == "kb"


def test_both_weak_twice_abstains_at_retry_bound():
    graph = _graph(
        FakeLLM(grade_queue=["WEAK", "WEAK", "WEAK", "WEAK"]),
        retriever=FakeRetriever(default=[_chunk("unrelated")]),
        tavily=FakeTavily(results=[{"title": "t", "url": "https://x.test", "content": "c"}]),
    )
    result = run_workflow(graph, "obscure question")
    assert result.evidence_source == "none"
    assert result.retries == 1  # default max: one rewrite, two attempts
    assert "won't guess" in result.answer


def test_zero_max_retries_abstains_without_rewrite():
    llm = FakeLLM(grade_queue=["WEAK", "WEAK"])
    graph = _graph(
        llm,
        retriever=FakeRetriever(default=[_chunk("unrelated")]),
        tavily=FakeTavily(results=[{"title": "t", "url": "https://x.test", "content": "c"}]),
        workflow_max_retries=0,
    )
    result = run_workflow(graph, "obscure question")
    assert result.evidence_source == "none"
    assert result.retries == 0
    assert not any("rewrite" in call for call in llm.text_calls)


def test_empty_corpus_grades_weak_without_grader_call():
    llm = FakeLLM(grade_queue=["GOOD"])  # only the web grade should consume this
    graph = _graph(
        llm,
        retriever=FakeRetriever(default=[]),
        tavily=FakeTavily(results=[{"title": "t", "url": "https://x.test", "content": "c"}]),
    )
    result = run_workflow(graph, "what is the capital city of China")
    assert result.kb_grade == "WEAK"
    assert result.evidence_source == "web"


# --- relevance gate -----------------------------------------------------------


class _FakeStore:
    def __init__(self, hits):
        self.hits = hits

    def count(self):
        return len(self.hits)

    def query_vector(self, embedding, n_results=5):
        return self.hits[:n_results]

    def all_chunks(self):
        return [
            {"id": h["id"], "text": h["text"], "source": h["source"], "page": h["page"]}
            for h in self.hits
        ]


def _retriever_with_hits(hits, **overrides):
    settings = Settings(retrieval_use_bm25=False, **overrides)
    retriever = Retriever(settings, store=_FakeStore(hits))
    retriever.embedder.embed_query = lambda text: [0.0]  # type: ignore[method-assign]
    return retriever


_HITS = [
    {"id": "a_c00", "text": "relevant", "source": "a.md", "page": -1, "distance": 0.2},
    {"id": "b_c00", "text": "irrelevant", "source": "b.md", "page": -1, "distance": 0.9},
]


def test_gate_disabled_by_default_keeps_all_chunks():
    chunks = _retriever_with_hits(_HITS).retrieve("q")
    assert [c.id for c in chunks] == ["a_c00", "b_c00"]
    assert chunks[0].vector_similarity == 0.8


def test_gate_drops_below_similarity_floor():
    retriever = _retriever_with_hits(_HITS, retrieval_min_similarity=0.5)
    chunks = retriever.retrieve("q")
    assert [c.id for c in chunks] == ["a_c00"]


# --- API wiring -----------------------------------------------------------------


def test_api_crag_mode_returns_meta_and_skips_citation_check_on_direct():
    settings = Settings(api_keys={"test-key"}, workflow_mode="crag")
    app = create_app(settings)
    app.state.workflow = _graph(FakeLLM(), retriever=FakeRetriever())
    client = TestClient(app)
    resp = client.post(
        "/predict", json={"query": "hello"}, headers={"X-API-Key": "test-key"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["meta"]["mode"] == "crag"
    assert body["meta"]["route"] == "direct"
    assert body["meta"]["evidence_source"] == "direct"
    assert body["guardrails"]["output_issues"] == []


# --- node events and sources (Step 1 observability) ---------------------------


def test_events_and_kb_sources_on_good_path():
    llm = FakeLLM(grade_queue=["GOOD"])
    retriever = FakeRetriever(default=[_chunk()])
    result = run_workflow(_graph(llm, retriever=retriever), "capital of China?")
    assert [e.node for e in result.events] == [
        "route_question", "retrieve_kb", "grade_kb", "generate_kb",
    ]
    assert all(e.ms >= 0 for e in result.events)
    grade = result.events[2]
    assert grade.verdict == "GOOD"
    assert "[1]" in grade.detail  # relied-on markers surfaced
    assert [(s.marker, s.title) for s in result.sources] == [
        ("[1]", "corpus/notes.md")
    ]


def test_events_and_web_sources_on_fallback_path():
    llm = FakeLLM(grade_queue=["WEAK", "GOOD"])
    tavily = FakeTavily(results=[
        {"title": "Beijing", "url": "https://example.com/beijing",
         "content": "Beijing is the capital."},
    ])
    result = run_workflow(
        _graph(llm, retriever=FakeRetriever(default=[_chunk()]), tavily=tavily),
        "capital of China?",
    )
    assert [e.node for e in result.events] == [
        "route_question", "retrieve_kb", "grade_kb",
        "web_search", "grade_web", "generate_web",
    ]
    assert result.sources[0].url == "https://example.com/beijing"
    assert result.sources[0].title == "Beijing"


def test_abstain_events_show_rewrite_and_no_sources():
    llm = FakeLLM(grade_queue=["WEAK", "WEAK", "WEAK", "WEAK"])
    result = run_workflow(
        _graph(llm, retriever=FakeRetriever()), "capital of China?"
    )
    nodes = [e.node for e in result.events]
    assert "rewrite_query" in nodes
    assert nodes[-1] == "abstain"
    rewrite = result.events[nodes.index("rewrite_query")]
    assert "rewritten specific query" in rewrite.detail
    assert result.sources == []


def test_api_meta_carries_events_and_sources():
    settings = Settings(api_keys={"test-key"}, workflow_mode="crag")
    app = create_app(settings)
    app.state.workflow = _graph(
        FakeLLM(grade_queue=["GOOD"]),
        retriever=FakeRetriever(default=[_chunk()]),
    )
    client = TestClient(app)
    resp = client.post(
        "/predict", json={"query": "capital of China?"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 200
    meta = resp.json()["meta"]
    assert [e["node"] for e in meta["events"]] == [
        "route_question", "retrieve_kb", "grade_kb", "generate_kb",
    ]
    assert meta["sources"] == [
        {"marker": "[1]", "title": "corpus/notes.md", "url": None, "page": None}
    ]
