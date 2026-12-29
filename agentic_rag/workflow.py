"""CRAG workflow: LangGraph corrective-RAG graph (WORKFLOW_MODE=crag).

Replaces the CrewAI crew's LLM-directed tool choice with a code-owned
graph. The LLM still makes every judgment — routing, evidence grading,
query rewriting, generation — but *when* each judgment happens and what
each verdict triggers is decided here, in conditional edges:

    route_question ── direct ──> direct_answer ──> END
          │
          kb
          v
    retrieve_kb ──> grade_kb ── GOOD ──> generate_kb ──> END
                       │
                      WEAK
                       v
                   web_search ──> grade_web ── GOOD ──> generate_web ──> END
                                      │
                                     WEAK
                                      v
                          attempts < max_retries?
                            │                │
                           yes               no
                            v                v
                      rewrite_query       abstain ──> END
                            │
                            └──> retrieve_kb (loop)

Design decisions (sketch 2026-12-16, defaults chosen there):
- Grading is set-level (one GOOD/WEAK verdict per evidence block).
- A retry re-runs the full loop with the rewritten query, so both the
  KB and the web get the better wording.
- Max retries reached = abstain with an honest explanation, never
  generate from evidence already graded WEAK.

Dependencies (retriever, LLM, Tavily client) are injected so every node
is unit-testable with fakes. The compiled graph's `invoke` takes the
initial state dict and returns the final state; `run_workflow` wraps
that into a typed result for the API layer.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .config import Settings
from .grader import grade_evidence
from .retrieval import Retriever, format_for_prompt
from .telemetry import get_logger, log_event

logger = get_logger(__name__)

# Conservative small-talk patterns for the router's rules stage. Anything
# that does not match goes to the LLM classifier — a false "direct" here
# would skip retrieval for a real question, so the patterns stay narrow.
_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|hiya|yo|good\s+(morning|afternoon|evening)|"
    r"thanks?(\s+you)?|thank\s+you|bye|goodbye|see\s+you|"
    r"how\s+are\s+you|what'?s\s+up|nice\s+to\s+meet\s+you)"
    r"[\s!.?]*$",
    re.IGNORECASE,
)

_ABSTAIN_MESSAGE = (
    "I searched the document corpus and the web, including a rewritten "
    "version of the query, but could not find evidence strong enough to "
    "answer that reliably — so I won't guess. Try rephrasing the "
    "question, or ask about something the documents cover."
)


class WorkflowState(TypedDict, total=False):
    query: str  # original user query, never rewritten
    current_query: str  # query for this attempt (rewritten on retry)
    route: str  # "direct" | "kb"
    kb_evidence: str  # formatted [n] block, "" when nothing retrieved
    kb_grade: str  # "GOOD" | "WEAK"
    kb_grade_reason: str
    web_evidence: str
    web_grade: str
    web_grade_reason: str
    attempts: int  # completed rewrite retries
    rewritten_queries: list[str]
    answer: str
    evidence_source: str  # "direct" | "kb" | "web" | "none"
    # Observability (Step 1): one event per node executed, in order, and
    # the named sources behind the [n] citation markers for each evidence
    # block. Returned in the API response meta so clients render measured
    # traces instead of reconstructing the path.
    events: list[dict]
    kb_sources: list[dict]
    web_sources: list[dict]


@dataclass
class NodeEvent:
    """One executed workflow node: verdict (when it judged), wall time,
    and a one-line human detail."""

    node: str
    ms: float
    verdict: str | None = None
    detail: str = ""


@dataclass
class SourceRef:
    """The document or page behind one [n] citation marker."""

    marker: str  # "[1]", "[2]", ...
    title: str  # KB document name, or web result title
    url: str | None = None  # web only
    page: int | None = None  # KB PDF page, when known


@dataclass
class WorkflowResult:
    answer: str
    route: str
    evidence_source: str
    kb_grade: str | None = None
    web_grade: str | None = None
    retries: int = 0
    rewritten_queries: list[str] = field(default_factory=list)
    events: list[NodeEvent] = field(default_factory=list)
    # Sources of the evidence block that grounded the answer (kb or web);
    # empty for direct answers and abstentions, which cite nothing.
    sources: list[SourceRef] = field(default_factory=list)


class _RouteDecision(BaseModel):
    route: Literal["direct", "kb"] = Field(
        description=(
            "'direct' for greetings, small talk, or questions needing no "
            "documents or current information; 'kb' for anything the "
            "document corpus or web should answer"
        )
    )
    reason: str = Field(description="One sentence explaining the route")


def _llm_text(llm, system: str, user: str) -> str:  # type: ignore[no-untyped-def]
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    content = getattr(response, "content", response)
    return str(content).strip()


def _build_llm(settings: Settings):  # type: ignore[no-untyped-def]
    """ChatOpenAI for the workflow nodes; None when unusable (no key).

    Returning None instead of raising keeps server startup identical to
    crew mode: the server boots, and the failure surfaces per-request
    with a clear message.
    """
    try:
        from langchain_openai import ChatOpenAI

        model = settings.llm_model.removeprefix("openai/")
        # Some models accept only their default temperature. Leave sampling
        # unset rather than sending a value that can invalidate every request.
        return ChatOpenAI(model=model)
    except Exception as exc:  # noqa: BLE001 -- degrade, surface at request time
        logger.warning(f"workflow LLM unavailable: {exc}")
        return None


def _build_tavily_client(settings: Settings):  # type: ignore[no-untyped-def]
    if not settings.tavily_api_key:
        return None
    try:
        from tavily import TavilyClient

        return TavilyClient(api_key=settings.tavily_api_key)
    except Exception as exc:  # noqa: BLE001 -- web step degrades to no results
        logger.warning(f"Tavily client unavailable: {exc}")
        return None


def _format_web_results(results: list[dict]) -> str:
    lines = []
    for i, item in enumerate(results, start=1):
        title = item.get("title", "").strip()
        url = item.get("url", "").strip()
        content = item.get("content", "").strip()
        header = f"[{i}] {title} ({url})" if title else f"[{i}] {url}"
        lines.append(f"{header}:\n{content}")
    return "\n\n".join(lines)


def build_workflow(settings: Settings, retriever: Retriever | None = None, llm=None, tavily_client=None):  # type: ignore[no-untyped-def]
    """Compile the CRAG graph with injected dependencies."""
    if llm is None:
        llm = _build_llm(settings)
    if tavily_client is None:
        tavily_client = _build_tavily_client(settings)
    max_retries = settings.workflow_max_retries

    def require_llm():  # type: ignore[no-untyped-def]
        if llm is None:
            raise RuntimeError(
                "workflow LLM unavailable — set OPENAI_API_KEY for WORKFLOW_MODE=crag"
            )
        return llm

    def _record(
        state: WorkflowState,
        node: str,
        started: float,
        verdict: str | None = None,
        detail: str = "",
    ) -> list[dict]:
        """Append one measured node event to the run's event list."""
        event = {
            "node": node,
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "verdict": verdict,
            "detail": detail,
        }
        return [*state.get("events", []), event]

    # --- nodes -----------------------------------------------------------

    def route_question(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        query = state["query"]
        if _GREETING_RE.match(query):
            log_event(logger, "workflow_route", route="direct", via="rules")
            return {
                "route": "direct",
                "current_query": query,
                "attempts": 0,
                "events": _record(
                    state, "route_question", started,
                    verdict="DIRECT",
                    detail="Greeting / small talk matched by rules — no retrieval.",
                ),
            }
        decision = require_llm().with_structured_output(_RouteDecision).invoke(
            [
                SystemMessage(
                    content=(
                        "You route questions for a document question-answering "
                        "system. Greetings and small talk go 'direct'. "
                        "Everything else — anything the documents or the web "
                        "might answer — goes 'kb'."
                    )
                ),
                HumanMessage(content=f"Question: {query}"),
            ]
        )
        log_event(logger, "workflow_route", route=decision.route, via="llm")
        return {
            "route": decision.route,
            "current_query": query,
            "attempts": 0,
            "events": _record(
                state, "route_question", started,
                verdict=decision.route.upper(),
                detail=f"LLM classifier: {decision.reason}",
            ),
        }

    def direct_answer(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        answer = _llm_text(
            require_llm(),
            "You are a helpful assistant. Answer briefly and warmly.",
            state["query"],
        )
        return {
            "answer": answer,
            "evidence_source": "direct",
            "events": _record(
                state, "direct_answer", started, detail="No sources needed."
            ),
        }

    def retrieve_kb(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        if retriever is None:
            log_event(logger, "workflow_retrieve", chunks=0, corpus=False)
            return {
                "kb_evidence": "",
                "kb_sources": [],
                "events": _record(
                    state, "retrieve_kb", started,
                    detail="No corpus loaded — 0 passages.",
                ),
            }
        chunks = retriever.retrieve(state["current_query"])
        best = max((c.vector_similarity or 0.0 for c in chunks), default=None)
        log_event(
            logger,
            "workflow_retrieve",
            chunks=len(chunks),
            best_similarity=best,
            attempt=state.get("attempts", 0),
        )
        detail = f"{len(chunks)} passage(s) retrieved, hybrid BM25 + vector."
        if best:
            detail += f" Best similarity {best:.2f}."
        return {
            "kb_evidence": format_for_prompt(chunks) if chunks else "",
            "kb_sources": [
                {
                    "marker": f"[{i}]",
                    "title": chunk.source,
                    "url": None,
                    "page": chunk.page if chunk.page and chunk.page > 0 else None,
                }
                for i, chunk in enumerate(chunks, start=1)
            ],
            "events": _record(state, "retrieve_kb", started, detail=detail),
        }

    def grade_kb(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        verdict = grade_evidence(
            require_llm(), state["query"], state.get("kb_evidence", ""), source="kb"
        )
        detail = verdict.reason
        if verdict.relied_on:
            detail += f" Relied on {' '.join(verdict.relied_on)}."
        return {
            "kb_grade": verdict.verdict,
            "kb_grade_reason": verdict.reason,
            "events": _record(
                state, "grade_kb", started,
                verdict=verdict.verdict, detail=detail,
            ),
        }

    def web_search(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        if tavily_client is None:
            log_event(logger, "workflow_web_search", results=0, client=False)
            return {
                "web_evidence": "",
                "web_sources": [],
                "events": _record(
                    state, "web_search", started,
                    detail="No Tavily client configured — 0 results.",
                ),
            }
        try:
            response = tavily_client.search(state["current_query"], max_results=5)
            results = response.get("results", []) if isinstance(response, dict) else []
        except Exception as exc:  # noqa: BLE001 -- web failure grades WEAK, loop decides
            logger.warning(f"Tavily search failed: {exc}")
            results = []
        log_event(logger, "workflow_web_search", results=len(results))
        return {
            "web_evidence": _format_web_results(results) if results else "",
            "web_sources": [
                {
                    "marker": f"[{i}]",
                    "title": (item.get("title") or item.get("url") or "").strip(),
                    "url": (item.get("url") or "").strip() or None,
                    "page": None,
                }
                for i, item in enumerate(results, start=1)
            ],
            "events": _record(
                state, "web_search", started,
                detail=f"Tavily returned {len(results)} result(s).",
            ),
        }

    def grade_web(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        verdict = grade_evidence(
            require_llm(), state["query"], state.get("web_evidence", ""), source="web"
        )
        detail = verdict.reason
        if verdict.relied_on:
            detail += f" Relied on {' '.join(verdict.relied_on)}."
        return {
            "web_grade": verdict.verdict,
            "web_grade_reason": verdict.reason,
            "events": _record(
                state, "grade_web", started,
                verdict=verdict.verdict, detail=detail,
            ),
        }

    def _generate(state: WorkflowState, evidence: str, source: str) -> WorkflowState:
        started = time.perf_counter()
        answer = _llm_text(
            require_llm(),
            (
                "You write concise, informative answers grounded strictly in "
                "the numbered evidence provided. Cite sources as [1], [2], "
                "... attached to the claims they support. If the evidence "
                "does not support an answer, say so instead of inventing one."
            ),
            f"Question: {state['query']}\n\nEvidence:\n{evidence}",
        )
        log_event(logger, "workflow_generate", source=source)
        return {
            "answer": answer,
            "evidence_source": source,
            "events": _record(
                state, f"generate_{source}", started,
                detail=f"Grounded in {source.upper()} evidence; "
                       "output check applied by the API layer.",
            ),
        }

    def generate_kb(state: WorkflowState) -> WorkflowState:
        return _generate(state, state.get("kb_evidence", ""), "kb")

    def generate_web(state: WorkflowState) -> WorkflowState:
        return _generate(state, state.get("web_evidence", ""), "web")

    def rewrite_query(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        rewritten = _llm_text(
            require_llm(),
            (
                "You rewrite search queries. The original query retrieved "
                "weak evidence from both a document corpus and web search. "
                "Rewrite it to be more specific and searchable: keep the "
                "intent, add likely key terms, drop filler. Return only "
                "the rewritten query, no quotes, no explanation."
            ),
            (
                f"Original query: {state['query']}\n"
                f"Why the evidence was weak: KB — {state.get('kb_grade_reason', '')}; "
                f"web — {state.get('web_grade_reason', '')}"
            ),
        ).strip('"')
        attempts = state.get("attempts", 0) + 1
        log_event(logger, "workflow_rewrite", attempt=attempts, rewritten=rewritten)
        return {
            "current_query": rewritten,
            "attempts": attempts,
            "rewritten_queries": [*state.get("rewritten_queries", []), rewritten],
            # Clear per-attempt grades so stale verdicts never leak into
            # the next attempt's routing or the response meta.
            "kb_grade": "",
            "web_grade": "",
            "events": _record(
                state, "rewrite_query", started,
                detail=f'Rewrote query to: "{rewritten}" — full loop repeats.',
            ),
        }

    def abstain(state: WorkflowState) -> WorkflowState:
        started = time.perf_counter()
        log_event(
            logger, "workflow_abstain", attempts=state.get("attempts", 0)
        )
        return {
            "answer": _ABSTAIN_MESSAGE,
            "evidence_source": "none",
            "events": _record(
                state, "abstain", started,
                detail="Retry budget exhausted — no guessing.",
            ),
        }

    # --- conditional edges -------------------------------------------------

    def after_route(state: WorkflowState) -> str:
        return "direct" if state.get("route") == "direct" else "kb"

    def after_grade_kb(state: WorkflowState) -> str:
        return "good" if state.get("kb_grade") == "GOOD" else "weak"

    def after_grade_web(state: WorkflowState) -> str:
        if state.get("web_grade") == "GOOD":
            return "good"
        return "retry" if state.get("attempts", 0) < max_retries else "abstain"

    graph = StateGraph(WorkflowState)
    graph.add_node("route_question", route_question)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("retrieve_kb", retrieve_kb)
    graph.add_node("grade_kb", grade_kb)
    graph.add_node("generate_kb", generate_kb)
    graph.add_node("web_search", web_search)
    graph.add_node("grade_web", grade_web)
    graph.add_node("generate_web", generate_web)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("abstain", abstain)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
        "route_question", after_route, {"direct": "direct_answer", "kb": "retrieve_kb"}
    )
    graph.add_edge("direct_answer", END)
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges(
        "grade_kb", after_grade_kb, {"good": "generate_kb", "weak": "web_search"}
    )
    graph.add_edge("generate_kb", END)
    graph.add_edge("web_search", "grade_web")
    graph.add_conditional_edges(
        "grade_web",
        after_grade_web,
        {"good": "generate_web", "retry": "rewrite_query", "abstain": "abstain"},
    )
    graph.add_edge("generate_web", END)
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("abstain", END)

    return graph.compile()


def run_workflow(graph, query: str) -> WorkflowResult:  # type: ignore[no-untyped-def]
    """Run one question through the compiled graph."""
    state = graph.invoke(
        {"query": query, "attempts": 0, "rewritten_queries": [], "events": []},
        config={"recursion_limit": 50},
    )
    evidence_source = state.get("evidence_source", "none")
    raw_sources = (
        state.get("kb_sources", []) if evidence_source == "kb"
        else state.get("web_sources", []) if evidence_source == "web"
        else []
    )
    return WorkflowResult(
        answer=state.get("answer", ""),
        route=state.get("route", "kb"),
        evidence_source=evidence_source,
        kb_grade=state.get("kb_grade") or None,
        web_grade=state.get("web_grade") or None,
        retries=state.get("attempts", 0),
        rewritten_queries=state.get("rewritten_queries", []),
        events=[NodeEvent(**event) for event in state.get("events", [])],
        sources=[SourceRef(**source) for source in raw_sources],
    )
