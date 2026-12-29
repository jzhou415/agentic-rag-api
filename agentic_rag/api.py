"""FastAPI app: POST /predict + GET /health.

Replaces the LitServe LitAPI (decode -> predict -> encode) with the same
contract, minus the framework:

- The `lifespan` handler builds the retriever + crew once at startup. The
  corpus is optional: a missing/empty index degrades to web-only, exactly
  like before.
- `POST /predict` validates the JSON body with a Pydantic model, runs the
  input guardrail screen, kicks the crew off, and returns the answer plus
  guardrail metadata — the same {"output", "guardrails"} shape the client
  and the eval harness already read.
- `GET /health` returns {"status": "ok"} for the Docker HEALTHCHECK.

What FastAPI fixes over LitServe:
- Bad input is a proper 422 (Pydantic validation) or 400 (guardrail block
  when GUARDRAILS_ENFORCE=1), not a 5xx.
- Automatic OpenAPI docs at /docs.
- No LitServe, so the mcp/fastmcp startup-crash workaround is gone too.

The endpoint is a plain `def`, not `async def`, so FastAPI runs the
blocking crew.kickoff call in a threadpool. Per-request state stays in
locals — nothing is kept on the app instance between requests.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StrictStr, field_validator

from . import guardrails
from .config import Settings
from .crew import build_crew
from .middleware import AuthMiddleware, DemoPageMiddleware, RequestLoggingMiddleware
from .ratelimit import RateLimiter
from .retrieval import Retriever
from .telemetry import get_logger, log_event
from .workflow import build_workflow, run_workflow

logger = get_logger(__name__)


class PredictRequest(BaseModel):
    """POST /predict body. Strict: the query must be a string, and after
    stripping whitespace it must not be empty."""

    query: StrictStr

    @field_validator("query")
    @classmethod
    def _strip_and_require(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must be a non-empty string")
        return value


class GuardrailReport(BaseModel):
    input_issues: list[str]
    output_issues: list[str]
    enforced: bool


class NodeEvent(BaseModel):
    """One executed workflow node, measured server-side."""

    node: str
    ms: float
    verdict: str | None = None
    detail: str = ""


class SourceRef(BaseModel):
    """The document or page behind one [n] citation marker."""

    marker: str
    title: str
    url: str | None = None
    page: int | None = None


class ResponseMeta(BaseModel):
    """How the answer was produced. Additive: older clients ignore it.

    Crew mode reports mode="crew" with no grades. CRAG mode reports the
    route taken, which evidence source grounded the answer (kb | web |
    direct | none for abstain), the evidence grades, and retry count.
    It also carries the measured node events and the named sources
    behind the citation markers, so clients render a real trace.
    """

    mode: str
    route: str | None = None
    evidence_source: str | None = None
    kb_grade: str | None = None
    web_grade: str | None = None
    retries: int = 0
    events: list[NodeEvent] = []
    sources: list[SourceRef] = []


class PredictResponse(BaseModel):
    output: str
    guardrails: GuardrailReport
    meta: ResponseMeta


def create_app(settings: Settings) -> FastAPI:
    """Build the FastAPI app. The crew is built once, at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        retriever = None
        try:
            candidate = Retriever(settings)
            if candidate.count > 0:
                retriever = candidate
                log_event(logger, "corpus_loaded", chunks=candidate.count)
            else:
                logger.warning("corpus is empty — running web-only; ingest with `python ingest.py`")
        except Exception as exc:  # noqa: BLE001 -- any corpus failure degrades to web-only
            logger.warning(f"corpus unavailable, running web-only: {exc}")
        app.state.crew = None
        app.state.workflow = None
        if settings.workflow_mode == "crag":
            app.state.workflow = build_workflow(settings, retriever=retriever)
            log_event(logger, "workflow_mode", mode="crag")
        else:
            app.state.crew = build_crew(settings, retriever=retriever)
            log_event(logger, "workflow_mode", mode="crew")
        yield

    app = FastAPI(title="Agentic RAG API", lifespan=lifespan)

    # First added runs first (outermost): logging wraps auth, so denied
    # requests are logged too.
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        AuthMiddleware,
        valid_keys=settings.api_keys,
        limiter=RateLimiter(per_minute=settings.rate_limit_per_minute),
        auth_enabled=settings.auth_enabled,
    )
    app.add_middleware(DemoPageMiddleware)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        query = request.query
        input_issues = guardrails.screen_input(query, settings.max_query_chars)
        if input_issues and settings.guardrails_enforce:
            raise HTTPException(
                status_code=400,
                detail=f"guardrail: blocked input: {'; '.join(input_issues)}",
            )
        if input_issues:
            log_event(logger, "guardrail_input_warn", issues=input_issues)

        if settings.workflow_mode == "crag":
            result = run_workflow(app.state.workflow, query)
            text = result.answer
            meta = ResponseMeta(
                mode="crag",
                route=result.route,
                evidence_source=result.evidence_source,
                kb_grade=result.kb_grade,
                web_grade=result.web_grade,
                retries=result.retries,
                events=[NodeEvent(**vars(event)) for event in result.events],
                sources=[SourceRef(**vars(source)) for source in result.sources],
            )
            # The citation smoke check applies to evidence-grounded
            # answers. Direct answers and abstentions cite nothing by
            # design; meta.evidence_source records why.
            check = result.evidence_source in ("kb", "web")
        else:
            crew_result = app.state.crew.kickoff(inputs={"query": query})
            text = getattr(crew_result, "raw", None) or str(crew_result)
            meta = ResponseMeta(mode="crew")
            check = True

        issues = guardrails.check_output(text) if check else []
        if issues:
            log_event(logger, "guardrail_output_warn", issues=issues)
        return PredictResponse(
            output=text,
            guardrails=GuardrailReport(
                input_issues=input_issues,
                output_issues=issues,
                enforced=settings.guardrails_enforce,
            ),
            meta=meta,
        )

    return app
