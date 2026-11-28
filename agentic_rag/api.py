"""LitServe API layer: decode -> predict -> encode.

The demo's LitAPI is preserved (same three hooks, same crew kickoff) with
production seams added:

- `decode_request` validates the JSON body and runs the input guardrail
  screen. When GUARDRAILS_ENFORCE=1 a failed screen raises before the crew
  runs; otherwise issues are attached to the response as warnings. (LitServe
  surfaces handler exceptions as errors — a 400-mapping is a known TODO;
  see README.)
- `predict` runs the crew and normalises CrewOutput to a plain string.
- `encode_response` runs the output check and returns the answer plus
  guardrail metadata, so clients and the eval harness can see what the
  guardrails thought of every response.
"""

from __future__ import annotations

import litserve as ls

from . import guardrails
from .config import Settings
from .crew import build_crew
from .retrieval import Retriever
from .telemetry import get_logger, log_event

logger = get_logger(__name__)


class AgenticRAGAPI(ls.LitAPI):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.crew = None

    def setup(self, device):  # type: ignore[no-untyped-def]
        # The corpus is optional: a missing/empty index must never prevent
        # startup. The crew then runs web-only, exactly like the demo.
        retriever = None
        try:
            candidate = Retriever(self.settings)
            if candidate.count > 0:
                retriever = candidate
                log_event(logger, "corpus_loaded", chunks=candidate.count)
            else:
                logger.warning("corpus is empty — running web-only; ingest with `python ingest.py`")
        except Exception as exc:  # noqa: BLE001 -- any corpus failure degrades to web-only
            logger.warning(f"corpus unavailable, running web-only: {exc}")
        self.crew = build_crew(self.settings, retriever=retriever)

    def decode_request(self, request, **kwargs):  # type: ignore[no-untyped-def]
        if not isinstance(request, dict):
            raise TypeError("request body must be a JSON object with a 'query' field")
        query = request.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("request body must include a non-empty string 'query'")
        query = query.strip()

        # Input issues travel with the request payload, not on `self`:
        # LitServe may interleave requests in one worker, so per-request
        # state on the instance would leak between concurrent calls.
        input_issues = guardrails.screen_input(query, self.settings.max_query_chars)
        if input_issues and self.settings.guardrails_enforce:
            raise ValueError(f"guardrail: blocked input: {'; '.join(input_issues)}")
        if input_issues:
            log_event(logger, "guardrail_input_warn", issues=input_issues)
        return {"query": query, "input_issues": input_issues}

    def predict(self, payload, **kwargs):  # type: ignore[no-untyped-def]
        result = self.crew.kickoff(inputs={"query": payload["query"]})
        text = getattr(result, "raw", None) or str(result)
        return {"query": payload["query"], "text": text, "input_issues": payload["input_issues"]}

    def encode_response(self, output, **kwargs):  # type: ignore[no-untyped-def]
        text = output["text"]
        issues = guardrails.check_output(text)
        if issues:
            log_event(logger, "guardrail_output_warn", issues=issues)
        return {
            "output": text,
            "guardrails": {
                "input_issues": output["input_issues"],
                "output_issues": issues,
                "enforced": self.settings.guardrails_enforce,
            },
        }
