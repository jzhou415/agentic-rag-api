"""Evidence grader: LLM-as-judge relevance verdict for the CRAG workflow.

One grader, two call sites (KB evidence and web evidence in workflow.py).
The verdict is set-level — GOOD means the evidence block as a whole can
support an accurate answer; WEAK means it cannot (off-topic, partial, or
missing the key facts) and the workflow should fall back or retry.

This is the same judgment the RagBenchmarkPlatform measures offline with
golden sets; here it runs online, per request, as a routing signal. The
grader is deliberately strict: generating from weak evidence is the
failure mode the workflow exists to prevent, so borderline evidence
grades WEAK and takes the fallback path.

The LLM is injected (a LangChain chat model in production, a fake in
tests). Empty evidence grades WEAK without an LLM call.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .telemetry import get_logger, log_event

logger = get_logger(__name__)

_SYSTEM = (
    "You are a strict evidence grader for a question-answering system. "
    "Given a question and a numbered block of evidence passages, decide "
    "whether the evidence is sufficient to answer the question accurately "
    "and specifically. Grade GOOD only if the passages directly contain "
    "the facts the answer needs. Grade WEAK if the passages are "
    "off-topic, only tangentially related, or missing key facts — when "
    "in doubt, grade WEAK. List the passage markers (e.g. [1], [3]) you "
    "relied on."
)


class GradeVerdict(BaseModel):
    """Structured grader output."""

    verdict: Literal["GOOD", "WEAK"] = Field(
        description="GOOD if the evidence can support an accurate answer, else WEAK"
    )
    reason: str = Field(description="One sentence explaining the verdict")
    relied_on: list[str] = Field(
        default_factory=list,
        description="Passage markers relied on, e.g. ['[1]', '[3]']",
    )


def grade_evidence(llm, question: str, evidence_block: str, source: str) -> GradeVerdict:  # type: ignore[no-untyped-def]
    """Grade one evidence block for one question.

    `source` is "kb" or "web" — used for logging and prompt context only.
    Empty evidence short-circuits to WEAK with no LLM call.
    """
    if not evidence_block or not evidence_block.strip():
        verdict = GradeVerdict(
            verdict="WEAK", reason=f"no {source} evidence retrieved", relied_on=[]
        )
        log_event(logger, "grade_evidence", source=source, verdict="WEAK", empty=True)
        return verdict

    structured = llm.with_structured_output(GradeVerdict)
    verdict = structured.invoke(
        [
            SystemMessage(content=_SYSTEM),
            HumanMessage(
                content=(
                    f"Question: {question}\n\n"
                    f"Evidence from {source}:\n{evidence_block}\n\n"
                    "Grade this evidence."
                )
            ),
        ]
    )
    log_event(
        logger,
        "grade_evidence",
        source=source,
        verdict=verdict.verdict,
        relied_on=verdict.relied_on,
    )
    return verdict
