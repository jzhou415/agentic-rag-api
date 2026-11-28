"""LLM-as-judge evaluation for the Agentic RAG API.

For each golden question the judge scores, against the expected facts:

- faithfulness: fraction of expected facts the answer actually supports
  (claim-level checking, same pattern as the RagBenchmarkPlatform judge).
- relevance: 0-1 score for whether the answer addresses the question.

The judge is a plain OpenAI chat call (gpt-4o-mini, temperature 0) returning
JSON. `aggregate()` is pure and unit-tested — it needs no API access.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

JUDGE_MODEL = "gpt-4o-mini"
PASS_THRESHOLD = 0.7

_JUDGE_PROMPT = """You are evaluating an answer from a research assistant.

Question: {question}

Expected facts (each should be supported by the answer):
{expected_facts}

Answer:
{answer}

Score the answer. Return ONLY a JSON object with this shape:
{{
  "supported": [true/false for each expected fact, in order],
  "relevance": <0.0-1.0, how directly the answer addresses the question>,
  "notes": "<one short sentence>"
}}"""


@dataclass
class QuestionResult:
    id: str
    question: str
    answer: str
    supported: list[bool] = field(default_factory=list)
    expected_count: int = 0
    relevance: float = 0.0
    notes: str = ""
    error: str = ""

    @property
    def faithfulness(self) -> float:
        if self.expected_count == 0:
            return 0.0
        return sum(self.supported) / self.expected_count

    @property
    def passed(self) -> bool:
        return not self.error and self.faithfulness >= PASS_THRESHOLD


def judge_answer(question: str, expected_facts: list[str], answer: str, client=None) -> QuestionResult:
    """Score one answer. `client` is an OpenAI client (injectable for tests)."""
    if client is None:
        from openai import OpenAI

        client = OpenAI()
    facts_block = "\n".join(f"- {fact}" for fact in expected_facts)
    prompt = _JUDGE_PROMPT.format(question=question, expected_facts=facts_block, answer=answer)
    try:
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        supported = [bool(v) for v in parsed.get("supported", [])]
        # Pad/truncate to the fact count so a malformed judge reply cannot
        # silently inflate the score.
        supported = (supported + [False] * len(expected_facts))[: len(expected_facts)]
        return QuestionResult(
            question=question,
            id="",
            answer=answer,
            supported=supported,
            expected_count=len(expected_facts),
            relevance=float(parsed.get("relevance", 0.0)),
            notes=str(parsed.get("notes", "")),
        )
    except Exception as exc:  # noqa: BLE001 -- judge failure is a result, not a crash
        return QuestionResult(
            question=question,
            id="",
            answer=answer,
            expected_count=len(expected_facts),
            error=f"judge failed: {exc}",
        )


def aggregate(results: list[QuestionResult]) -> dict:
    """Pure summary over judged results (no I/O, unit-tested)."""
    scored = [r for r in results if not r.error]
    n = len(results)
    if n == 0:
        return {"n": 0, "mean_faithfulness": 0.0, "mean_relevance": 0.0, "pass_rate": 0.0, "errors": 0}
    mean_faith = sum(r.faithfulness for r in scored) / n if scored else 0.0
    mean_rel = sum(r.relevance for r in scored) / n if scored else 0.0
    passed = sum(1 for r in scored if r.passed)
    return {
        "n": n,
        "mean_faithfulness": round(mean_faith, 3),
        "mean_relevance": round(mean_rel, 3),
        "pass_rate": round(passed / n, 3),
        "errors": n - len(scored),
    }
