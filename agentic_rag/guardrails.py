"""Guardrails: input screening and output checks (pure functions, unit-tested).

Two layers, kept deliberately separate from the agent:

- `screen_input` runs before the crew is invoked. It catches empty/oversized
  queries, common prompt-injection patterns, and obvious PII the user may
  have pasted by accident.
- `check_output` runs on the generated response. The demo's Writer produces
  a free-form report, so the check is light: the answer should reference at
  least one source (URL or citation marker) and not be empty. This is a
  smoke check, not a faithfulness verdict — real grounding is measured by
  the eval harness (eval/), not asserted here.

Both return a list of issue strings; an empty list means "pass". Whether a
failed screen blocks the request is decided by the caller
(Settings.guardrails_enforce) — the scaffold defaults to warn-only so you
can measure the false-positive rate before enforcing.
"""

from __future__ import annotations

import re

# Common prompt-injection phrasings. This is a heuristic blocklist, not a
# security proof — treat it as one layer, with auth and output checks as
# the others.
_INJECTION_PATTERNS = [
    re.compile(r"ignore (all )?(previous|prior|above) instructions", re.IGNORECASE),
    re.compile(r"you are now (a|an|the)\b", re.IGNORECASE),
    re.compile(r"disregard (all )?(previous|prior|above|your) (instructions|prompt|rules)", re.IGNORECASE),
    re.compile(r"reveal (your )?(system|initial) (prompt|instructions)", re.IGNORECASE),
    re.compile(r"\bDAN\b.{0,20}mode", re.IGNORECASE),
    re.compile(r"jailbreak", re.IGNORECASE),
]

# Obvious PII shapes a user might paste by accident. Matching does not prove
# the value is real PII — it flags it for redaction/logging hygiene.
_PII_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN-like
    re.compile(r"\b(?:\d[ -]?){13,16}\d\b"),  # card-like digit runs
]

_SOURCE_MARKERS = [
    re.compile(r"https?://\S+"),
    re.compile(r"\[\d+\]"),  # [1]-style citation
    re.compile(r"\bsource(s)?\b", re.IGNORECASE),
]


def screen_input(query: str, max_chars: int = 2000) -> list[str]:
    issues: list[str] = []
    if not query or not query.strip():
        return ["query is empty"]
    if len(query) > max_chars:
        issues.append(f"query exceeds {max_chars} characters ({len(query)})")
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            issues.append(f"possible prompt injection: matched /{pattern.pattern}/")
    for pattern in _PII_PATTERNS:
        if pattern.search(query):
            issues.append("possible PII in query (SSN/card-like pattern)")
    return issues


def check_output(text: str) -> list[str]:
    issues: list[str] = []
    if not text or not text.strip():
        return ["output is empty"]
    if len(text.strip()) < 40:
        issues.append("output suspiciously short for a research report")
    if not any(pattern.search(text) for pattern in _SOURCE_MARKERS):
        issues.append("output cites no source (no URL, citation marker, or 'source' mention)")
    return issues
