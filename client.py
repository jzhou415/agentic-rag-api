"""CLI client for the production Agentic RAG API.

Adapted from the demo's client.py: same `--query` interface, but it now
sends the X-API-Key header and prints the guardrail metadata the server
returns alongside the answer.

Usage:
    python client.py --query "What is Qwen3?"
    python client.py --query "What is Qwen3?" --url http://localhost:8000/predict --api-key sk-...
    API_KEY=sk-... python client.py --query "What is Qwen3?"
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description="Query the Agentic RAG API")
    parser.add_argument("--query", required=True, help="Question for the research crew")
    parser.add_argument("--url", default="http://localhost:8000/predict")
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    args = parser.parse_args()

    if not args.api_key:
        print("error: no API key — pass --api-key or set API_KEY", file=sys.stderr)
        return 2

    resp = httpx.post(
        args.url,
        json={"query": args.query},
        headers={"X-API-Key": args.api_key},
        timeout=300,
    )
    if resp.status_code == 401:
        print("error: unauthorized — check your API key", file=sys.stderr)
        return 1
    if resp.status_code == 429:
        print("error: rate limit exceeded — retry later", file=sys.stderr)
        return 1
    resp.raise_for_status()

    data = resp.json()
    print(data.get("output", ""))
    meta = data.get("meta") or {}
    if meta:
        print("\n--- workflow ---", file=sys.stderr)
        print(json.dumps(meta, indent=2), file=sys.stderr)
    guardrails = data.get("guardrails") or {}
    if guardrails.get("input_issues") or guardrails.get("output_issues"):
        print("\n--- guardrails ---", file=sys.stderr)
        print(json.dumps(guardrails, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
