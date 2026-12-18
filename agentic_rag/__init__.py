"""Production Agentic RAG API — served by FastAPI, with two orchestration
modes: the original CrewAI Researcher+Writer crew (WORKFLOW_MODE=crew,
default) and a LangGraph corrective-RAG workflow (WORKFLOW_MODE=crag).
Hardened with auth, rate limiting, guardrails, structured observability,
an LLM-as-judge eval harness, and container deployment."""

__all__ = ["__version__"]

__version__ = "0.1.0"
