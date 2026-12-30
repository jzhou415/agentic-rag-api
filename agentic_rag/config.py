"""Environment-based settings for the production Agentic RAG API.

All secrets come from the environment (or a local .env file loaded by
server.py). Nothing secret is ever hard-coded here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _split_keys(raw: str) -> set[str]:
    return {k.strip() for k in raw.split(",") if k.strip()}


@dataclass
class Settings:
    """Runtime configuration, read once at server start."""

    # API keys accepted by the auth middleware (X-API-Key header).
    # Set API_KEYS as a comma-separated list, or a single API_KEY.
    api_keys: set[str] = field(default_factory=set)

    # When False, the API is open (no key required) and rate limiting is
    # keyed by client IP instead. Default True — fail closed. The public
    # Hugging Face demo Space runs with AUTH_ENABLED=0; do not use that
    # setting anywhere the API should be private.

    # Upstream credentials for the demo's tools / models.
    tavily_api_key: str = ""
    openai_api_key: str = ""
    auth_enabled: bool = True

    # CrewAI model string, "provider/model" form. The demo left the model
    # unset (CrewAI default); production pins it explicitly.
    llm_model: str = "openai/gpt-6-luna"
    # If true, use a local Ollama model instead of a hosted one.
    use_ollama: bool = False
    ollama_model: str = "ollama/qwen3"

    # Serving
    host: str = "0.0.0.0"
    port: int = 8000

    # Guardrails / rate limiting
    rate_limit_per_minute: int = 30
    max_query_chars: int = 2000
    # False = warn-only (issues are reported, requests still served).
    # True = block requests that fail the input screen.
    guardrails_enforce: bool = False

    # Observability
    log_level: str = "INFO"
    otel_enabled: bool = False

    # Document RAG — the retrieval layer (see agentic_rag/retrieval.py).
    # Same stack shape as the RagBenchmarkPlatform: 1000/200 chunking,
    # text-embedding-3-small, local Chroma, hybrid vector + BM25 retrieval.
    corpus_dir: str = "corpus/documents"
    chroma_dir: str = "data/chroma"
    chroma_collection: str = "agentic_rag_corpus"
    embedding_model: str = "text-embedding-3-small"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_top_k: int = 5
    retrieval_use_bm25: bool = True
    # Relevance gate (see retrieval.py): drop chunks whose cosine
    # similarity AND BM25 score both miss their floors. 0.0 disables that
    # signal; both at 0.0 = gate off (pre-gate behaviour). Calibrate from
    # the golden set before enabling — do not copy folklore thresholds.
    retrieval_min_similarity: float = 0.0
    retrieval_min_bm25: float = 0.0

    # Orchestration mode. "crew" = the original CrewAI Researcher+Writer
    # crew (LLM-directed tool choice). "crag" = the LangGraph corrective
    # workflow (route -> retrieve -> grade evidence -> web fallback ->
    # rewrite/retry -> abstain), where code owns the graph and the LLM
    # only makes the judgments inside nodes. Default stays "crew" until
    # the eval A/B (eval/run_eval.py --direct honours this setting)
    # supports flipping it; CrewAI is removed in that flip.
    workflow_mode: str = "crag"
    # Rewrite-and-retry rounds in crag mode when both KB and web evidence
    # grade WEAK. 1 = two attempts total.
    workflow_max_retries: int = 1

    # Evaluation endpoint (POST /eval/run). A run spends real LLM quota
    # (workflow + judge calls per question), so it requires API-key auth:
    # in public demo mode (AUTH_ENABLED=0) it is refused unless
    # EVAL_ALLOW_PUBLIC=1 explicitly opts in.
    eval_allow_public: bool = False
    golden_force_overwrite: bool = False

    @classmethod
    def from_env(cls) -> Settings:
        keys = _split_keys(os.environ.get("API_KEYS", ""))
        single = os.environ.get("API_KEY", "").strip()
        if single:
            keys.add(single)
        return cls(
            api_keys=keys,
            tavily_api_key=os.environ.get("TAVILY_API_KEY", ""),
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
            auth_enabled=os.environ.get("AUTH_ENABLED", "1").lower()
            not in ("0", "false", "no"),
            llm_model=os.environ.get("CREW_LLM_MODEL", "openai/gpt-6-luna"),
            use_ollama=os.environ.get("USE_OLLAMA", "").lower() in ("1", "true", "yes"),
            ollama_model=os.environ.get("OLLAMA_MODEL", "ollama/qwen3"),
            host=os.environ.get("HOST", "0.0.0.0"),
            port=int(os.environ.get("PORT", "8000")),
            rate_limit_per_minute=int(os.environ.get("RATE_LIMIT_PER_MINUTE", "30")),
            max_query_chars=int(os.environ.get("MAX_QUERY_CHARS", "2000")),
            guardrails_enforce=os.environ.get("GUARDRAILS_ENFORCE", "").lower()
            in ("1", "true", "yes"),
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
            otel_enabled=os.environ.get("OTEL_ENABLED", "").lower() in ("1", "true", "yes"),
            corpus_dir=os.environ.get("CORPUS_DIR", "corpus/documents"),
            chroma_dir=os.environ.get("CHROMA_DIR", "data/chroma"),
            chroma_collection=os.environ.get("CHROMA_COLLECTION", "agentic_rag_corpus"),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small"),
            chunk_size=int(os.environ.get("CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", "200")),
            retrieval_top_k=int(os.environ.get("RETRIEVAL_TOP_K", "5")),
            retrieval_use_bm25=os.environ.get("RETRIEVAL_USE_BM25", "1").lower()
            not in ("0", "false", "no"),
            retrieval_min_similarity=float(
                os.environ.get("RETRIEVAL_MIN_SIMILARITY", "0.0")
            ),
            retrieval_min_bm25=float(os.environ.get("RETRIEVAL_MIN_BM25", "0.0")),
            workflow_mode=os.environ.get("WORKFLOW_MODE", "crew").strip().lower(),
            workflow_max_retries=int(os.environ.get("WORKFLOW_MAX_RETRIES", "1")),
            eval_allow_public=os.environ.get("EVAL_ALLOW_PUBLIC", "").lower()
            in ("1", "true", "yes"),
            golden_force_overwrite=os.environ.get("GOLDEN_FORCE_OVERWRITE", "").lower()
                        in ("1", "true", "yes"),
        )
