"""Server entrypoint.

Run:  python server.py          (loads .env if present)
API:   POST /predict  {"query": "..."}   with header  X-API-Key: <key>
Health: GET /health             (LitServe built-in, unauthenticated)

Middleware order matters: logging wraps auth, so denied requests are logged
too. LitServer's `middlewares` parameter takes Starlette-style
(middleware, kwargs) tuples — verified against litserve 0.2.19.
"""

from __future__ import annotations

import litserve as ls
from dotenv import load_dotenv

from agentic_rag.api import AgenticRAGAPI
from agentic_rag.config import Settings
from agentic_rag.middleware import AuthMiddleware, DemoPageMiddleware, RequestLoggingMiddleware
from agentic_rag.ratelimit import RateLimiter
from agentic_rag.telemetry import get_logger, init_tracing, log_event

load_dotenv()

settings = Settings.from_env()
logger = get_logger("agentic_rag.server", settings.log_level)


def main() -> None:
    init_tracing()
    if settings.auth_enabled and not settings.api_keys:
        logger.warning("no API_KEY/API_KEYS configured — all requests will be 401 (fail closed)")

    api = AgenticRAGAPI(settings)
    api.api_path = "/predict"

    limiter = RateLimiter(per_minute=settings.rate_limit_per_minute)
    server = ls.LitServer(
        api,
        middlewares=[
            (RequestLoggingMiddleware, {}),
            (
                AuthMiddleware,
                {
                    "valid_keys": settings.api_keys,
                    "limiter": limiter,
                    "auth_enabled": settings.auth_enabled,
                },
            ),
            (DemoPageMiddleware, {}),
        ],
        healthcheck_path="/health",
    )
    log_event(
        logger,
        "server_start",
        port=settings.port,
        llm_model=settings.llm_model if not settings.use_ollama else settings.ollama_model,
        rate_limit_per_minute=settings.rate_limit_per_minute,
        guardrails_enforce=settings.guardrails_enforce,
        auth_enabled=settings.auth_enabled,
    )
    server.run(port=settings.port)


if __name__ == "__main__":
    main()
