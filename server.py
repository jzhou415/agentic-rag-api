"""Server entrypoint.

Run:  python server.py          (loads .env if present)
API:   POST /predict  {"query": "..."}   with header  X-API-Key: <key>
Health: GET /health             (unauthenticated)
Docs:  GET /docs                (OpenAPI UI, unauthenticated)

Middleware order matters: logging wraps auth, so denied requests are logged
too. FastAPI is Starlette under the hood, so the project's Starlette
middlewares are added with app.add_middleware — first added runs first
(outermost). The app itself is built in agentic_rag/api.py; this file only
wires the middlewares and starts uvicorn.
"""

from __future__ import annotations

import uvicorn
from dotenv import load_dotenv

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.telemetry import get_logger, init_tracing, log_event

load_dotenv()

settings = Settings.from_env()
logger = get_logger("agentic_rag.server", settings.log_level)


def main() -> None:
    init_tracing()
    if settings.auth_enabled and not settings.api_keys:
        logger.warning("no API_KEY/API_KEYS configured — all requests will be 401 (fail closed)")

    app = create_app(settings)
    log_event(
        logger,
        "server_start",
        port=settings.port,
        llm_model=settings.llm_model if not settings.use_ollama else settings.ollama_model,
        rate_limit_per_minute=settings.rate_limit_per_minute,
        guardrails_enforce=settings.guardrails_enforce,
        auth_enabled=settings.auth_enabled,
    )
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
