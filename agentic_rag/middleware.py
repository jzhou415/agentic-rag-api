"""HTTP middleware for the FastAPI server.

FastAPI is Starlette under the hood, so the middlewares are plain Starlette
BaseHTTPMiddleware subclasses, added in server.py with app.add_middleware
(first added runs first). Three are wired in:

- `RequestLoggingMiddleware`: assigns a request id, logs one JSON line per
  request (method, path, status, latency_ms), and echoes the id back in the
  `X-Request-Id` response header.
- `AuthMiddleware`: enforces `X-API-Key` auth + per-key rate limiting on
  every path except the public ones. 401 for a bad/missing key, 429 when
  the key is over its rate limit. When AUTH_ENABLED=0 (public demo mode)
  auth is skipped and rate limiting is keyed by client IP instead —
  except the ingestion API, which always requires a valid key. Auth
  lives here, not in the agent code — the crew never sees credentials.
- `DemoPageMiddleware`: serves the demo web page (ui/index.html) on
  GET / and GET /demo, so the API doubles as its own demo UI. If the file
  is missing it passes through silently.

All are plain Starlette BaseHTTPMiddleware subclasses, so they can be
tested with any ASGI test client.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

from .auth import extract_api_key, verify_api_key
from .ratelimit import RateLimiter
from .telemetry import Timer, get_logger, log_event, new_request_id

logger = get_logger(__name__)

# Public paths — never gated by auth: the health check, the demo and
# evaluation pages, and FastAPI's own OpenAPI docs. The /eval/* API
# routes are NOT public: starting an evaluation spends LLM quota.
_PUBLIC_PATHS = {"/health", "/", "/demo", "/eval", "/ingest", "/docs", "/redoc", "/openapi.json"}

# Ingestion API routes: always require a valid API key, even in public
# demo mode (AUTH_ENABLED=0). Query and evaluation are public there;
# adding documents is not — it writes to the corpus and spends
# embedding quota. The /ingest page itself stays public.
_KEY_REQUIRED_PREFIXES = ("/ingest/run", "/ingest/check",
                          "/ingest/status", "/ingest/jobs/")

# Authenticated but exempt from the per-key rate limit: the evaluation
# page polls job status every few seconds, which would otherwise drain
# the same token bucket /predict uses.
_RATE_LIMIT_EXEMPT_PREFIXES = ("/eval/jobs/", "/eval/golden-files",
                               "/ingest/jobs/", "/ingest/status", "/ingest/check")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("x-request-id") or new_request_id()
        with Timer() as timer:
            response: Response = await call_next(request)
        response.headers["X-Request-Id"] = request_id
        log_event(
            logger,
            "http_request",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            latency_ms=round(timer.elapsed_ms, 1),
        )
        return response


class AuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, valid_keys: set[str], limiter: RateLimiter, auth_enabled: bool = True) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.valid_keys = valid_keys
        self.limiter = limiter
        self.auth_enabled = auth_enabled

    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        if request.url.path in _PUBLIC_PATHS:
            return await call_next(request)

        if not self.auth_enabled and not request.url.path.startswith(
            _KEY_REQUIRED_PREFIXES
        ):
            # Public demo mode: no key required; rate-limit per client IP.
            # Ingestion routes fall through to key verification below.
            client = request.client.host if request.client else "anonymous"
            if request.url.path.startswith(_RATE_LIMIT_EXEMPT_PREFIXES) and (
                request.method == "GET" or request.url.path == "/ingest/check"
            ):
                return await call_next(request)
            if not self.limiter.allow(f"ip:{client}"):
                return JSONResponse({"error": "rate limit exceeded"}, status_code=429)
            return await call_next(request)

        api_key = extract_api_key(request.headers)
        if not verify_api_key(api_key, self.valid_keys):
            return JSONResponse({"error": "unauthorized: missing or invalid X-API-Key"}, status_code=401)
        if request.url.path.startswith(_RATE_LIMIT_EXEMPT_PREFIXES) and (
            request.method == "GET" or request.url.path == "/ingest/check"
        ):
            return await call_next(request)
        if not self.limiter.allow(api_key):
            return JSONResponse({"error": "rate limit exceeded"}, status_code=429)
        return await call_next(request)


class DemoPageMiddleware(BaseHTTPMiddleware):
    """Serve ui/index.html on GET / and /demo, ui/eval.html on GET /eval."""

    _PAGES: ClassVar[dict[str, str]] = {
        "/": "index.html", "/demo": "index.html", "/eval": "eval.html", "/ingest": "ingest.html"
    }

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        ui_dir = Path(__file__).resolve().parent.parent / "ui"
        self.pages = {}
        for route, filename in self._PAGES.items():
            page = ui_dir / filename
            self.pages[route] = (
                page.read_text(encoding="utf-8") if page.is_file() else None
            )
            if self.pages[route] is None:
                logger.warning("page not found at %s — GET %s will 404", page, route)

    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        if request.method == "GET":
            html = self.pages.get(request.url.path)
            if html is not None:
                return HTMLResponse(html)
        return await call_next(request)
