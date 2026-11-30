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
  auth is skipped and rate limiting is keyed by client IP instead. Auth
  lives here, not in the agent code — the crew never sees credentials.
- `DemoPageMiddleware`: serves the demo web page (ui/index.html) on
  GET / and GET /demo, so the API doubles as its own demo UI. If the file
  is missing it passes through silently.

All are plain Starlette BaseHTTPMiddleware subclasses, so they can be
tested with any ASGI test client.
"""

from __future__ import annotations

from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

from .auth import extract_api_key, verify_api_key
from .ratelimit import RateLimiter
from .telemetry import Timer, get_logger, log_event, new_request_id

logger = get_logger(__name__)

# Public paths — never gated by auth: the health check, the demo page,
# and FastAPI's own OpenAPI docs.
_PUBLIC_PATHS = {"/health", "/", "/demo", "/docs", "/redoc", "/openapi.json"}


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

        if not self.auth_enabled:
            # Public demo mode: no key required; rate-limit per client IP.
            client = request.client.host if request.client else "anonymous"
            if not self.limiter.allow(f"ip:{client}"):
                return JSONResponse({"error": "rate limit exceeded"}, status_code=429)
            return await call_next(request)

        api_key = extract_api_key(request.headers)
        if not verify_api_key(api_key, self.valid_keys):
            return JSONResponse({"error": "unauthorized: missing or invalid X-API-Key"}, status_code=401)
        if not self.limiter.allow(api_key):
            return JSONResponse({"error": "rate limit exceeded"}, status_code=429)
        return await call_next(request)


class DemoPageMiddleware(BaseHTTPMiddleware):
    """Serve ui/index.html on GET / and GET /demo (the demo web UI)."""

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        page = Path(__file__).resolve().parent.parent / "ui" / "index.html"
        self.html = page.read_text(encoding="utf-8") if page.is_file() else None
        if self.html is None:
            logger.warning("demo page not found at %s — GET / will 404", page)

    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        if (
            self.html is not None
            and request.method == "GET"
            and request.url.path in ("/", "/demo")
        ):
            return HTMLResponse(self.html)
        return await call_next(request)
