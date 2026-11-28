"""Observability: structured JSON logging + optional OpenTelemetry.

The demo's only observability was CrewAI's `verbose=True` stdout. This module
replaces it with one JSON log line per request (method, path, status,
latency, request id) plus structured events from the API layer — parseable by
any log aggregator without a vendor SDK.

OpenTelemetry is optional: if OTEL_ENABLED=1 and the OTel packages are
installed, traces are exported via OTLP; otherwise this module is a no-op
and the service still runs. Install with `pip install -e ".[otel]"`.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Self


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    logger.info(event, extra={"fields": fields})


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def init_tracing(service_name: str = "agentic-rag-api") -> bool:
    """Enable OTel tracing if configured and installed. Returns True if on."""
    import os

    if os.environ.get("OTEL_ENABLED", "").lower() not in ("1", "true", "yes"):
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        get_logger(__name__).warning("OTEL_ENABLED but opentelemetry packages not installed")
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True


class Timer:
    """Tiny context manager for latency measurement."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_ms = (time.monotonic() - self.started) * 1000
