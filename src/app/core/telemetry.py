"""Structured JSON logging, request correlation IDs and OpenTelemetry tracing.

HTTP server spans come from FastAPI's native OpenTelemetry instrumentation, which is given this
application's tracer provider. LLM calls add client spans that follow the OpenTelemetry
semantic conventions for generative AI: https://opentelemetry.io/docs/specs/semconv/gen-ai/
"""

import json
import logging
import re
import sys
import time
import uuid
from collections.abc import MutableMapping
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Final

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import __version__
from app.core.config import Settings

PROBE_PATHS: Final = frozenset({"/healthz", "/readyz"})

GEN_AI_OPERATION_NAME: Final = "gen_ai.operation.name"
GEN_AI_SYSTEM: Final = "gen_ai.system"
# Newer semantic-convention releases rename gen_ai.system to gen_ai.provider.name; emit both.
GEN_AI_PROVIDER_NAME: Final = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL: Final = "gen_ai.request.model"
GEN_AI_REQUEST_MAX_TOKENS: Final = "gen_ai.request.max_tokens"
GEN_AI_REQUEST_TEMPERATURE: Final = "gen_ai.request.temperature"
GEN_AI_OUTPUT_TYPE: Final = "gen_ai.output.type"
GEN_AI_RESPONSE_ID: Final = "gen_ai.response.id"
GEN_AI_RESPONSE_MODEL: Final = "gen_ai.response.model"
GEN_AI_RESPONSE_FINISH_REASONS: Final = "gen_ai.response.finish_reasons"
GEN_AI_USAGE_INPUT_TOKENS: Final = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS: Final = "gen_ai.usage.output_tokens"
ERROR_TYPE: Final = "error.type"

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_VALID_REQUEST_ID: Final = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_HANDLER_NAME: Final = "app-json-stdout"
_STANDARD_RECORD_ATTRS: Final = frozenset(
    vars(logging.LogRecord("", logging.INFO, "", 0, "", None, None))
) | {"message", "asctime", "color_message"}

_logger = logging.getLogger("app.http")


def get_request_id() -> str | None:
    """Correlation ID of the request currently being handled, if any."""
    return _request_id.get()


class CorrelationFilter(logging.Filter):
    """Stamps ``request_id``, ``trace_id`` and ``span_id`` onto records as they are logged.

    Capturing the IDs when the record is handled (rather than when it is formatted) keeps them
    correct for buffered or queued handlers.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        request_id = _request_id.get()
        if request_id is not None:
            record.__dict__.setdefault("request_id", request_id)
        span_context = trace.get_current_span().get_span_context()
        if span_context.is_valid:
            record.__dict__.setdefault("trace_id", trace.format_trace_id(span_context.trace_id))
            record.__dict__.setdefault("span_id", trace.format_span_id(span_context.span_id))
        return True


class JsonFormatter(logging.Formatter):
    """Renders each record as one JSON object, including any ``extra`` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(
            (key, value)
            for key, value in vars(record).items()
            if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_")
        )
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Send application, uvicorn and library logs to stdout as JSON. Safe to call repeatedly."""
    root = logging.getLogger()
    for existing in list(root.handlers):
        if existing.get_name() == _HANDLER_NAME:
            root.removeHandler(existing)
            existing.close()
    handler = logging.StreamHandler(sys.stdout)
    handler.set_name(_HANDLER_NAME)
    handler.addFilter(CorrelationFilter())
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    # RequestContextMiddleware writes the access log; with no handlers uvicorn skips its own.
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = False
    logging.getLogger("httpx").setLevel(logging.WARNING)


def create_tracer_provider(settings: Settings) -> TracerProvider:
    """The application's tracer provider. Nothing is exported until ``start_span_export``."""
    resource = Resource.create(
        {
            "service.name": settings.service_name,
            "service.version": __version__,
            "deployment.environment.name": settings.environment,
        }
    )
    return TracerProvider(resource=resource)


def start_span_export(
    provider: TracerProvider, settings: Settings, exporter: SpanExporter | None = None
) -> None:
    """Attach the exporter chosen by ``OTEL_TRACES_EXPORTER``; ``exporter`` overrides it.

    The OTLP exporter reads the standard ``OTEL_EXPORTER_OTLP_*`` environment variables.
    """
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif settings.otel_traces_exporter == "otlp":
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    elif settings.otel_traces_exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))


def is_probe(scope: MutableMapping[str, Any]) -> bool:
    """Health probes are excluded from tracing and logged at DEBUG to keep signals useful."""
    return scope.get("path") in PROBE_PATHS


async def _send_internal_error(send: Send, request_id: str) -> None:
    body = json.dumps({"detail": "Internal Server Error", "request_id": request_id}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 500,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"x-request-id", request_id.encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class RequestContextMiddleware:
    """Pure ASGI middleware: request IDs, one JSON access log line per request, safe 500s.

    A valid incoming ``X-Request-ID`` is reused, otherwise a new one is generated; either way it
    is echoed in the response and attached to every log record written during the request.
    Unhandled exceptions are logged, recorded on the active server span and turned into a JSON
    500 response that carries the request ID.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = next(
            (
                value.decode("latin-1")
                for name, value in scope["headers"]
                if name == b"x-request-id"
            ),
            "",
        )
        request_id = incoming if _VALID_REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-request-id", request_id.encode()),
                ]
            await send(message)

        token = _request_id.set(request_id)
        started = time.perf_counter()
        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception as exc:
            trace.get_current_span().record_exception(exc)
            _logger.exception("Unhandled error while processing request")
            if response_started:
                raise
            await _send_internal_error(send, request_id)
        finally:
            method, path = scope["method"], scope["path"]
            _logger.log(
                logging.DEBUG if is_probe(scope) else logging.INFO,
                "%s %s %s",
                method,
                path,
                status_code,
                extra={
                    "http_method": method,
                    "http_path": path,
                    "http_status": status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            _request_id.reset(token)
