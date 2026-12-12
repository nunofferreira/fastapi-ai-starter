import logging
import re

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from app.core.telemetry import CorrelationFilter
from tests.support import AUTH


async def test_request_id_and_trace_context_are_attached_to_access_logs(
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
    span_exporter: InMemorySpanExporter,
) -> None:
    caplog.handler.addFilter(CorrelationFilter())

    with caplog.at_level(logging.INFO, logger="app.http"):
        response = await client.get("/v1/usage", headers=AUTH | {"X-Request-ID": "req-abc_123"})

    assert response.headers["X-Request-ID"] == "req-abc_123"
    (record,) = [record for record in caplog.records if record.name == "app.http"]
    (server_span,) = [s for s in span_exporter.get_finished_spans() if s.kind is SpanKind.SERVER]
    assert record.__dict__["request_id"] == "req-abc_123"
    assert record.__dict__["http_status"] == 200
    assert record.__dict__["trace_id"] == f"{server_span.context.trace_id:032x}"


@pytest.mark.parametrize("incoming", ["", "has spaces", "slash/es", "x" * 129])
async def test_unsafe_request_ids_are_replaced(client: httpx.AsyncClient, incoming: str) -> None:
    response = await client.get("/healthz", headers={"X-Request-ID": incoming})

    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Request-ID"])


async def test_health_probes_are_not_traced(
    client: httpx.AsyncClient, span_exporter: InMemorySpanExporter
) -> None:
    await client.get("/healthz")
    await client.get("/readyz")

    assert span_exporter.get_finished_spans() == ()


async def test_unhandled_errors_return_json_and_are_recorded_on_the_server_span(
    app: FastAPI, client: httpx.AsyncClient, span_exporter: InMemorySpanExporter
) -> None:
    async def explode() -> None:
        raise RuntimeError("kaboom")

    app.add_api_route("/explode", explode)

    response = await client.get("/explode", headers={"X-Request-ID": "req-500"})

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "req-500"
    assert response.json() == {"detail": "Internal Server Error", "request_id": "req-500"}
    (span,) = [s for s in span_exporter.get_finished_spans() if s.kind is SpanKind.SERVER]
    assert span.name == "GET /explode"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes is not None
    assert span.attributes["http.response.status_code"] == 500
    exceptions = [event for event in span.events if event.name == "exception"]
    assert [event.attributes["exception.type"] for event in exceptions if event.attributes] == [
        "RuntimeError"
    ]
