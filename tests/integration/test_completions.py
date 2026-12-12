from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

from app.core.security import key_fingerprint
from app.services.llm import (
    LLMError,
    LLMRateLimitedError,
    LLMTimeoutError,
    LLMUpstreamError,
    ProviderResponse,
    TokenUsage,
)
from tests.support import (
    API_KEY,
    AUTH,
    LARGE_MODEL,
    OTHER_API_KEY,
    TEST_MODEL,
    ScriptedLLMProvider,
    answer_response,
    audit_rows,
)

URL = "/v1/completions"


async def test_completion_returns_structured_output_and_audits_the_request(
    app: FastAPI,
    client: httpx.AsyncClient,
    llm_provider: ScriptedLLMProvider,
    span_exporter: InMemorySpanExporter,
) -> None:
    llm_provider.enqueue(answer_response(input_tokens=1_000, output_tokens=500))

    response = await client.post(
        URL, json={"prompt": "What is FastAPI?"}, headers=AUTH | {"X-Request-ID": "req-1"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == response.headers["X-Request-ID"] == "req-1"
    assert body["model"] == TEST_MODEL
    assert body["output"] == {
        "answer": "FastAPI is a modern, async Python web framework.",
        "confidence": 0.9,
        "key_points": ["Type hints drive validation", "Built on Starlette"],
    }
    assert body["usage"] == {
        "input_tokens": 1_000,
        "output_tokens": 500,
        "total_tokens": 1_500,
        "estimated_cost_usd": "0.002000000",
    }
    assert response.headers["RateLimit-Limit"] == "60"
    assert response.headers["RateLimit-Remaining"] == "59"

    (row,) = await audit_rows(app)
    assert (row.request_id, row.api_key_id, row.endpoint, row.provider, row.model) == (
        "req-1",
        key_fingerprint(API_KEY),
        URL,
        "fake",
        TEST_MODEL,
    )
    assert (row.status, row.error_type, row.input_tokens, row.output_tokens) == (
        "success",
        None,
        1_000,
        500,
    )
    assert row.estimated_cost_usd == Decimal("0.002")
    assert row.latency_ms == body["latency_ms"]

    spans = span_exporter.get_finished_spans()
    (server_span,) = [span for span in spans if span.kind is SpanKind.SERVER]
    (genai_span,) = [span for span in spans if span.kind is SpanKind.CLIENT]
    assert server_span.name == f"POST {URL}"
    assert genai_span.name == f"chat {TEST_MODEL}"
    assert genai_span.context.trace_id == server_span.context.trace_id


async def test_bearer_auth_model_override_and_extra_instructions(
    client: httpx.AsyncClient, llm_provider: ScriptedLLMProvider
) -> None:
    response = await client.post(
        URL,
        json={
            "prompt": "hi",
            "system_prompt": "Be brief.",
            "model": LARGE_MODEL,
            "temperature": 0.1,
            "max_output_tokens": 128,
        },
        headers={"Authorization": f"Bearer {API_KEY}"},
    )

    assert response.status_code == 200
    assert response.json()["output"]["answer"] == "Echo: hi"
    (sent,) = llm_provider.requests
    assert [message.role for message in sent.messages] == ["system", "system", "user"]
    assert sent.messages[1].content == "Be brief."
    assert (sent.model, sent.temperature, sent.max_output_tokens) == (LARGE_MODEL, 0.1, 128)


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-API-Key": "not-a-valid-key-0123456789"},
        {"Authorization": "Bearer not-a-valid-key"},
        {"Authorization": f"Basic {API_KEY}"},
    ],
)
async def test_requests_without_a_valid_api_key_are_rejected(
    client: httpx.AsyncClient, llm_provider: ScriptedLLMProvider, headers: dict[str, str]
) -> None:
    response = await client.post(URL, json={"prompt": "hi"}, headers=headers)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert llm_provider.requests == []


@pytest.mark.parametrize(
    ("payload", "error_type"),
    [
        ({"prompt": "hi", "unexpected": True}, "extra_forbidden"),
        ({"prompt": ""}, "string_too_short"),
        ({"prompt": "hi", "temperature": 5}, "less_than_equal"),
    ],
)
async def test_invalid_payloads_are_rejected_before_calling_the_model(
    client: httpx.AsyncClient,
    llm_provider: ScriptedLLMProvider,
    payload: dict[str, Any],
    error_type: str,
) -> None:
    response = await client.post(URL, json=payload, headers=AUTH)

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == error_type
    assert llm_provider.requests == []


async def test_models_outside_the_allowlist_are_rejected(
    client: httpx.AsyncClient, llm_provider: ScriptedLLMProvider
) -> None:
    response = await client.post(URL, json={"prompt": "hi", "model": "gpt-huge"}, headers=AUTH)

    assert response.status_code == 422
    assert response.json() == {"detail": "Model 'gpt-huge' is not allowed"}
    assert llm_provider.requests == []


@pytest.mark.settings(max_request_body_bytes=1_024)
async def test_oversized_request_bodies_are_rejected(
    client: httpx.AsyncClient, llm_provider: ScriptedLLMProvider
) -> None:
    response = await client.post(URL, json={"prompt": "x" * 2_000}, headers=AUTH)

    assert response.status_code == 413
    assert llm_provider.requests == []


@pytest.mark.settings(rate_limit_requests=2)
async def test_rate_limit_is_enforced_per_api_key(client: httpx.AsyncClient) -> None:
    for remaining in ("1", "0"):
        allowed = await client.post(URL, json={"prompt": "hi"}, headers=AUTH)
        assert allowed.status_code == 200
        assert allowed.headers["RateLimit-Remaining"] == remaining

    limited = await client.post(URL, json={"prompt": "hi"}, headers=AUTH)
    other_key = await client.post(URL, json={"prompt": "hi"}, headers={"X-API-Key": OTHER_API_KEY})

    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.headers["RateLimit-Remaining"] == "0"
    assert other_key.status_code == 200


@pytest.mark.parametrize(
    ("error", "status_code", "error_type"),
    [
        (LLMTimeoutError("slow"), 504, "timeout"),
        (LLMRateLimitedError("busy", status_code=429), 503, "upstream_rate_limited"),
        (LLMUpstreamError("broken", status_code=500), 502, "upstream_error"),
    ],
)
async def test_provider_failures_map_to_gateway_errors_and_are_audited(
    app: FastAPI,
    client: httpx.AsyncClient,
    llm_provider: ScriptedLLMProvider,
    error: LLMError,
    status_code: int,
    error_type: str,
) -> None:
    llm_provider.enqueue(error)

    response = await client.post(URL, json={"prompt": "hi"}, headers=AUTH)

    assert response.status_code == status_code
    (row,) = await audit_rows(app)
    assert (row.status, row.error_type, row.input_tokens, row.estimated_cost_usd) == (
        "error",
        error_type,
        0,
        None,
    )


async def test_invalid_model_output_returns_502_but_its_tokens_are_still_billed(
    app: FastAPI, client: httpx.AsyncClient, llm_provider: ScriptedLLMProvider
) -> None:
    llm_provider.enqueue(
        ProviderResponse(
            content='{"answer": "hi", "confidence": 0.5, "key_points": [], "sql": "DROP TABLE"}',
            usage=TokenUsage(input_tokens=200, output_tokens=100),
        )
    )

    response = await client.post(URL, json={"prompt": "hi"}, headers=AUTH)

    assert response.status_code == 502
    assert response.json() == {
        "detail": "The language model returned output that failed schema validation"
    }
    (row,) = await audit_rows(app)
    assert (row.status, row.error_type, row.input_tokens, row.output_tokens) == (
        "error",
        "invalid_output",
        200,
        100,
    )
    assert row.estimated_cost_usd == Decimal("0.0004")
