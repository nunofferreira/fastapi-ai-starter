import email.utils
import json
import math
import random
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from pydantic import BaseModel, ConfigDict, Field

from app.api.v1.schemas import StructuredAnswer
from app.core.config import ModelPricing
from app.services.llm import (
    ChatMessage,
    FakeLLMProvider,
    LLMOutputValidationError,
    LLMProvider,
    LLMRateLimitedError,
    LLMService,
    LLMTimeoutError,
    LLMUpstreamError,
    OpenAICompatibleProvider,
    ProviderRequest,
    ProviderResponse,
    RetryPolicy,
    TokenUsage,
    parse_retry_after,
)
from tests.support import TEST_MODEL, ScriptedLLMProvider, answer_response

VALID_ANSWER = json.dumps({"answer": "42", "confidence": 0.5, "key_points": []})
TIMEOUT = httpx.Timeout(connect=1.0, read=2.0, write=1.0, pool=1.0)
Handler = Callable[[httpx.Request], httpx.Response]


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def chat_completion(content: str | None = VALID_ANSWER, **extra: Any) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "model": "test-model-2026-12-01",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
    } | extra


def provider_request() -> ProviderRequest:
    return ProviderRequest(
        model=TEST_MODEL,
        messages=(ChatMessage("user", "What is the answer?"),),
        max_output_tokens=64,
        output_schema_name="StructuredAnswer",
        output_schema=StructuredAnswer.model_json_schema(),
    )


async def generate_with(
    handler: Handler, *, max_retries: int = 2, sleep: RecordingSleep | None = None
) -> ProviderResponse:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        provider = OpenAICompatibleProvider(
            http_client,
            base_url="https://llm.test/v1/",
            api_key="sk-test",
            timeout=TIMEOUT,
            retry_policy=RetryPolicy(
                max_retries=max_retries, base_delay_seconds=0.5, max_delay_seconds=8.0
            ),
            sleep=sleep or RecordingSleep(),
            rng=random.Random(7),
        )
        return await provider.generate(provider_request())


async def test_provider_retries_429_and_5xx_with_backoff_then_succeeds() -> None:
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "2"}),
            httpx.Response(503),
            httpx.Response(200, json=chat_completion()),
        ]
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return next(responses)

    sleep = RecordingSleep()
    response = await generate_with(handler, max_retries=3, sleep=sleep)

    assert response == ProviderResponse(
        content=VALID_ANSWER,
        usage=TokenUsage(input_tokens=12, output_tokens=8),
        response_model="test-model-2026-12-01",
        response_id="chatcmpl-1",
        finish_reason="stop",
    )
    assert len(seen) == 3
    assert str(seen[0].url) == "https://llm.test/v1/chat/completions"
    assert seen[0].headers["Authorization"] == "Bearer sk-test"
    assert seen[0].extensions["timeout"] == {"connect": 1.0, "read": 2.0, "write": 1.0, "pool": 1.0}
    body = json.loads(seen[0].content)
    assert body["model"] == TEST_MODEL
    assert body["max_completion_tokens"] == 64
    assert body["response_format"]["json_schema"]["name"] == "StructuredAnswer"
    assert "temperature" not in body
    # First retry honours Retry-After (plus up to base_delay of jitter); the second uses
    # full-jitter exponential backoff capped at base_delay * 2.
    assert 2.0 <= sleep.delays[0] <= 2.5
    assert 0.0 <= sleep.delays[1] <= 1.0


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [(429, LLMRateLimitedError), (500, LLMUpstreamError), (502, LLMUpstreamError)],
)
async def test_provider_gives_up_after_bounded_retries(
    status_code: int, error_type: type[LLMUpstreamError]
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, json={"error": {"message": "unavailable"}})

    sleep = RecordingSleep()
    with pytest.raises(error_type) as excinfo:
        await generate_with(handler, max_retries=2, sleep=sleep)

    assert type(excinfo.value) is error_type
    assert excinfo.value.status_code == status_code
    assert calls == 3
    assert len(sleep.delays) == 2


async def test_provider_does_not_retry_client_errors() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    with pytest.raises(LLMUpstreamError) as excinfo:
        await generate_with(handler)

    assert excinfo.value.status_code == 400
    assert calls == 1


async def test_provider_retries_timeouts_then_raises_timeout_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("read timed out", request=request)

    with pytest.raises(LLMTimeoutError):
        await generate_with(handler, max_retries=1)

    assert calls == 2


@pytest.mark.parametrize(
    "body",
    [chat_completion(content=None), chat_completion(content=None, refusal="I can't help")],
)
async def test_provider_reports_empty_or_refused_output_with_usage(body: dict[str, Any]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    with pytest.raises(LLMOutputValidationError) as excinfo:
        await generate_with(handler)

    assert excinfo.value.usage == TokenUsage(input_tokens=12, output_tokens=8)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after-ms": "1500", "Retry-After": "9"}, 1.5),
        ({"Retry-After": "3"}, 3.0),
        ({"Retry-After": "-5"}, 0.0),
        ({"Retry-After": "soon"}, None),
        ({}, None),
    ],
)
def test_parse_retry_after(headers: dict[str, str], expected: float | None) -> None:
    assert parse_retry_after(httpx.Headers(headers)) == expected


def test_parse_retry_after_accepts_http_dates() -> None:
    moment = email.utils.format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)

    seconds = parse_retry_after(httpx.Headers({"Retry-After": moment}))

    assert seconds is not None
    assert 25 <= seconds <= 30


def test_retry_delays_are_jittered_and_capped() -> None:
    policy = RetryPolicy(max_retries=10, base_delay_seconds=1.0, max_delay_seconds=4.0)
    rng = random.Random(0)

    delays = [policy.delay(retry, rng) for retry in range(1, 11) for _ in range(20)]

    assert all(0.0 <= delay <= 4.0 for delay in delays)
    assert len(set(delays)) > 1
    # A Retry-After beyond the cap falls back to capped backoff instead of stalling.
    assert policy.delay(1, rng, retry_after=120) <= 1.0


def make_service(provider: LLMProvider, exporter: InMemorySpanExporter) -> LLMService:
    tracer_provider = TracerProvider(shutdown_on_exit=False)
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    return LLMService(
        provider,
        tracer=tracer_provider.get_tracer("test"),
        default_model=TEST_MODEL,
        pricing={
            TEST_MODEL: ModelPricing(
                input_per_million=Decimal("1.00"), output_per_million=Decimal("2.00")
            )
        },
    )


async def test_service_validates_output_prices_tokens_and_emits_a_genai_span() -> None:
    provider = ScriptedLLMProvider()
    provider.enqueue(answer_response(input_tokens=1_000, output_tokens=500))
    exporter = InMemorySpanExporter()

    result = await make_service(provider, exporter).complete_structured(
        [ChatMessage("user", "What is FastAPI?")],
        StructuredAnswer,
        temperature=0.2,
        max_output_tokens=256,
    )

    assert result.output.confidence == 0.9
    assert result.usage == TokenUsage(input_tokens=1_000, output_tokens=500)
    assert result.estimated_cost_usd == Decimal("0.002000000")
    (span,) = exporter.get_finished_spans()
    assert span.name == f"chat {TEST_MODEL}"
    assert span.kind is SpanKind.CLIENT
    assert span.attributes is not None
    assert {
        key: span.attributes[key]
        for key in (
            "gen_ai.operation.name",
            "gen_ai.system",
            "gen_ai.request.model",
            "gen_ai.request.temperature",
            "gen_ai.request.max_tokens",
            "gen_ai.response.model",
            "gen_ai.response.finish_reasons",
            "gen_ai.usage.input_tokens",
            "gen_ai.usage.output_tokens",
        )
    } == {
        "gen_ai.operation.name": "chat",
        "gen_ai.system": "fake",
        "gen_ai.request.model": TEST_MODEL,
        "gen_ai.request.temperature": 0.2,
        "gen_ai.request.max_tokens": 256,
        "gen_ai.response.model": f"{TEST_MODEL}-2026-12-01",
        "gen_ai.response.finish_reasons": ("stop",),
        "gen_ai.usage.input_tokens": 1_000,
        "gen_ai.usage.output_tokens": 500,
    }


@pytest.mark.parametrize(
    "content",
    [
        '{"answer": "x", "confidence": 0.5, "key_points": [], "unexpected": true}',
        '{"answer": "x", "confidence": 7, "key_points": []}',
        "Sure! Here is your JSON:",
    ],
)
async def test_service_rejects_invalid_output_but_keeps_its_token_usage(content: str) -> None:
    provider = ScriptedLLMProvider()
    provider.enqueue(ProviderResponse(content=content, usage=TokenUsage(10, 5)))
    exporter = InMemorySpanExporter()

    with pytest.raises(LLMOutputValidationError) as excinfo:
        await make_service(provider, exporter).complete_structured(
            [ChatMessage("user", "hi")], StructuredAnswer
        )

    assert excinfo.value.usage == TokenUsage(10, 5)
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes is not None
    assert span.attributes["error.type"] == "invalid_output"


async def test_service_estimates_missing_usage_and_leaves_unpriced_models_uncosted() -> None:
    provider = ScriptedLLMProvider()
    provider.enqueue(ProviderResponse(content=VALID_ANSWER))

    result = await make_service(provider, InMemorySpanExporter()).complete_structured(
        [ChatMessage("user", "x" * 40)], StructuredAnswer, model="unpriced-model"
    )

    assert result.usage == TokenUsage(
        input_tokens=10, output_tokens=math.ceil(len(VALID_ANSWER) / 4)
    )
    assert result.estimated_cost_usd is None


class Detail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(max_length=12)
    count: int = Field(ge=3)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["positive", "negative"]
    score: float = Field(ge=-1, le=1)
    tags: list[str] = Field(min_length=2, max_length=4)
    detail: Detail
    note: str | None


async def test_fake_provider_produces_valid_output_for_any_schema() -> None:
    request = ProviderRequest(
        model=TEST_MODEL,
        messages=(ChatMessage("user", "great product"),),
        max_output_tokens=100,
        output_schema_name="Review",
        output_schema=Review.model_json_schema(),
    )

    response = await FakeLLMProvider().generate(request)

    review = Review.model_validate_json(response.content)
    assert review.detail.summary == "Echo: great "
    assert len(review.tags) == 2
    assert response.usage is not None
    assert response.usage.output_tokens > 0
