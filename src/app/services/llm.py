"""Async LLM client.

* ``LLMProvider`` is the transport contract; ``OpenAICompatibleProvider`` talks to any Chat
  Completions API with bounded timeouts and jittered retries on 429/5xx, and
  ``FakeLLMProvider`` is a deterministic offline stand-in.
* ``LLMService`` adds structured output validated by Pydantic, OpenTelemetry GenAI spans and
  token/cost accounting on top of a provider.
"""

import asyncio
import email.utils
import functools
import hashlib
import json
import logging
import math
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, ClassVar, Final, Literal, Protocol

import httpx
from opentelemetry.trace import Span, SpanKind, Tracer
from opentelemetry.util.types import AttributeValue
from pydantic import BaseModel, ValidationError

from app.core.config import ModelPricing, Settings
from app.core.telemetry import (
    ERROR_TYPE,
    GEN_AI_OPERATION_NAME,
    GEN_AI_OUTPUT_TYPE,
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_MAX_TOKENS,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_REQUEST_TEMPERATURE,
    GEN_AI_RESPONSE_FINISH_REASONS,
    GEN_AI_RESPONSE_ID,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_SYSTEM,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
)

logger = logging.getLogger(__name__)

_NANO_USD: Final = Decimal("0.000000001")
_TOKENS_PER_MILLION: Final = Decimal(1_000_000)
_CHARS_PER_TOKEN: Final = 4

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    model: str
    messages: Sequence[ChatMessage]
    max_output_tokens: int
    output_schema_name: str
    output_schema: Mapping[str, Any]
    temperature: float | None = None
    reasoning_effort: str | None = None


@dataclass(frozen=True, slots=True)
class ProviderResponse:
    content: str
    usage: TokenUsage | None = None
    response_model: str | None = None
    response_id: str | None = None
    finish_reason: str | None = None


class LLMProvider(Protocol):
    """Transport contract: send one chat request and return the raw model output."""

    @property
    def name(self) -> str:
        """Provider identifier, reported as ``gen_ai.system``."""
        ...

    async def generate(self, request: ProviderRequest) -> ProviderResponse: ...


class LLMError(Exception):
    """Base class for LLM failures; ``error_type`` is recorded on spans and audit rows."""

    error_type: ClassVar[str] = "llm_error"

    def __init__(self, message: str, *, usage: TokenUsage | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class LLMTimeoutError(LLMError):
    error_type = "timeout"


class LLMUpstreamError(LLMError):
    error_type = "upstream_error"

    def __init__(
        self, message: str, *, status_code: int | None = None, usage: TokenUsage | None = None
    ) -> None:
        super().__init__(message, usage=usage)
        self.status_code = status_code


class LLMRateLimitedError(LLMUpstreamError):
    error_type = "upstream_rate_limited"


class LLMOutputValidationError(LLMError):
    error_type = "invalid_output"


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token) for providers that omit usage."""
    return math.ceil(len(text) / _CHARS_PER_TOKEN)


def estimate_usage(messages: Sequence[ChatMessage], output: str) -> TokenUsage:
    return TokenUsage(
        input_tokens=sum(estimate_tokens(message.content) for message in messages),
        output_tokens=estimate_tokens(output),
    )


def estimate_cost_usd(usage: TokenUsage, pricing: ModelPricing | None) -> Decimal | None:
    """Estimated USD cost rounded to the nano-dollar, or ``None`` when the model has no price."""
    if pricing is None:
        return None
    cost = (
        usage.input_tokens * pricing.input_per_million
        + usage.output_tokens * pricing.output_per_million
    ) / _TOKENS_PER_MILLION
    return cost.quantize(_NANO_USD, rounding=ROUND_HALF_UP)


def is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code <= 599


def _as_float(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def parse_retry_after(headers: httpx.Headers) -> float | None:
    """Seconds to wait according to ``retry-after-ms`` or ``Retry-After`` (seconds or a date)."""
    milliseconds = _as_float(headers.get("retry-after-ms", ""))
    if milliseconds is not None:
        return max(0.0, milliseconds / 1000)
    value = headers.get("retry-after")
    if not value:
        return None
    seconds = _as_float(value)
    if seconds is None:
        try:
            moment = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        seconds = (moment - datetime.now(UTC)).total_seconds()
    return max(0.0, seconds)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded exponential backoff with full jitter. ``max_retries`` excludes the first try."""

    max_retries: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0

    def delay(
        self, retry_number: int, rng: random.Random, retry_after: float | None = None
    ) -> float:
        """Seconds to wait before retry ``retry_number`` (1-based)."""
        if retry_after is not None and retry_after <= self.max_delay_seconds:
            # Honour the server's hint, plus jitter so clients do not retry in lockstep.
            jitter = rng.uniform(0, self.base_delay_seconds)
            return min(self.max_delay_seconds, retry_after + jitter)
        ceiling = min(self.max_delay_seconds, self.base_delay_seconds * 2 ** (retry_number - 1))
        return rng.uniform(0, ceiling)


class OpenAICompatibleProvider:
    """Chat Completions client for OpenAI and compatible servers (vLLM, Ollama, LiteLLM...).

    Uses the application's shared ``httpx.AsyncClient`` with per-request timeouts and retries
    429/5xx responses and transport errors up to ``retry_policy.max_retries`` times.
    """

    name = "openai"

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        base_url: str,
        api_key: str | None,
        timeout: httpx.Timeout,
        retry_policy: RetryPolicy,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._client = http_client
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout = timeout
        self._retry_policy = retry_policy
        self._sleep = sleep
        self._rng = rng or random.Random()  # noqa: S311 - backoff jitter, not cryptography

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "max_completion_tokens": request.max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": request.output_schema_name,
                    "schema": request.output_schema,
                    # Strict mode rejects some JSON Schema keywords; output is validated locally.
                    "strict": False,
                },
            },
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
        response = await self._post_with_retries(payload)
        return _parse_chat_completion(response)

    async def _post_with_retries(self, payload: Mapping[str, Any]) -> httpx.Response:
        max_attempts = self._retry_policy.max_retries + 1
        attempt = 0
        while True:
            attempt += 1
            retry_after: float | None = None
            try:
                response = await self._client.post(
                    self._url, json=payload, headers=self._headers, timeout=self._timeout
                )
            except httpx.TimeoutException as exc:
                if attempt >= max_attempts:
                    raise LLMTimeoutError(
                        f"LLM request timed out after {attempt} attempt(s)"
                    ) from exc
                reason = type(exc).__name__
            except httpx.TransportError as exc:
                if attempt >= max_attempts:
                    raise LLMUpstreamError(
                        f"LLM transport error after {attempt} attempt(s): {type(exc).__name__}"
                    ) from exc
                reason = type(exc).__name__
            else:
                if response.is_success:
                    return response
                if not is_retryable_status(response.status_code) or attempt >= max_attempts:
                    raise _status_error(response, attempt)
                reason = f"HTTP {response.status_code}"
                retry_after = parse_retry_after(response.headers)

            delay = self._retry_policy.delay(attempt, self._rng, retry_after)
            logger.warning(
                "Retrying LLM request",
                extra={
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "retry_in_seconds": round(delay, 3),
                    "reason": reason,
                },
            )
            await self._sleep(delay)


def _status_error(response: httpx.Response, attempts: int) -> LLMUpstreamError:
    logger.warning(
        "LLM provider returned an error",
        extra={
            "status_code": response.status_code,
            "attempts": attempts,
            "body": response.text[:300],
        },
    )
    error_class = LLMRateLimitedError if response.status_code == 429 else LLMUpstreamError
    return error_class(
        f"LLM provider returned HTTP {response.status_code} after {attempts} attempt(s)",
        status_code=response.status_code,
    )


def _parse_usage(raw: object) -> TokenUsage | None:
    if not isinstance(raw, dict):
        return None
    input_tokens, output_tokens = raw.get("prompt_tokens"), raw.get("completion_tokens")
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)
    return None


def _parse_chat_completion(response: httpx.Response) -> ProviderResponse:
    try:
        data = response.json()
        message = data["choices"][0]["message"]
        content = message.get("content")
        refusal = message.get("refusal")
        finish_reason = data["choices"][0].get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise LLMUpstreamError(
            "LLM provider returned a malformed response", status_code=response.status_code
        ) from exc

    usage = _parse_usage(data.get("usage"))
    if not isinstance(content, str) or not content:
        reason = "refused the request" if refusal else "returned no content"
        raise LLMOutputValidationError(f"The model {reason}", usage=usage)
    return ProviderResponse(
        content=content,
        usage=usage,
        response_model=data.get("model") if isinstance(data.get("model"), str) else None,
        response_id=data.get("id") if isinstance(data.get("id"), str) else None,
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
    )


def _example_from_schema(schema: Mapping[str, Any], defs: Mapping[str, Any], text: str) -> Any:
    """Smallest value satisfying common JSON Schema constraints; strings echo ``text``."""
    if "$ref" in schema:
        return _example_from_schema(defs[schema["$ref"].rsplit("/", 1)[-1]], defs, text)
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    for keyword in ("anyOf", "oneOf", "allOf"):
        if options := schema.get(keyword):
            option = next((o for o in options if o.get("type") != "null"), options[0])
            return _example_from_schema(option, defs, text)
    match schema.get("type"):
        case "object":
            properties: Mapping[str, Any] = schema.get("properties", {})
            return {name: _example_from_schema(s, defs, text) for name, s in properties.items()}
        case "array":
            count = max(schema.get("minItems", 0), 1)
            count = min(count, schema.get("maxItems", count))
            return [_example_from_schema(schema.get("items", {}), defs, text) for _ in range(count)]
        case "string":
            value = f"Echo: {text}"[: schema.get("maxLength", 200)]
            return value.ljust(schema.get("minLength", 0), ".")
        case "integer" | "number":
            return schema.get("maximum", schema.get("minimum", 0))
        case "boolean":
            return True
        case _:
            return None


class FakeLLMProvider:
    """Deterministic offline provider for local development, demos and tests.

    Builds the smallest object that satisfies the requested JSON schema, echoing the last user
    message into string fields, so structured-output endpoints work without network access.
    """

    name = "fake"

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        prompt = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        defs: Mapping[str, Any] = request.output_schema.get("$defs", {})
        content = json.dumps(_example_from_schema(request.output_schema, defs, prompt))
        return ProviderResponse(
            content=content,
            usage=estimate_usage(request.messages, content),
            response_model=request.model,
            response_id=f"fake-{hashlib.sha256(content.encode()).hexdigest()[:12]}",
            finish_reason="stop",
        )


@dataclass(frozen=True, slots=True)
class StructuredCompletion[T: BaseModel]:
    output: T
    model: str
    usage: TokenUsage
    estimated_cost_usd: Decimal | None
    response_id: str | None = None
    finish_reason: str | None = None


@functools.cache
def _json_schema(output_type: type[BaseModel]) -> dict[str, Any]:
    return output_type.model_json_schema()


def _set_usage_attributes(span: Span, usage: TokenUsage) -> None:
    span.set_attribute(GEN_AI_USAGE_INPUT_TOKENS, usage.input_tokens)
    span.set_attribute(GEN_AI_USAGE_OUTPUT_TOKENS, usage.output_tokens)


class LLMService:
    """Structured completions with GenAI tracing, Pydantic validation and cost accounting."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        tracer: Tracer,
        default_model: str,
        pricing: Mapping[str, ModelPricing],
        reasoning_effort: str | None = None,
    ) -> None:
        self._provider = provider
        self._tracer = tracer
        self._default_model = default_model
        self._pricing = dict(pricing)
        self._reasoning_effort = reasoning_effort

    @property
    def provider_name(self) -> str:
        return self._provider.name

    def estimate_cost(self, model: str, usage: TokenUsage) -> Decimal | None:
        return estimate_cost_usd(usage, self._pricing.get(model))

    async def complete_structured[T: BaseModel](
        self,
        messages: Sequence[ChatMessage],
        output_type: type[T],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 2048,
    ) -> StructuredCompletion[T]:
        """Ask the model for JSON matching ``output_type`` and validate it.

        Raises ``LLMOutputValidationError`` (with token usage attached) when the output does not
        validate, and other ``LLMError`` subclasses for timeouts and upstream failures.
        """
        model = model or self._default_model
        request = ProviderRequest(
            model=model,
            messages=tuple(messages),
            max_output_tokens=max_output_tokens,
            output_schema_name=output_type.__name__,
            output_schema=_json_schema(output_type),
            temperature=temperature,
            reasoning_effort=self._reasoning_effort,
        )
        attributes: dict[str, AttributeValue] = {
            GEN_AI_OPERATION_NAME: "chat",
            GEN_AI_SYSTEM: self._provider.name,
            GEN_AI_PROVIDER_NAME: self._provider.name,
            GEN_AI_REQUEST_MODEL: model,
            GEN_AI_REQUEST_MAX_TOKENS: max_output_tokens,
            GEN_AI_OUTPUT_TYPE: "json",
        }
        if temperature is not None:
            attributes[GEN_AI_REQUEST_TEMPERATURE] = temperature

        with self._tracer.start_as_current_span(
            f"chat {model}", kind=SpanKind.CLIENT, attributes=attributes
        ) as span:
            try:
                response = await self._provider.generate(request)
                usage = response.usage or estimate_usage(request.messages, response.content)
                _set_usage_attributes(span, usage)
                if response.response_model:
                    span.set_attribute(GEN_AI_RESPONSE_MODEL, response.response_model)
                if response.response_id:
                    span.set_attribute(GEN_AI_RESPONSE_ID, response.response_id)
                if response.finish_reason:
                    span.set_attribute(GEN_AI_RESPONSE_FINISH_REASONS, [response.finish_reason])
                try:
                    output = output_type.model_validate_json(response.content)
                except ValidationError as exc:
                    logger.warning(
                        "Model output failed schema validation",
                        extra={
                            "output_type": output_type.__name__,
                            "errors": exc.errors(include_input=False, include_url=False),
                        },
                    )
                    raise LLMOutputValidationError(
                        f"Model output failed {output_type.__name__} validation "
                        f"with {exc.error_count()} error(s)",
                        usage=usage,
                    ) from exc
            except LLMError as exc:
                span.set_attribute(ERROR_TYPE, exc.error_type)
                if exc.usage is not None:
                    _set_usage_attributes(span, exc.usage)
                raise

        return StructuredCompletion(
            output=output,
            model=model,
            usage=usage,
            estimated_cost_usd=self.estimate_cost(model, usage),
            response_id=response.response_id,
            finish_reason=response.finish_reason,
        )


def build_llm_provider(settings: Settings, http_client: httpx.AsyncClient) -> LLMProvider:
    """Provider selected by ``LLM_PROVIDER``, sharing the application's HTTP client."""
    if settings.llm_provider == "fake":
        return FakeLLMProvider()
    connect = settings.llm_connect_timeout_seconds
    return OpenAICompatibleProvider(
        http_client,
        base_url=str(settings.llm_base_url),
        api_key=settings.llm_api_key.get_secret_value() if settings.llm_api_key else None,
        timeout=httpx.Timeout(
            connect=connect, read=settings.llm_read_timeout_seconds, write=connect, pool=connect
        ),
        retry_policy=RetryPolicy(
            max_retries=settings.llm_max_retries,
            base_delay_seconds=settings.llm_retry_base_delay_seconds,
            max_delay_seconds=settings.llm_retry_max_delay_seconds,
        ),
    )
