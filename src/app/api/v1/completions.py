"""``POST /v1/completions``: authenticated, rate-limited structured completions with auditing."""

import time
import uuid
from decimal import Decimal
from typing import Any, Final

from fastapi import APIRouter, HTTPException, Request, status

from app.api.deps import LLMServiceDep, SessionDep, SettingsDep
from app.api.v1.schemas import (
    CompletionRequest,
    CompletionResponse,
    StructuredAnswer,
    TokenUsageInfo,
)
from app.core.security import RateLimitedPrincipal
from app.core.telemetry import get_request_id
from app.services.llm import (
    ChatMessage,
    LLMError,
    LLMOutputValidationError,
    LLMRateLimitedError,
    LLMTimeoutError,
    TokenUsage,
)
from app.services.usage import AuditStatus, record_request

router = APIRouter(tags=["completions"])

SYSTEM_PROMPT: Final = (
    "You are a precise assistant. Reply with a single JSON object matching the provided schema: "
    '"answer" (string), "confidence" (number from 0 to 1) and "key_points" (array of at most '
    "10 strings). Do not add other keys or any text outside the JSON object."
)

_ERROR_RESPONSES: Final[dict[int | str, dict[str, Any]]] = {
    401: {"description": "Missing or invalid API key"},
    422: {"description": "Invalid request body or model not allowed"},
    429: {"description": "Per-key rate limit exceeded; see the Retry-After header"},
    502: {"description": "The model provider failed or returned invalid output"},
    503: {"description": "The model provider is rate limiting this service"},
    504: {"description": "The model provider did not respond in time"},
}


def _http_error(exc: LLMError) -> HTTPException:
    if isinstance(exc, LLMTimeoutError):
        return HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT, "The language model did not respond in time"
        )
    if isinstance(exc, LLMRateLimitedError):
        return HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The language model provider is rate limiting requests; retry later",
        )
    if isinstance(exc, LLMOutputValidationError):
        return HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "The language model returned output that failed schema validation",
        )
    return HTTPException(
        status.HTTP_502_BAD_GATEWAY, "The language model provider returned an error"
    )


@router.post("/completions", summary="Structured completion", responses=_ERROR_RESPONSES)
async def create_completion(
    body: CompletionRequest,
    request: Request,
    principal: RateLimitedPrincipal,
    session: SessionDep,
    llm: LLMServiceDep,
    settings: SettingsDep,
) -> CompletionResponse:
    """Answer ``prompt`` as a validated ``StructuredAnswer`` and audit tokens, latency and cost.

    Failed calls are audited too, including the tokens consumed by output that failed validation.
    """
    model = body.model or settings.llm_model
    if model not in settings.allowed_models:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"Model '{model}' is not allowed"
        )

    messages = [ChatMessage("system", SYSTEM_PROMPT)]
    if body.system_prompt:
        messages.append(ChatMessage("system", body.system_prompt))
    messages.append(ChatMessage("user", body.prompt))

    request_id = get_request_id() or uuid.uuid4().hex
    started = time.perf_counter()

    async def audit(
        outcome: AuditStatus,
        usage: TokenUsage | None,
        cost: Decimal | None,
        error_type: str | None = None,
    ) -> int:
        latency_ms = round((time.perf_counter() - started) * 1000)
        await record_request(
            session,
            request_id=request_id,
            api_key_id=principal.key_id,
            endpoint=request.url.path,
            provider=llm.provider_name,
            model=model,
            status=outcome,
            latency_ms=latency_ms,
            usage=usage,
            estimated_cost_usd=cost,
            error_type=error_type,
        )
        return latency_ms

    try:
        result = await llm.complete_structured(
            messages,
            StructuredAnswer,
            model=model,
            temperature=body.temperature,
            max_output_tokens=body.max_output_tokens,
        )
    except LLMError as exc:
        cost = llm.estimate_cost(model, exc.usage) if exc.usage else None
        await audit("error", exc.usage, cost, exc.error_type)
        raise _http_error(exc) from exc

    latency_ms = await audit("success", result.usage, result.estimated_cost_usd)
    return CompletionResponse(
        request_id=request_id,
        model=result.model,
        output=result.output,
        usage=TokenUsageInfo(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            total_tokens=result.usage.total_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
        ),
        latency_ms=latency_ms,
    )
