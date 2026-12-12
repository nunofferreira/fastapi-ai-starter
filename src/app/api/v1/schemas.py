"""Request and response models for the v1 API. Request models reject unknown fields."""

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)


def _format_usd(amount: Decimal) -> str:
    return format(amount, "f")


# Decimal amounts are serialised as fixed-point strings so no precision is lost in JSON.
USD = Annotated[Decimal, PlainSerializer(_format_usd, return_type=str, when_used="json")]


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=32_000, description="The user prompt.")
    system_prompt: str | None = Field(
        default=None,
        max_length=8_000,
        description="Extra instructions added after the built-in system prompt.",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Model override; must be one of the server's allowed models.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. Omitted by default because reasoning models reject it.",
    )
    max_output_tokens: int = Field(
        default=2048,
        ge=1,
        le=32_768,
        description="Upper bound on generated tokens, including reasoning tokens.",
    )


class StructuredAnswer(BaseModel):
    """The JSON object the model must return; unknown keys fail validation."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1, description="A direct answer to the prompt.")
    confidence: float = Field(ge=0.0, le=1.0, description="Self-reported confidence from 0 to 1.")
    key_points: list[str] = Field(
        max_length=10, description="Supporting points, most important first."
    )


class TokenUsageInfo(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: USD | None


class CompletionResponse(BaseModel):
    request_id: str
    model: str
    output: StructuredAnswer
    usage: TokenUsageInfo
    latency_ms: int


class UsageQuery(BaseModel):
    """Query string of ``GET /v1/usage``; unknown parameters are rejected."""

    model_config = ConfigDict(extra="forbid")

    start: AwareDatetime | None = Field(
        default=None, description="Inclusive lower bound, ISO 8601 with a timezone."
    )
    end: AwareDatetime | None = Field(
        default=None, description="Exclusive upper bound, ISO 8601 with a timezone."
    )
    model: str | None = Field(default=None, min_length=1, max_length=128)
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("start must be earlier than end")
        return self


class UsageRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    request_id: str
    created_at: datetime
    endpoint: str
    provider: str
    model: str
    status: Literal["success", "error"]
    error_type: str | None
    input_tokens: int
    output_tokens: int
    latency_ms: int
    estimated_cost_usd: USD | None


class ModelUsageSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model: str
    requests: int
    failed_requests: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: USD


class UsageSummary(BaseModel):
    requests: int
    failed_requests: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: USD
    by_model: list[ModelUsageSummary]


class UsageResponse(BaseModel):
    summary: UsageSummary
    items: list[UsageRecord]
    total: int
    limit: int
    offset: int
    next_offset: int | None
