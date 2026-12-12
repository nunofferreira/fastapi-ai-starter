"""Test doubles and helpers shared by unit and integration tests."""

import json
from collections import deque
from typing import Any, Final

from fastapi import FastAPI
from sqlalchemy import select

from app.api.deps import AppResources
from app.db.models import RequestAuditLog
from app.services.llm import FakeLLMProvider, ProviderRequest, ProviderResponse, TokenUsage

API_KEY: Final = "test-key-primary-0123456789"
OTHER_API_KEY: Final = "test-key-secondary-0123456789"
AUTH: Final = {"X-API-Key": API_KEY}
TEST_MODEL: Final = "test-model"
LARGE_MODEL: Final = "test-model-large"


class ScriptedLLMProvider:
    """Deterministic fake: replays queued responses or errors, then behaves like FakeLLMProvider.

    Every request is recorded so tests can assert on what the service sent to the model.
    """

    name = "fake"

    def __init__(self) -> None:
        self._fallback = FakeLLMProvider()
        self._script: deque[ProviderResponse | Exception] = deque()
        self.requests: list[ProviderRequest] = []

    def enqueue(self, *outcomes: ProviderResponse | Exception) -> None:
        self._script.extend(outcomes)

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        if not self._script:
            return await self._fallback.generate(request)
        outcome = self._script.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def answer_response(
    *, input_tokens: int = 1_000, output_tokens: int = 500, **overrides: Any
) -> ProviderResponse:
    """A provider response carrying a valid ``StructuredAnswer`` and the given token usage."""
    answer = {
        "answer": "FastAPI is a modern, async Python web framework.",
        "confidence": 0.9,
        "key_points": ["Type hints drive validation", "Built on Starlette"],
    } | overrides
    return ProviderResponse(
        content=json.dumps(answer),
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        response_model=f"{TEST_MODEL}-2026-12-01",
        response_id="resp_123",
        finish_reason="stop",
    )


def resources_of(app: FastAPI) -> AppResources:
    resources = app.state.resources
    assert isinstance(resources, AppResources)
    return resources


async def audit_rows(app: FastAPI) -> list[RequestAuditLog]:
    async with resources_of(app).session_factory() as session:
        return list(await session.scalars(select(RequestAuditLog).order_by(RequestAuditLog.id)))
