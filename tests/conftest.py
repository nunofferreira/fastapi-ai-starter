"""Fixtures: an app on a throwaway SQLite database with a scripted, offline LLM provider."""

from collections.abc import AsyncIterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from app.core.config import ModelPricing, Settings
from app.db.base import Base
from app.main import create_app
from tests.support import (
    API_KEY,
    LARGE_MODEL,
    OTHER_API_KEY,
    TEST_MODEL,
    ScriptedLLMProvider,
    resources_of,
)


@pytest.fixture
def settings(request: pytest.FixtureRequest, tmp_path: Path) -> Settings:
    """Test settings; override fields per test with ``@pytest.mark.settings(field=value)``."""
    marker = request.node.get_closest_marker("settings")
    overrides: dict[str, Any] = dict(marker.kwargs) if marker else {}
    values: dict[str, Any] = {
        "environment": "test",
        "database_url": f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}",
        "api_keys": [SecretStr(API_KEY), SecretStr(OTHER_API_KEY)],
        "llm_provider": "fake",
        "llm_model": TEST_MODEL,
        "llm_pricing": {
            TEST_MODEL: ModelPricing(
                input_per_million=Decimal("1.00"), output_per_million=Decimal("2.00")
            ),
            LARGE_MODEL: ModelPricing(
                input_per_million=Decimal("10.00"), output_per_million=Decimal("20.00")
            ),
        },
    }
    return Settings(_env_file=None, **(values | overrides))


@pytest.fixture
def span_exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def llm_provider() -> ScriptedLLMProvider:
    return ScriptedLLMProvider()


@pytest.fixture
async def app(
    settings: Settings, llm_provider: ScriptedLLMProvider, span_exporter: InMemorySpanExporter
) -> AsyncIterator[FastAPI]:
    application = create_app(settings, llm_provider=llm_provider, span_exporter=span_exporter)
    # httpx.ASGITransport does not send lifespan events, so run the lifespan explicitly.
    async with application.router.lifespan_context(application):
        async with resources_of(application).engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        yield application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as test_client:
        yield test_client
