from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from app.core.security import key_fingerprint
from app.db.models import RequestAuditLog
from tests.support import (
    API_KEY,
    AUTH,
    LARGE_MODEL,
    OTHER_API_KEY,
    TEST_MODEL,
    ScriptedLLMProvider,
    answer_response,
    resources_of,
)

URL = "/v1/usage"
T0 = datetime(2026, 12, 1, tzinfo=UTC)


async def seed(app: FastAPI, *rows: dict[str, Any]) -> None:
    async with resources_of(app).session_factory() as session:
        for index, row in enumerate(rows):
            values: dict[str, Any] = {
                "request_id": f"r{index}",
                "api_key_id": key_fingerprint(API_KEY),
                "endpoint": "/v1/completions",
                "provider": "fake",
                "model": TEST_MODEL,
                "status": "success",
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_ms": 10,
                "estimated_cost_nano_usd": 0,
                "created_at": T0 + timedelta(hours=index),
            } | row
            session.add(RequestAuditLog(**values))
        await session.commit()


async def test_usage_summarises_only_the_callers_own_requests(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    await seed(
        app,
        {"input_tokens": 100, "output_tokens": 50, "estimated_cost_nano_usd": 1_000},
        {"input_tokens": 10, "output_tokens": 5, "estimated_cost_nano_usd": 100, "status": "error"},
        {
            "model": LARGE_MODEL,
            "input_tokens": 1_000,
            "output_tokens": 500,
            "estimated_cost_nano_usd": 20_000,
        },
        {"api_key_id": key_fingerprint(OTHER_API_KEY), "input_tokens": 999},
    )

    response = await client.get(URL, headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert body["summary"] == {
        "requests": 3,
        "failed_requests": 1,
        "input_tokens": 1_110,
        "output_tokens": 555,
        "estimated_cost_usd": "0.000021100",
        "by_model": [
            {
                "model": TEST_MODEL,
                "requests": 2,
                "failed_requests": 1,
                "input_tokens": 110,
                "output_tokens": 55,
                "estimated_cost_usd": "0.000001100",
            },
            {
                "model": LARGE_MODEL,
                "requests": 1,
                "failed_requests": 0,
                "input_tokens": 1_000,
                "output_tokens": 500,
                "estimated_cost_usd": "0.000020000",
            },
        ],
    }
    assert [item["request_id"] for item in body["items"]] == ["r2", "r1", "r0"]
    assert body["items"][0]["created_at"] == "2026-12-01T02:00:00Z"
    assert (body["total"], body["next_offset"]) == (3, None)


async def test_usage_supports_pagination_and_filters(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    await seed(app, *({"model": LARGE_MODEL if i % 2 else TEST_MODEL} for i in range(5)))

    page = await client.get(URL, params={"limit": 2, "offset": 2}, headers=AUTH)
    filtered = await client.get(
        URL,
        params={
            "model": LARGE_MODEL,
            "start": (T0 + timedelta(hours=1)).isoformat(),
            "end": (T0 + timedelta(hours=3)).isoformat(),
        },
        headers=AUTH,
    )

    assert [item["request_id"] for item in page.json()["items"]] == ["r2", "r1"]
    assert (page.json()["total"], page.json()["next_offset"]) == (5, 4)
    assert [item["request_id"] for item in filtered.json()["items"]] == ["r1"]


async def test_completions_show_up_in_usage(
    client: httpx.AsyncClient, llm_provider: ScriptedLLMProvider
) -> None:
    llm_provider.enqueue(answer_response(input_tokens=2_000, output_tokens=1_000))
    completion = await client.post("/v1/completions", json={"prompt": "hi"}, headers=AUTH)

    usage = (await client.get(URL, headers=AUTH)).json()

    assert usage["summary"]["estimated_cost_usd"] == "0.004000000"
    assert usage["items"][0]["request_id"] == completion.json()["request_id"]


@pytest.mark.parametrize(
    "params",
    [
        {"page": "2"},
        {"limit": "0"},
        {"start": "2026-12-02T00:00:00Z", "end": "2026-12-01T00:00:00Z"},
        {"start": "2026-12-01T00:00:00"},
    ],
)
async def test_invalid_usage_queries_are_rejected(
    client: httpx.AsyncClient, params: dict[str, str]
) -> None:
    response = await client.get(URL, params=params, headers=AUTH)

    assert response.status_code == 422


async def test_usage_requires_an_api_key(client: httpx.AsyncClient) -> None:
    response = await client.get(URL)

    assert response.status_code == 401
