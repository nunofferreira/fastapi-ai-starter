from pathlib import Path

import httpx

from app.core.config import Settings
from app.main import create_app
from app.services.llm import FakeLLMProvider


async def test_liveness_probe(client: httpx.AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_readiness_probe_checks_the_database(client: httpx.AsyncClient) -> None:
    response = await client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"database": "ok"}}


async def test_readiness_probe_fails_when_the_database_is_unreachable(
    settings: Settings, tmp_path: Path
) -> None:
    unreachable = (tmp_path / "missing-directory" / "app.db").as_posix()
    broken = settings.model_copy(update={"database_url": f"sqlite+aiosqlite:///{unreachable}"})
    app = create_app(broken, llm_provider=FakeLLMProvider())

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "checks": {"database": "error"}}
