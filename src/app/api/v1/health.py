"""Liveness and readiness probes, served at the root rather than under /v1."""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Response, status
from pydantic import BaseModel

from app.api.deps import ResourcesDep
from app.db.session import ping

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


class HealthStatus(BaseModel):
    status: Literal["ok"]


class ReadinessStatus(BaseModel):
    status: Literal["ready", "unavailable"]
    checks: dict[str, Literal["ok", "error"]]


@router.get("/healthz", summary="Liveness probe")
async def healthz() -> HealthStatus:
    """The process is up. Deliberately checks no dependencies, so it never flaps."""
    return HealthStatus(status="ok")


@router.get(
    "/readyz",
    summary="Readiness probe",
    responses={503: {"model": ReadinessStatus, "description": "A dependency is unavailable"}},
)
async def readyz(resources: ResourcesDep, response: Response) -> ReadinessStatus:
    """Ready for traffic: the database answers within ``READINESS_TIMEOUT_SECONDS``."""
    try:
        async with asyncio.timeout(resources.settings.readiness_timeout_seconds):
            await ping(resources.engine)
    except Exception:
        logger.warning("Readiness check failed: database unavailable", exc_info=True)
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessStatus(status="unavailable", checks={"database": "error"})
    return ReadinessStatus(status="ready", checks={"database": "ok"})
