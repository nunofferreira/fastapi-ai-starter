"""Aggregates the versioned v1 routers under the ``/v1`` prefix."""

from fastapi import APIRouter

from app.api.v1 import completions, usage

api_router = APIRouter(prefix="/v1")
api_router.include_router(completions.router)
api_router.include_router(usage.router)
