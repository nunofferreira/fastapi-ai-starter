"""Request-scoped dependencies backed by resources opened in the application lifespan."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

import httpx
from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.services.llm import LLMService


@dataclass(frozen=True, slots=True)
class AppResources:
    """Long-lived objects created at startup and closed at shutdown."""

    settings: Settings
    http_client: httpx.AsyncClient
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    llm: LLMService


async def get_resources(request: Request) -> AppResources:
    resources = getattr(request.app.state, "resources", None)
    if not isinstance(resources, AppResources):
        raise RuntimeError("Application resources are not initialised; is the lifespan running?")
    return resources


ResourcesDep = Annotated[AppResources, Depends(get_resources)]


async def get_app_settings(resources: ResourcesDep) -> Settings:
    return resources.settings


async def get_llm_service(resources: ResourcesDep) -> LLMService:
    return resources.llm


async def get_session(resources: ResourcesDep) -> AsyncIterator[AsyncSession]:
    async with resources.session_factory() as session:
        yield session


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
LLMServiceDep = Annotated[LLMService, Depends(get_llm_service)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]
