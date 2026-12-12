"""Application factory.

Run with ``uvicorn app.main:create_app --factory``. Settings come from the environment (and an
optional ``.env`` file) unless a ``Settings`` instance is passed in.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI
from opentelemetry.sdk.trace.export import SpanExporter

from app import __version__
from app.api.deps import AppResources
from app.api.v1 import health
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.security import install_security
from app.core.telemetry import (
    RequestContextMiddleware,
    configure_logging,
    create_tracer_provider,
    is_probe,
    start_span_export,
)
from app.db.session import build_engine, build_session_factory
from app.services.llm import LLMProvider, LLMService, build_llm_provider

logger = logging.getLogger(__name__)

DESCRIPTION = (
    "Structured LLM completions with API key auth, per-key rate limiting, request auditing "
    "with token and cost accounting, and OpenTelemetry GenAI tracing."
)


def create_app(
    settings: Settings | None = None,
    *,
    llm_provider: LLMProvider | None = None,
    span_exporter: SpanExporter | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    ``llm_provider`` overrides the provider selected by ``LLM_PROVIDER`` and ``span_exporter``
    overrides ``OTEL_TRACES_EXPORTER``; both exist for tests and custom wiring.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    tracer_provider = create_tracer_provider(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Resources are released in reverse order: database, HTTP client, then the tracer
        # provider, whose shutdown flushes any spans still buffered for export.
        async with AsyncExitStack() as stack:
            start_span_export(tracer_provider, settings, span_exporter)
            stack.callback(tracer_provider.shutdown)
            tracer = tracer_provider.get_tracer("app", __version__)

            http_client = await stack.enter_async_context(
                httpx.AsyncClient(
                    timeout=httpx.Timeout(10.0, connect=5.0),
                    limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
                    headers={"User-Agent": f"{settings.app_name}/{__version__}"},
                )
            )

            engine = build_engine(settings)
            stack.push_async_callback(engine.dispose)

            llm = LLMService(
                llm_provider or build_llm_provider(settings, http_client),
                tracer=tracer,
                default_model=settings.llm_model,
                pricing=settings.llm_pricing,
                reasoning_effort=settings.llm_reasoning_effort,
            )
            app.state.resources = AppResources(
                settings=settings,
                http_client=http_client,
                engine=engine,
                session_factory=build_session_factory(engine),
                llm=llm,
            )
            logger.info(
                "Application started",
                extra={
                    "environment": settings.environment,
                    "llm_provider": llm.provider_name,
                    "llm_model": settings.llm_model,
                    "database_backend": engine.url.get_backend_name(),
                },
            )
            try:
                yield
            finally:
                logger.info("Application shutting down")
                del app.state.resources

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
        openapi_url=None if settings.is_production else "/openapi.json",
        max_body_size=settings.max_request_body_bytes,
        # FastAPI's native instrumentation creates the HTTP server spans with this provider.
        telemetry={"tracer_provider": tracer_provider, "exclude": is_probe},
    )
    app.add_middleware(RequestContextMiddleware)
    install_security(app, settings)
    app.include_router(health.router)
    app.include_router(api_router)
    return app
