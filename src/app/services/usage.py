"""Persist request audit records and aggregate usage and cost per API key."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal

from sqlalchemy import ColumnElement, case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import RequestAuditLog, nano_usd_to_usd, usd_to_nano_usd
from app.services.llm import TokenUsage

AuditStatus = Literal["success", "error"]


async def record_request(
    session: AsyncSession,
    *,
    request_id: str,
    api_key_id: str,
    endpoint: str,
    provider: str,
    model: str,
    status: AuditStatus,
    latency_ms: int,
    usage: TokenUsage | None = None,
    estimated_cost_usd: Decimal | None = None,
    error_type: str | None = None,
) -> RequestAuditLog:
    entry = RequestAuditLog(
        request_id=request_id,
        api_key_id=api_key_id,
        endpoint=endpoint,
        provider=provider,
        model=model,
        status=status,
        error_type=error_type,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
        latency_ms=latency_ms,
        estimated_cost_nano_usd=(
            None if estimated_cost_usd is None else usd_to_nano_usd(estimated_cost_usd)
        ),
    )
    session.add(entry)
    await session.commit()
    return entry


@dataclass(frozen=True, slots=True)
class UsageFilter:
    """Usage owned by ``api_key_id``, optionally limited to ``[start, end)`` and one model."""

    api_key_id: str
    start: datetime | None = None
    end: datetime | None = None
    model: str | None = None

    def conditions(self) -> list[ColumnElement[bool]]:
        conditions: list[ColumnElement[bool]] = [RequestAuditLog.api_key_id == self.api_key_id]
        if self.start is not None:
            conditions.append(RequestAuditLog.created_at >= self.start)
        if self.end is not None:
            conditions.append(RequestAuditLog.created_at < self.end)
        if self.model is not None:
            conditions.append(RequestAuditLog.model == self.model)
        return conditions


@dataclass(frozen=True, slots=True)
class ModelUsage:
    model: str
    requests: int
    failed_requests: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: Decimal


async def usage_by_model(session: AsyncSession, usage_filter: UsageFilter) -> list[ModelUsage]:
    failed = func.sum(case((RequestAuditLog.status == "error", 1), else_=0))
    statement = (
        select(
            RequestAuditLog.model,
            func.count(),
            func.coalesce(failed, 0),
            func.coalesce(func.sum(RequestAuditLog.input_tokens), 0),
            func.coalesce(func.sum(RequestAuditLog.output_tokens), 0),
            func.coalesce(func.sum(RequestAuditLog.estimated_cost_nano_usd), 0),
        )
        .where(*usage_filter.conditions())
        .group_by(RequestAuditLog.model)
        .order_by(func.count().desc(), RequestAuditLog.model)
    )
    rows = await session.execute(statement)
    # int(): PostgreSQL returns NUMERIC for SUM(BIGINT), which asyncpg maps to Decimal.
    return [
        ModelUsage(
            model=model,
            requests=int(requests),
            failed_requests=int(failed_requests),
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            estimated_cost_usd=nano_usd_to_usd(int(cost_nano_usd)),
        )
        for model, requests, failed_requests, input_tokens, output_tokens, cost_nano_usd in rows
    ]


async def list_requests(
    session: AsyncSession, usage_filter: UsageFilter, *, limit: int, offset: int
) -> list[RequestAuditLog]:
    """Newest first; ``id`` breaks ties between rows created in the same instant."""
    statement = (
        select(RequestAuditLog)
        .where(*usage_filter.conditions())
        .order_by(RequestAuditLog.created_at.desc(), RequestAuditLog.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(await session.scalars(statement))
