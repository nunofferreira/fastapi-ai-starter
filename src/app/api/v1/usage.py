"""``GET /v1/usage``: the caller's request history with token and cost totals."""

from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import SessionDep
from app.api.v1.schemas import (
    ModelUsageSummary,
    UsageQuery,
    UsageRecord,
    UsageResponse,
    UsageSummary,
)
from app.core.security import AuthenticatedPrincipal
from app.db.models import nano_usd_to_usd
from app.services.usage import UsageFilter, list_requests, usage_by_model

router = APIRouter(tags=["usage"])


@router.get(
    "/usage",
    summary="Usage and cost summary",
    responses={401: {"description": "Missing or invalid API key"}},
)
async def get_usage(
    query: Annotated[UsageQuery, Query()],
    principal: AuthenticatedPrincipal,
    session: SessionDep,
) -> UsageResponse:
    """Per-model totals plus one page of requests, newest first.

    Callers only ever see usage recorded for their own API key.
    """
    usage_filter = UsageFilter(
        api_key_id=principal.key_id, start=query.start, end=query.end, model=query.model
    )
    by_model = await usage_by_model(session, usage_filter)
    items = await list_requests(session, usage_filter, limit=query.limit, offset=query.offset)

    total = sum(row.requests for row in by_model)
    summary = UsageSummary(
        requests=total,
        failed_requests=sum(row.failed_requests for row in by_model),
        input_tokens=sum(row.input_tokens for row in by_model),
        output_tokens=sum(row.output_tokens for row in by_model),
        estimated_cost_usd=sum((row.estimated_cost_usd for row in by_model), nano_usd_to_usd(0)),
        by_model=[ModelUsageSummary.model_validate(row) for row in by_model],
    )
    end_of_page = query.offset + len(items)
    return UsageResponse(
        summary=summary,
        items=[UsageRecord.model_validate(item) for item in items],
        total=total,
        limit=query.limit,
        offset=query.offset,
        next_offset=end_of_page if end_of_page < total else None,
    )
