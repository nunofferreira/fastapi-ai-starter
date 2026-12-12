"""ORM models."""

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from sqlalchemy import BigInteger, CheckConstraint, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UTCDateTime, utc_now


def usd_to_nano_usd(amount: Decimal) -> int:
    """Convert USD to integer nano-dollars, rounding half up to the nearest nano-dollar."""
    return int(amount.scaleb(9).to_integral_value(rounding=ROUND_HALF_UP))


def nano_usd_to_usd(amount: int) -> Decimal:
    return Decimal(amount).scaleb(-9)


class RequestAuditLog(Base):
    """One row per LLM-backed API request: caller, model, tokens, latency and estimated cost.

    Cost is stored as integer nano-dollars so sums are exact and identical on SQLite and
    PostgreSQL; ``estimated_cost_usd`` exposes it as a ``Decimal``.
    """

    __tablename__ = "request_audit_log"
    __table_args__ = (
        CheckConstraint("status IN ('success', 'error')", name="status"),
        Index("ix_request_audit_log_api_key_id_created_at", "api_key_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer(), "sqlite"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utc_now, server_default=func.now()
    )
    request_id: Mapped[str] = mapped_column(String(128), index=True)
    api_key_id: Mapped[str] = mapped_column(String(64))
    endpoint: Mapped[str] = mapped_column(String(128))
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16))
    error_type: Mapped[str | None] = mapped_column(String(64))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer)
    estimated_cost_nano_usd: Mapped[int | None] = mapped_column(BigInteger)

    @property
    def estimated_cost_usd(self) -> Decimal | None:
        if self.estimated_cost_nano_usd is None:
            return None
        return nano_usd_to_usd(self.estimated_cost_nano_usd)
