"""Create the request_audit_log table.

Revision ID: 0001
Revises:
Create Date: 2026-12-12 23:30:00+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "request_audit_log",
        sa.Column("id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("request_id", sa.String(length=128), nullable=False),
        sa.Column("api_key_id", sa.String(length=64), nullable=False),
        sa.Column("endpoint", sa.String(length=128), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error_type", sa.String(length=64), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("estimated_cost_nano_usd", sa.BigInteger(), nullable=True),
        sa.CheckConstraint(
            "status IN ('success', 'error')", name=op.f("ck_request_audit_log_status")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_request_audit_log")),
    )
    op.create_index(
        op.f("ix_request_audit_log_request_id"), "request_audit_log", ["request_id"], unique=False
    )
    op.create_index(
        "ix_request_audit_log_api_key_id_created_at",
        "request_audit_log",
        ["api_key_id", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_request_audit_log_api_key_id_created_at", table_name="request_audit_log")
    op.drop_index(op.f("ix_request_audit_log_request_id"), table_name="request_audit_log")
    op.drop_table("request_audit_log")
