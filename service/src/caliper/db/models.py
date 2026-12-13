"""App-state tables (schema `app`). Owned by Alembic.

Measurement data isn't stored in tables: a company's dataset is validated
against the input data contract and frozen as a content-addressed snapshot in
object storage (`DataSnapshot`, D110-D113).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA = "app"


class Base(DeclarativeBase):
    pass


def _ts() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class Workspace(Base):
    __tablename__ = "workspaces"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    settings: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = _ts()


class User(Base):
    __tablename__ = "users"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    email: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    name: Mapped[str | None] = mapped_column(String)
    created_at: Mapped[datetime] = _ts()


class Membership(Base):
    __tablename__ = "memberships"
    __table_args__ = (UniqueConstraint("workspace_id", "user_id"), {"schema": SCHEMA})
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.workspaces.id"), nullable=False)
    user_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.users.id"), nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)  # viewer|analyst|approver|admin


class PlatformConnection(Base):
    __tablename__ = "platform_connections"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.workspaces.id"), nullable=False)
    platform: Mapped[str] = mapped_column(String, nullable=False)
    account_id: Mapped[str] = mapped_column(String, nullable=False)
    scopes: Mapped[list[str]] = mapped_column(JSONB, default=list)
    write_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    token_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String, default="unknown")
    created_at: Mapped[datetime] = _ts()


class DataSnapshot(Base):
    """An immutable, hashed view of the data a run read (rows with _loaded_at <= as_of)."""

    __tablename__ = "data_snapshots"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    workspace_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.workspaces.id"))
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    data_through: Mapped[date | None] = mapped_column(Date)
    content_hash: Mapped[str] = mapped_column(String, nullable=False)
    uri: Mapped[str | None] = mapped_column(Text)
    row_counts: Mapped[dict[str, int]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = _ts()


class Run(Base):
    """Every fit, analysis, design, readout and report. `manifest` is a RunManifest."""

    __tablename__ = "runs"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    workspace_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.workspaces.id"))
    kind: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    engine: Mapped[str] = mapped_column(String, nullable=False)
    spec_hash: Mapped[str | None] = mapped_column(String, index=True)
    data_snapshot_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.data_snapshots.id"))
    parent_run_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.runs.id"))
    manifest: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    diagnostics: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    result_hash: Mapped[str | None] = mapped_column(String)
    draws_uri: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _ts()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RunOutput(Base):
    __tablename__ = "run_outputs"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.runs.id"), nullable=False, index=True)
    channel: Mapped[str | None] = mapped_column(String)
    geo: Mapped[str | None] = mapped_column(String)
    metric: Mapped[str] = mapped_column(String, nullable=False)
    estimate: Mapped[float] = mapped_column(Float, nullable=False)
    ci_low: Mapped[float] = mapped_column(Float, nullable=False)
    ci_high: Mapped[float] = mapped_column(Float, nullable=False)
    ci_level: Mapped[float] = mapped_column(Float, nullable=False)
    decision_ready: Mapped[bool | None] = mapped_column(Boolean)
    trust_grade: Mapped[str | None] = mapped_column(String)


class Experiment(Base):
    __tablename__ = "experiments"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.workspaces.id"), nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    type: Mapped[str] = mapped_column(String, nullable=False)  # geo_holdout|geo_scale|...
    channel: Mapped[str | None] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, nullable=False, default="proposed")
    design: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    design_run_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.runs.id"))
    pre_start: Mapped[date | None] = mapped_column(Date)
    start_date: Mapped[date | None] = mapped_column(Date)
    end_date: Mapped[date | None] = mapped_column(Date)
    cooldown_end: Mapped[date | None] = mapped_column(Date)
    approved_by: Mapped[str | None] = mapped_column(String)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _ts()


class ExperimentGeo(Base):
    __tablename__ = "experiment_geos"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey(f"{SCHEMA}.experiments.id"), nullable=False
    )
    geo_id: Mapped[str] = mapped_column(String, nullable=False)
    arm: Mapped[str] = mapped_column(String, nullable=False)  # treatment|control|excluded
    weight: Mapped[float | None] = mapped_column(Float)


class ExperimentResult(Base):
    __tablename__ = "experiment_results"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey(f"{SCHEMA}.experiments.id"), nullable=False
    )
    run_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.runs.id"))
    method: Mapped[str] = mapped_column(String, nullable=False)
    metric: Mapped[str] = mapped_column(String, nullable=False)
    estimate: Mapped[float] = mapped_column(Float, nullable=False)
    ci_low: Mapped[float] = mapped_column(Float, nullable=False)
    ci_high: Mapped[float] = mapped_column(Float, nullable=False)
    ci_level: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = _ts()


class TestMonitoringDaily(Base):
    __tablename__ = "test_monitoring_daily"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey(f"{SCHEMA}.experiments.id"), nullable=False
    )
    day: Mapped[date] = mapped_column(Date, nullable=False)
    platform: Mapped[str] = mapped_column(String, nullable=False)
    holdout_spend: Mapped[float] = mapped_column(Float, default=0.0)
    holdout_impressions: Mapped[float] = mapped_column(Float, default=0.0)
    treatment_delivery_ratio: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String, nullable=False)  # ok|leak|under_delivery|...
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)


class Calibration(Base):
    __tablename__ = "calibration"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.workspaces.id"), nullable=False)
    channel: Mapped[str] = mapped_column(String, nullable=False)
    source_experiment_id: Mapped[str | None] = mapped_column(ForeignKey(f"{SCHEMA}.experiments.id"))
    metric: Mapped[str] = mapped_column(String, nullable=False)
    estimate: Mapped[float] = mapped_column(Float, nullable=False)
    sd: Mapped[float] = mapped_column(Float, nullable=False)
    period_start: Mapped[date | None] = mapped_column(Date)
    period_end: Mapped[date | None] = mapped_column(Date)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    notes: Mapped[str | None] = mapped_column(Text)


class Proposal(Base):
    """The only way an agent changes anything. Humans approve; applying is separate."""

    __tablename__ = "proposals"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey(f"{SCHEMA}.workspaces.id"), nullable=False)
    created_by: Mapped[str] = mapped_column(String, nullable=False)
    type: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    expected_impact: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    risk: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    evidence_run_ids: Mapped[list[str]] = mapped_column(JSONB, default=list)
    reason: Mapped[str | None] = mapped_column(Text)
    idempotency_key: Mapped[str | None] = mapped_column(String, unique=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="pending")
    approved_by: Mapped[str | None] = mapped_column(String)
    # Who approved or rejected it, as kind:id (user:<email>, system:auto-approve).
    decided_by: Mapped[str | None] = mapped_column(String)
    decision_note: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _ts()


class AuditLog(Base):
    __tablename__ = "audit_log"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = _ts()
    workspace_id: Mapped[str | None] = mapped_column(String)
    actor_kind: Mapped[str] = mapped_column(String, nullable=False)
    actor_id: Mapped[str] = mapped_column(String, nullable=False)
    action: Mapped[str] = mapped_column(String, nullable=False)
    target: Mapped[str | None] = mapped_column(String)
    reason: Mapped[str | None] = mapped_column(Text)
    run_ids: Mapped[list[str]] = mapped_column(JSONB, default=list)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)


class Job(Base):
    """Postgres-backed job queue (SELECT ... FOR UPDATE SKIP LOCKED)."""

    __tablename__ = "jobs"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    status: Mapped[str] = mapped_column(String, nullable=False, default="queued")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    run_id: Mapped[str | None] = mapped_column(String)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _ts()
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: Touched by the worker while the job runs; a quiet heartbeat means a dead worker.
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ComputeDispatch(Base):
    """A paid remote call, written (and committed) before Caliper waits on it, so a worker
    killed mid-call leaves a record. It is closed when the run records the call, or
    reconciled (cost estimated, call cancelled if possible) when the job is reclaimed
    (D163)."""

    __tablename__ = "compute_dispatches"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    run_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    provider: Mapped[str] = mapped_column(String, nullable=False, default="modal")
    function: Mapped[str] = mapped_column(String, nullable=False)
    variant: Mapped[str] = mapped_column(String, nullable=False)
    #: dispatched | recorded | reconciled
    status: Mapped[str] = mapped_column(String, nullable=False, default="dispatched")
    provider_ref: Mapped[str | None] = mapped_column(String)  # e.g. the Modal app id
    call_ref: Mapped[str | None] = mapped_column(String)  # e.g. the Modal function call id
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    detail: Mapped[dict[str, Any] | None] = mapped_column(JSONB, default=dict)


class ApiToken(Base):
    """Bearer tokens. The token decides who the caller is; nothing else does."""

    __tablename__ = "api_tokens"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[str] = mapped_column(String, primary_key=True)
    token_hash: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    actor_kind: Mapped[str] = mapped_column(String, nullable=False)  # user|agent|schedule
    actor_id: Mapped[str] = mapped_column(String, nullable=False)
    # The one workspace the token works in (D100). Null only for tokens issued before
    # tokens were scoped: people's then work where they have a role, agents' nowhere.
    workspace_id: Mapped[str | None] = mapped_column(
        ForeignKey(f"{SCHEMA}.workspaces.id"), index=True
    )
    created_by: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = _ts()
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ChannelBudget(Base):
    """Budget ledger: the authoritative daily budget per channel from a date.

    Rows come from admins, platform syncs, or applied proposals. Caps are
    checked against this, never against numbers a proposer supplies."""

    __tablename__ = "channel_budgets"
    __table_args__ = {"schema": SCHEMA}
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey(f"{SCHEMA}.workspaces.id"), nullable=False, index=True
    )
    channel: Mapped[str] = mapped_column(String, nullable=False)
    daily_budget: Mapped[float] = mapped_column(Float, nullable=False)
    effective_from: Mapped[date] = mapped_column(Date, nullable=False)
    source: Mapped[str] = mapped_column(
        String, nullable=False
    )  # admin:<email> | platform:<name> | proposal:<id>
    created_at: Mapped[datetime] = _ts()
