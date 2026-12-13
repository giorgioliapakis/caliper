"""Run manifests and results: the traceability backbone (brief section 6.10).

Every fit, analysis, design, readout and report produces a manifest that
records exactly what produced it, so it can be replayed.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr

from caliper.contracts.spec import ModelSpec


class RunKind(StrEnum):
    FIT = "fit"
    ANALYSIS = "analysis"
    DESIGN = "design"
    READOUT = "readout"
    REPORT = "report"
    SIMULATION = "simulation"


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Actor(BaseModel):
    kind: Literal["user", "schedule", "agent", "system"]
    id: str = Field(description="User email, schedule name, or agent name")
    # The workspace the bearer token was issued for (caliper.auth.resolve sets it). Not
    # part of the contract: it never serialises, and only access checks read it (D100).
    _token_workspace: str | None = PrivateAttr(default=None)


class EngineInfo(BaseModel):
    name: str = Field(description="e.g. caliper, meridian, pymc-marketing, toy")
    version: str
    implementation: Literal["rust", "python", "r"] = "python"


class MachineInfo(BaseModel):
    platform: str
    python: str
    cpu_count: int
    hostname_hash: str = Field(
        description="Hashed hostname; identifies the machine without exposing it"
    )


class ComputeCall(BaseModel):
    """One paid remote call a run made (e.g. a Modal fit)."""

    provider: Literal["modal"] = "modal"
    function: str = Field(description="e.g. caliper-meridian.fit_cpu")
    variant: str = Field(description="cpu or gpu")
    started_at: datetime
    wall_seconds: float
    estimated_usd: float = Field(description="Wall time x the provider's list rates")
    actual_usd: float | None = Field(
        default=None, description="As reported by the provider's billing, when available"
    )
    provider_ref: str | None = Field(default=None, description="e.g. the Modal app id")


class RefitComparison(BaseModel):
    """A fresh refit compared with the run it refits (same inputs, no cache)."""

    parent_run_id: str
    identical: bool = Field(description="Same result hash as the parent")
    within_mc_error: bool | None = Field(
        description="Every compared estimate agrees within Monte Carlo error; None if not computable"
    )
    z_max: float = Field(description="Monte Carlo error multiple treated as agreement")
    items: list[dict[str, Any]] = Field(default_factory=list)


class RunManifest(BaseModel):
    """Everything needed to reproduce a run."""

    manifest_version: Literal["1"] = "1"
    run_id: str
    kind: RunKind
    status: RunStatus = RunStatus.PENDING
    created_at: datetime
    finished_at: datetime | None = None
    git_commit: str | None
    git_dirty: bool = False
    lockfile_hashes: dict[str, str] = Field(default_factory=dict)
    engine: EngineInfo
    spec: ModelSpec | None = None
    spec_hash: str | None = None
    params: dict[str, Any] = Field(
        default_factory=dict, description="Non-model inputs, e.g. a design request"
    )
    data_snapshot_id: str | None = None
    seeds: dict[str, int] = Field(default_factory=dict)
    machine: MachineInfo
    started_by: Actor
    parent_run_id: str | None = None
    reason: str | None = Field(
        default=None, description="Why this run was started, in plain English"
    )
    compute_calls: list[ComputeCall] = Field(
        default_factory=list,
        description="Paid remote calls the run made, with their cost. Filled in when it finishes; "
        "not an input, so replay ignores it.",
    )
    comparison: RefitComparison | None = Field(
        default=None,
        description="For a refit (parent_run_id set): how it compares with the parent. Not an input.",
    )
    cache_hit: bool | None = Field(
        default=None,
        description="True when a fit's result was read from the fit cache (the same inputs were "
        "fitted before) rather than computed. Not an input.",
    )
    same_result_as: str | None = Field(
        default=None,
        description="An earlier fit in this workspace with the same engine, spec and data and an "
        "identical result. Such a run isn't a new model: it isn't the latest model and doesn't "
        "expire proposals. Not an input.",
    )
    failure: str | None = Field(
        default=None,
        description="For a failed run: what went wrong, in one line. Not an input.",
    )


class Diagnostics(BaseModel):
    """Sampler health. A run that fails these is never decision-ready."""

    rhat_max: float | None = None
    ess_bulk_min: float | None = None
    ess_tail_min: float | None = None
    divergences: int | None = None
    converged: bool
    problems: list[str] = Field(
        default_factory=list,
        description="Why the fit isn't converged (or what couldn't be checked), in plain English",
    )


class Estimate(BaseModel):
    """One summarised quantity with its interval."""

    channel: str | None = None
    geo: str | None = None
    metric: str = Field(description="roi | mroi | cpik | contribution | adstock_decay | ...")
    estimate: float
    ci_low: float
    ci_high: float
    ci_level: float = 0.9


class RunResult(BaseModel):
    manifest: RunManifest
    diagnostics: Diagnostics | None = None
    estimates: list[Estimate] = Field(default_factory=list)
    draws_uri: str | None = None
    result_hash: str = Field(description="Hash of the estimates; replay compares this")
