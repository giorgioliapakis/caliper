"""Proposals: the only way an agent changes anything (brief section 6.5).

Agents create proposals. A human with the approver role approves or rejects.
Applying is a separate, logged step. Caps in caliper.toml bound every proposal.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator


class ProposalType(StrEnum):
    BUDGET_CHANGE = "budget_change"
    LAUNCH_TEST = "launch_test"
    STOP_TEST = "stop_test"
    SPEC_CHANGE = "spec_change"
    TEST_FIX = "test_fix"


class ProposalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    APPLIED = "applied"
    EXPIRED = "expired"


class ChannelBudget(BaseModel):
    channel: str
    current_daily: float = Field(ge=0)
    proposed_daily: float = Field(ge=0)

    @property
    def change_pct(self) -> float:
        if self.current_daily == 0:
            return 0.0 if self.proposed_daily == 0 else float("inf")
        return 100.0 * (self.proposed_daily - self.current_daily) / self.current_daily


class BudgetChange(BaseModel):
    type: Literal["budget_change"] = "budget_change"
    changes: list[ChannelBudget] = Field(min_length=1)
    effective_from: date


TreatmentType = Literal["geo_holdout", "geo_scale_down", "geo_scale_up"]


class LaunchTest(BaseModel):
    type: Literal["launch_test"] = "launch_test"
    experiment_id: str
    channel: str
    treatment_geos: list[str] = Field(min_length=1)
    start_date: date
    end_date: date
    treatment_type: TreatmentType = Field(
        default="geo_holdout",
        description="What happens in the treatment regions: spend off, scaled down or scaled up",
    )
    design_run_id: str = Field(
        description="The design run that computed power and revenue at risk for exactly this "
        "test (same workspace, channel, regions, dates and treatment); caps read risk from it"
    )


class DesignInputs(BaseModel):
    """The inputs a test design is computed for. A design run records them and their hash
    in its params; a LaunchTest may cite the run only if its own inputs hash the same, so
    a cheap design can't vouch for a bigger test (D101)."""

    channel: str
    treatment_geos: list[str] = Field(description="Sorted and de-duplicated")
    start_date: date
    end_date: date
    treatment_type: TreatmentType

    @classmethod
    def from_launch(cls, launch: LaunchTest) -> DesignInputs:
        return cls(
            channel=launch.channel,
            treatment_geos=sorted(set(launch.treatment_geos)),
            start_date=launch.start_date,
            end_date=launch.end_date,
            treatment_type=launch.treatment_type,
        )

    def canonical_json(self) -> str:
        data = self.model_dump(mode="json")
        data["treatment_geos"] = sorted(set(data["treatment_geos"]))
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    def inputs_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    def as_params(self) -> dict[str, Any]:
        """What a design run stores in `params`: the inputs and their hash."""
        return {
            "design_inputs": json.loads(self.canonical_json()),
            "design_inputs_hash": self.inputs_hash(),
        }


class StopTest(BaseModel):
    type: Literal["stop_test"] = "stop_test"
    experiment_id: str
    reason: str


class SpecChange(BaseModel):
    type: Literal["spec_change"] = "spec_change"
    from_spec_hash: str | None
    to_spec: dict = Field(description="The new ModelSpec as JSON")
    alters_recommendations: bool = True


class TestFix(BaseModel):
    """Repair a test's setup before launch, or a running test, where the guard found a
    problem (D410, D413, D414): the company's agent applies the change list; Caliper
    never writes to an ad account."""

    __test__ = False  # not a pytest class
    type: Literal["test_fix"] = "test_fix"
    experiment_id: str
    platform: str
    kind: Literal[
        "add_geo_exclusions",
        "stop_holdout_delivery",
        "revert_edit",
        "check_delivery",
        "check_treatment",
        "setup_fix",
    ]
    finding_ids: list[str] = Field(min_length=1)
    change_list: dict[str, Any] = Field(description="A ChangeList with purpose 'fix'")


Payload = Annotated[
    BudgetChange | LaunchTest | StopTest | SpecChange | TestFix, Field(discriminator="type")
]


class ExpectedImpact(BaseModel):
    """Effect on the KPI over the proposal's horizon, with uncertainty.

    Informational when an agent supplies it. Auto-approval ignores it and reads
    the impact from a Caliper analysis run instead (see decisions.auto-approve)."""

    kpi_delta: float
    ci_low: float
    ci_high: float
    ci_level: float = 0.9
    prob_improvement: float = Field(ge=0, le=1)
    downside: float = Field(description="5th percentile of kpi_delta")
    horizon_days: int = Field(ge=1)


class ProposalIn(BaseModel):
    """What an agent submits."""

    payload: Payload
    expected_impact: ExpectedImpact | None = None
    evidence_run_ids: list[str] = Field(
        default_factory=list,
        description="The runs the proposal rests on, shown to the approver. A budget change must "
        "cite a converged fit of the workspace's current model (E_EVIDENCE_NOT_CONVERGED, D190)",
    )
    reason: str = Field(min_length=1, description="Plain-English why, shown to the approver")


def approved_by_from_decider(decided_by: str) -> str:
    """The compatibility form of a decider, exactly as approved_by was written before
    decided_by existed: the actor's bare id, except `system:auto-approve` as is.

    "user:a@b.com" -> "a@b.com"; "system:auto-approve" -> "system:auto-approve". Only
    people (and auto-approval) can decide (`decisions._require_approver`), so the bare
    form never has to name another kind."""
    kind, _, ident = decided_by.partition(":")
    return decided_by if kind == "system" or not ident else ident


def decider_from_approved_by(approved_by: str) -> str:
    """The canonical kind:id for an old approved_by value (the inverse, as migration 0004)."""
    return approved_by if approved_by.startswith("system:") else f"user:{approved_by}"


class EvidenceRun(BaseModel):
    """A run a proposal cites, as the approver should see it (D190): whether it exists in
    the proposal's workspace, what kind of run it is and, for a fit, whether it converged
    and why not."""

    run_id: str
    found: bool = Field(description="False if no run with this id is in the proposal's workspace")
    kind: str | None = None
    status: str | None = None
    engine: str | None = None
    converged: bool | None = Field(
        default=None, description="For a fit: diagnostics.converged. None for other runs"
    )
    problems: list[str] = Field(
        default_factory=list,
        description="For a fit that didn't converge: the failing diagnostics, worst first",
    )
    current_model: bool | None = Field(
        default=None,
        description="For a fit: whether it is the workspace's current model (the latest fit, or "
        "a run with the same result as it). A newer model expires proposals built on an older one",
    )


class ProposalOut(BaseModel):
    id: str
    workspace_id: str
    created_by: str
    type: ProposalType
    status: ProposalStatus
    payload: dict
    expected_impact: dict
    evidence_run_ids: list[str]
    evidence: list[EvidenceRun] = Field(
        default_factory=list,
        description="Each cited run's status, with a fit's convergence (D190). Budget changes "
        "need a converged fit of the current model",
    )
    reason: str | None = None
    approved_by: str | None = Field(
        default=None,
        description=(
            "Deprecated, kept for compatibility: read decided_by. The same decider in the old "
            "form: decided_by without its user: prefix (a person's bare email), "
            "or system:auto-approve unchanged. Set on reject too"
        ),
        json_schema_extra={"deprecated": True},
    )
    decided_by: str | None = Field(
        default=None,
        description=(
            "Who approved or rejected it, as kind:id like the audit log's actor "
            "(user:<email> or system:auto-approve). The canonical field"
        ),
    )
    decision_note: str | None = Field(
        default=None, description="The note given with the approval or rejection"
    )
    decided_at: datetime | None = None
    applied_at: datetime | None = None
    expires_at: datetime | None = None
    created_at: datetime

    @model_validator(mode="after")
    def _one_decider(self) -> ProposalOut:
        """decided_by and approved_by always name the same decider. Either can be missing on
        an old row (approved_by before migration 0004, decided_by on a row written only with
        it), so each is filled from the other."""
        if self.decided_by is None and self.approved_by:
            self.decided_by = decider_from_approved_by(self.approved_by)
        if self.decided_by is not None:
            self.approved_by = approved_by_from_decider(self.decided_by)
        return self
