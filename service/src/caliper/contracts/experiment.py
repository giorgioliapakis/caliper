"""Geo tests as a product: designs, change lists, readouts, guard checks (brief 6.4).

Caliper designs, monitors and reads out a test. It never changes an ad account: a
design's output is a **change list**, a precise, platform-neutral description of
what has to change (which regions, which channel, which dates, what treatment). The
company's agent applies it in each platform with its own tools and access.

Plain English:

- **Holdout regions** (treatment regions of a holdout): where the channel's
  advertising is switched off for the test. **Control regions**: everywhere else,
  where it keeps running. A scale-down or scale-up test changes spend there instead.
- **Change list**: the exact changes, as data an agent can apply and a person can
  check. A launch list starts a test; a fix list repairs a problem the guard found;
  a reversal list undoes the launch list when the test ends.
- **Revenue at risk**: revenue the test may cost while it runs, as a share of all
  revenue over the test's length. The workspace's cap bounds it (D101, D403).
- **MDE (minimum detectable effect)**: the smallest effect the design would detect.
  A test whose expected effect is below it is **underpowered**.
- **Post-period**: days after the test when the channel is back on but its earlier
  advertising still has an effect (carryover); the readout waits for it.
- **Setup audit**: checks of the ad accounts before launch, each pass, warn or fail,
  with the change list that fixes the failures.
- **Leak**: delivery that still reaches the holdout regions during the test.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from caliper.contracts.geo import GeoDesign, GeoMethod, GeoReadout
from caliper.contracts.proposal import DesignInputs, TreatmentType


class ExperimentStatus(StrEnum):
    DESIGNED = "designed"  # a design run recorded it; nothing changed anywhere
    LAUNCHED = "launched"  # a person approved the launch; the change list was issued
    ENDED = "ended"  # the reversal list was issued; the post-period runs
    READ_OUT = "read_out"  # a readout run measured it
    CALIBRATED = "calibrated"  # a fit used its readout as an ROI prior
    STOPPED = "stopped"  # ended early by an approved stop_test


class ChangeAction(StrEnum):
    EXCLUDE_GEOS = "exclude_geos"
    REMOVE_GEO_EXCLUSIONS = "remove_geo_exclusions"
    SCALE_GEO_SPEND = "scale_geo_spend"
    RESTORE_GEO_SPEND = "restore_geo_spend"
    SET_LOCATION_PRESENCE = "set_location_presence"
    SEPARATE_SHARED_BUDGET = "separate_shared_budget"
    SEPARATE_PORTFOLIO_BIDDING = "separate_portfolio_bidding"
    END_CONFLICTING_TEST = "end_conflicting_test"
    REVERT_EDIT = "revert_edit"
    STOP_HOLDOUT_DELIVERY = "stop_holdout_delivery"


class Change(BaseModel):
    """One change, in the platform's terms but not tied to one platform's API."""

    change_id: str = Field(description="c1, c2, ... within its list")
    action: ChangeAction
    channel: str
    platform: str | None = Field(
        default=None, description="Only on this platform; None: wherever the channel runs"
    )
    campaigns: list[str] | None = Field(
        default=None,
        description="Campaign ids it applies to. None: every campaign on the channel, "
        "including automated types (Advantage+, Performance Max, Smart+) and campaigns "
        "created later",
    )
    geos: list[str] = Field(default_factory=list, description="Caliper geo ids (the data's)")
    multiplier: float | None = Field(
        default=None, ge=0, description="scale_geo_spend: spend in `geos` x this"
    )
    effective_from: date | None = Field(default=None, description="First day, account time")
    effective_to: date | None = Field(
        default=None, description="Last day it holds (inclusive); None until reversed"
    )
    detail: str = Field(description="Plain English: what to do and why")


class ChangeList(BaseModel):
    change_list_version: Literal["1"] = "1"
    experiment_id: str
    purpose: Literal["launch", "fix", "reversal"]
    channel: str
    treatment_type: TreatmentType
    treatment_geos: list[str]
    control_geos: list[str] = Field(default_factory=list)
    start_date: date
    end_date: date
    changes: list[Change]
    notes: list[str] = Field(default_factory=list)

    def content_hash(self) -> str:
        body = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()


class DesignFlag(BaseModel):
    code: str = Field(description="underpowered, power_unknown, risk_assumed, ...")
    message: str


class RiskBasis(BaseModel):
    """How revenue at risk was computed (D403), so a person can check it."""

    spend_changed: float = Field(description="Spend removed (or added) over the test")
    roi_bound: float = Field(
        description="Holdout and scale-down: an upper ROI (revenue lost per unit of spend "
        "removed). Scale-up: a lower ROI (revenue each extra unit brings back)"
    )
    roi_source: str = Field(description="The fit run it came from, or 'assumed'")
    revenue_over_test: float = Field(description="All regions' revenue over a test's length")
    revenue_per_kpi: float | None = None


class TestDesign(BaseModel):
    """What `caliper design` returns and records: the chosen design, its risk and power,
    and the launch change list."""

    __test__ = False  # not a pytest class
    test_design_version: Literal["1"] = "1"
    experiment_id: str
    inputs: DesignInputs
    spend_multiplier: float = Field(
        description="Spend in the treatment regions during the test, x usual: 0 holdout"
    )
    post_period_days: int = Field(ge=0)
    kpi: str
    design: GeoDesign
    designs_found: int
    mde_pct: float = Field(description="As a share of the treated regions' KPI (0.05 = 5%)")
    mde_abs: float = Field(description="In KPI units over the test")
    expected_effect: float | None = Field(
        default=None, description="KPI the test is expected to move, from the latest fit"
    )
    power: float | None = Field(default=None, description="Chance of detecting it")
    revenue_at_risk_pct: float
    risk: RiskBasis
    flags: list[DesignFlag] = Field(default_factory=list)
    change_list: ChangeList
    snapshot_id: str
    warnings: list[str] = Field(default_factory=list)


class TestReadout(BaseModel):
    """What `caliper readout` returns and records."""

    __test__ = False
    test_readout_version: Literal["1"] = "1"
    experiment_id: str
    channel: str
    analysis_start: date
    analysis_end: date
    primary_method: GeoMethod | None = Field(
        description="The method the answer comes from: the first with an interval of "
        "ratio, TBR, classic TBR, trimmed match (D277)"
    )
    lift: float | None
    lift_ci: tuple[float | None, float | None] | None
    iroas: float | None = Field(description="KPI per unit of spend change")
    iroas_ci: tuple[float | None, float | None] | None
    roi: float | None = Field(description="Revenue per unit of spend (iroas x revenue per KPI)")
    roi_ci: tuple[float | None, float | None] | None
    ci_level: float
    conclusion: str = Field(description="Plain English")
    experiment_row: dict[str, Any] | None = Field(
        description="The test as a data-contract `experiments` row (unit roi), for "
        "calibration; None when the readout has no interval"
    )
    readout: GeoReadout
    snapshot_id: str
    warnings: list[str] = Field(default_factory=list)


class CheckStatus(StrEnum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class AuditCheck(BaseModel):
    check: str = Field(description="holdout_exclusions, location_presence, shared_budgets, ...")
    platform: str
    status: CheckStatus
    message: str
    campaigns: list[str] = Field(default_factory=list)
    fixes: list[str] = Field(default_factory=list, description="change_ids in the fix list")


class SetupAudit(BaseModel):
    experiment_id: str
    checked_on: date
    platforms: list[str]
    status: CheckStatus = Field(description="The worst check")
    checks: list[AuditCheck]
    change_list: ChangeList | None = Field(description="What fixes the failures")


class FindingKind(StrEnum):
    LEAK = "leak"
    CAMPAIGN_MISSING_EXCLUSIONS = "campaign_missing_exclusions"
    MID_TEST_EDIT = "mid_test_edit"
    DELIVERY_DROP = "delivery_drop"
    TREATMENT_OFF_TARGET = "treatment_off_target"  # a scale test's change isn't delivered
    SETUP = "setup"  # a failed setup-audit check


class Finding(BaseModel):
    finding_id: str = Field(description="Stable: the same problem gets the same id each day")
    kind: FindingKind
    platform: str
    first_seen: date
    day: date
    campaigns: list[str] = Field(default_factory=list)
    geos: list[str] = Field(default_factory=list)
    value: float | None = Field(default=None, description="e.g. the leak's share of usual spend")
    message: str
    proposal_id: str | None = None


class MonitorDay(BaseModel):
    experiment_id: str
    day: date
    platform: str
    status: str = Field(description="ok or the worst finding's kind")
    holdout_spend: float
    holdout_impressions: float
    treatment_delivery_ratio: float | None
    findings: list[Finding] = Field(default_factory=list)


# --- what the API, the MCP tools and `caliper experiments show` return ------------------


class DesignSummary(BaseModel):
    """A design as people and agents read it: TestDesign without the engine's detail."""

    experiment_id: str
    channel: str
    treatment_type: TreatmentType
    spend_multiplier: float
    start_date: date
    end_date: date
    post_period_days: int
    treatment_geos: list[str]
    control_geos: list[str]
    excluded_geos: list[str]
    kpi: str
    mde_pct: float
    mde_abs: float
    expected_effect: float | None
    power: float | None
    revenue_at_risk_pct: float
    risk: RiskBasis
    flags: list[DesignFlag]
    designs_found: int
    pretest_r2: float = Field(description="Out-of-sample R² of the pre-test fit")
    aa_p_value: float = Field(description="A/A test p-value (large is good)")
    change_list: ChangeList
    design_inputs_hash: str
    snapshot_id: str
    warnings: list[str] = Field(default_factory=list)


class MethodLift(BaseModel):
    method: GeoMethod
    lift: float | None
    ci: tuple[float | None, float | None] | None
    covers_all_treatment_geos: bool


class ReadoutSummary(BaseModel):
    experiment_id: str
    channel: str
    analysis_start: date
    analysis_end: date
    primary_method: GeoMethod | None
    lift: float | None
    lift_ci: tuple[float | None, float | None] | None
    iroas: float | None
    iroas_ci: tuple[float | None, float | None] | None
    roi: float | None
    roi_ci: tuple[float | None, float | None] | None
    ci_level: float
    conclusion: str
    methods: list[MethodLift]
    calibration_row: dict[str, Any] | None
    warnings: list[str] = Field(default_factory=list)


class ExperimentSummary(BaseModel):
    experiment_id: str
    name: str
    type: str
    channel: str | None
    status: ExperimentStatus
    start_date: date | None
    end_date: date | None
    readout_due: date | None = Field(description="The day the post-period ends")
    design_run_id: str | None
    readout_run_id: str | None
    approved_by: str | None
    created_at: datetime | None


class ExperimentView(ExperimentSummary):
    """One test, everything about it."""

    design: DesignSummary
    audit: SetupAudit | None
    monitoring: list[MonitorDay]
    alerts: list[Finding] = Field(description="Each finding once, as last seen")
    fixes_issued: list[dict[str, Any]] = Field(default_factory=list)
    reversal: ChangeList | None
    readout: ReadoutSummary | None
    calibrated_by: str | None = Field(description="The fit that used the readout as a prior")
