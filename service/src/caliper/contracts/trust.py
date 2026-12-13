"""The trust report (brief 6.3, roadmap Wave 4 item 8, D500-D519).

Per claim (a channel's return on ad spend, and the contribution it implies): what each
check found, an A-D grade with a one-sentence reason, and the decision-ready flag
(D191, D309), which is a separate question and is kept separate.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from caliper.contracts.answer import CalibratedInterval, TrustGrade

CheckStatus = Literal["pass", "caution", "fail", "unavailable"]


class TrustCheck(BaseModel):
    """One check on one claim."""

    name: str = Field(description="Metric name, e.g. ensemble_spread")
    component: Literal["robustness", "recoverability", "backtest", "influence", "agreement"] = (
        Field(description="Which part of the trust report it belongs to (brief 6.3)")
    )
    value: float | None = Field(description="The measured value, in the metric's own units")
    status: CheckStatus
    points: int = Field(description="What it adds to the claim's grade points (0, 1 or 2)")
    graded: bool = Field(
        description="Whether the grading uses this metric (chosen on dev worlds, D503); "
        "others are shown for information"
    )
    text: str = Field(description="What it found, in one plain sentence")


class TrustClaim(BaseModel):
    channel: str
    metric: Literal["roi"] = "roi"
    estimate: float = Field(description="Posterior mean ROI, as `caliper runs show` gives it")
    median: float = Field(description="Posterior median ROI (what the checks compare)")
    ci_low: float
    ci_high: float
    ci_level: float = 0.9
    interval_label: str
    calibrated_interval: CalibratedInterval | None = None
    decision_ready: bool = Field(description="caliper.claims.ruling (D191, D309)")
    decision_ready_reason: str
    grade: TrustGrade | None = Field(
        description="A (held up best) to D; None when the claim couldn't be graded"
    )
    grade_reason: str = Field(description="Why, in one plain sentence")
    points: int | None = Field(default=None, description="Grade points: higher is worse")
    checks: list[TrustCheck] = Field(default_factory=list)


class TrustReport(BaseModel):
    """`caliper trust run` / `caliper trust show` / MCP `trust_report` / the Trust page."""

    trust_report_version: Literal["1", "2", "3", "4", "5"] = "5"
    grading_version: str | None = Field(description="The frozen grading table used (D504)")
    fit_run_id: str | None = None
    report_run_id: str | None = Field(default=None, description="The trust_report run")
    status: Literal["ok", "refused"]
    refusal: str | None = Field(
        default=None, description="Why no claim could be graded, in plain words"
    )
    summary: str = Field(description="One paragraph in plain English")
    business_model: str | None = None
    business_model_source: str | None = None
    claims: list[TrustClaim] = Field(default_factory=list)
    ensemble: dict = Field(default_factory=dict, description="Members, weights, fits")
    backtest: dict = Field(default_factory=dict)
    influence: dict = Field(default_factory=dict)
    recoverability: dict = Field(default_factory=dict)
    fit_checks: dict | None = Field(
        default=None,
        description="Version 2 (D665): in-sample and held-out-weeks fit of the national weekly "
        "KPI (MAPE, NRMSE, R-squared; held out against the seasonal baseline) and its warnings; "
        "version 5 (D687) adds `in_sample.regional` (the regions' shared misses), "
        "`held_out.comparison` (a block bootstrap of the error ratio) and `adopted`",
    )
    refit_stability: dict | None = Field(
        default=None,
        description="Version 3 (D666): the model refitted without its last 8 weeks; per "
        "channel the median ROI before and after, the move in the full fit's posterior SDs of "
        "log ROI, whether it is flagged, and its warnings; version 5 (D687) adds "
        "`recent_spend` (each channel's share of spend in the dropped weeks)",
    )
    prior_sensitivity: dict | None = Field(
        default=None,
        description="Version 4 (D667): the model refitted with every channel's ROI prior moved "
        "down one of its own log SDs; per channel the median ROI before and after, the move as "
        "a share of the prior's (`pull`), whether it is flagged, and its warnings (version 5, "
        "D687: none; `notes`, one `N_PRIOR_MOSTLY_ASSUMPTION` per flagged channel instead)",
    )
    seconds: float | None = Field(default=None, description="Wall time to build the report")
    timing: dict = Field(default_factory=dict, description="Seconds per part")
    converged: bool | None = Field(default=None, description="Whether the fit converged (D191)")
    warnings: list[str] = Field(default_factory=list)


__all__ = ["CheckStatus", "TrustCheck", "TrustClaim", "TrustReport"]
