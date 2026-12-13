"""The shape of every answer given to a person or agent (CLI, API, MCP).

No number reaches a user without its interval, provenance and caveats.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

TrustGrade = Literal["A", "B", "C", "D"]


class CalibratedInterval(BaseModel):
    """A second, wider interval shown next to the model's own (interval calibration,
    D300-D305): learned on simulated brands so that it holds the truth about 90% of the
    time. It is not the posterior and doesn't change it; `version` and `regime` say which
    calibration table and which part of it made it."""

    ci_low: float
    ci_high: float
    ci_level: float = 0.9
    decision_ready: bool = Field(
        description="The D191 rule applied to this interval: the fit converged and the whole "
        "calibrated interval is on one side of break-even"
    )
    decision_ready_reason: str
    label: str
    version: str = Field(description="The calibration table's version")
    regime: str = Field(description="Which of the table's regimes it used")
    in_range: bool = Field(
        description="False when the fit is outside what the calibration covers: then the "
        "widest widening is used"
    )
    tau_low: float
    tau_high: float
    note: str


class Answer(BaseModel):
    answer_version: Literal["1"] = "1"
    question: str
    channel: str | None = Field(
        default=None, description="The channel the answer is about; None when it isn't about one"
    )
    estimate: float | None = Field(description="None when the data can't answer the question")
    ci_low: float | None = None
    ci_high: float | None = None
    ci_level: float = 0.9
    unit: str
    interval_label: str | None = Field(
        default=None,
        description="What ci_low/ci_high are: the model's own posterior interval (D309)",
    )
    decision_ready: bool = Field(
        description="The fit converged and the whole interval is on one side of the line the "
        "decision turns on (break-even 1.0 for ROI). For ROI that is the calibrated interval "
        "(decision_interval, D309). The one definition is caliper.claims (D191)"
    )
    decision_ready_reason: str | None = Field(
        default=None, description="Why it is or isn't decision-ready, in one plain sentence"
    )
    decision_interval: Literal["raw", "calibrated"] = Field(
        default="raw",
        description="Which interval decision_ready was read from: the calibrated one for "
        "ROI and marginal ROI (D309), the model's own otherwise",
    )
    raw_decision_ready: bool | None = Field(
        default=None,
        description="Whether the model's own interval alone would clear the line (D191 as "
        "first written); shown for comparison, not used",
    )
    calibrated_interval: CalibratedInterval | None = Field(
        default=None,
        description="The calibrated 90% interval next to the model's own (D303); None when "
        "the metric isn't calibrated",
    )
    trust_grade: TrustGrade | None = Field(
        default=None,
        description="Grade from the trust report; None means not graded yet (no trust report has "
        "been run), which a caveat also says",
    )
    answerable: bool = Field(
        default=True,
        description="False when the data can't identify this; see learning agenda",
    )
    model_version: str | None = Field(default=None, description="Run ID of the model behind it")
    data_through: date | None = Field(default=None, description="Last complete day of data")
    caveats: list[str] = Field(default_factory=list)
    run_ids: list[str] = Field(default_factory=list)


class ChannelChange(BaseModel):
    """One channel's answer in the earlier fit and in the later one."""

    channel: str
    before: Answer | None = Field(description="None when the earlier fit didn't measure it")
    after: Answer | None = Field(description="None when the later fit didn't measure it")


class FitRef(BaseModel):
    """The fit behind one side of a comparison, and what makes fits comparable."""

    run_id: str
    engine: str
    kpi: str | None = None
    spec_hash: str | None = Field(default=None, description="None for runs recorded without a spec")
    model_hash: str | None = Field(
        default=None,
        description="Hash of the spec without its sampler settings (D196): fits that differ "
        "only in chains, warmup, draws or seed fit the same model and are comparable",
    )
    sampler: dict | None = Field(
        default=None, description="The sampler settings (chains, warmup, draws, seed)"
    )
    dataset: str | None = Field(
        default=None,
        description="Which dataset it read (source, path, size), not its contents: a data "
        "refresh keeps it, an unrelated dataset changes it",
    )
    data_from: date | None = None
    data_through: date | None = None
    data_hash: str | None = Field(
        default=None, description="Hash of the data the fit read; equal hashes mean the same data"
    )
    engine_version: str | None = Field(
        default=None, description="Engine version; an upgrade can move estimates on its own"
    )
    adapter_version: str | None = Field(
        default=None,
        description="Version of Caliper's mapping onto a reference engine; None for native engines",
    )
    compute_variant: str | None = Field(
        default=None,
        description="Hardware it ran on (cpu or gpu); the same seed draws differently on each",
    )


class RoiChanges(BaseModel):
    """What changed in return on ad spend between the latest fit and the newest earlier
    fit comparable with it: same workspace, engine, KPI, model spec and dataset, only
    newer data. Each side is a full Answer (estimate, interval, decision-ready,
    caveats); there's deliberately no difference of estimates, because it would have
    no interval of its own."""

    roi_changes_version: Literal["1"] = "1"
    status: Literal["compared", "no_fit", "one_fit", "not_comparable"]
    reason: str | None = Field(
        default=None, description="Why nothing was compared, in plain English; None when compared"
    )
    change_kind: Literal["data_refresh", "refit"] | None = Field(
        default=None,
        description="When compared: data_refresh if the later fit read newer or changed data, "
        "refit if it read the same data (any difference is then Monte Carlo noise)",
    )
    note: str | None = Field(
        default=None, description="Plain-English reading of change_kind; None unless compared"
    )
    before: FitRef | None = Field(default=None, description="The earlier fit; None unless compared")
    after: FitRef | None = Field(default=None, description="The latest fit")
    channels: list[ChannelChange] = Field(
        default_factory=list, description="Empty unless two comparable fits were found"
    )
