"""What `caliper fit --calibrate` did with a snapshot's experiments (D202)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from caliper.contracts.spec import LogNormalPrior, RoiCalibration


class CalibratedChannel(BaseModel):
    channel: str
    prior: LogNormalPrior = Field(
        description="The channel's `roi_prior`: with `calibration.prior_rule` `product`, its "
        "prior before the tests (the model multiplies it by their likelihood); otherwise the "
        "prior the tests give (Meridian's recipe)"
    )
    calibration: RoiCalibration
    roi_mean: float | None = Field(
        default=None, description="Mean of the calibrated ROI prior (with the tests' likelihood)"
    )
    roi_sd: float | None = Field(
        default=None, description="Standard deviation of the calibrated ROI prior"
    )


class SkippedExperiment(BaseModel):
    experiment_id: str
    reason: str
    code: str = Field(
        default="W_EXPERIMENT_NOT_USED",
        description="The warning `caliper fit --calibrate` reports it with",
    )


class CalibrationReport(BaseModel):
    """Which experiment shaped which prior, and which experiments weren't used and why."""

    kpi: str | None = Field(description="The snapshot's KPI; only experiments on it are used")
    scope: Literal["test", "window"] = Field(
        default="test",
        description="Which dates a test's ROI is about: `test`, its own (Meridian's "
        "calibration period); `window`, the whole fitted window (D250's reading, D640)",
    )
    channels: list[CalibratedChannel] = Field(default_factory=list)
    skipped: list[SkippedExperiment] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
