"""Screening contracts: Robyn-style search over model specifications (D150).

`ScreenSpace` is what to search (hyperparameter bounds and model settings),
`ScreenResult` what a screen returns: the Pareto-selected models with their
hyperparameters, objectives, decomposition and per-channel ROI. Floats that
aren't finite (DECOMP.RSSD is infinite for a model with no paid effect) are
null.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ScreenRange(BaseModel):
    """Bounds of one hyperparameter; `lo == hi` fixes it."""

    model_config = ConfigDict(extra="forbid")

    lo: float
    hi: float

    @model_validator(mode="after")
    def _ordered(self) -> ScreenRange:
        if self.hi < self.lo:
            raise ValueError("hi is below lo")
        return self


def _r(lo: float, hi: float) -> ScreenRange:
    return ScreenRange(lo=lo, hi=hi)


class ScreenChannelSpace(BaseModel):
    """Bounds for one media variable (Robyn's demo defaults). Geometric adstock
    uses `theta`; Weibull uses `shape` and `scale`."""

    model_config = ConfigDict(extra="forbid")

    theta: ScreenRange = Field(default_factory=lambda: _r(0.0, 0.8), description="Geometric decay")
    shape: ScreenRange = Field(default_factory=lambda: _r(0.0001, 2.0), description="Weibull shape")
    scale: ScreenRange = Field(default_factory=lambda: _r(0.0, 0.1), description="Weibull scale")
    alpha: ScreenRange = Field(default_factory=lambda: _r(0.5, 3.0), description="Hill shape")
    gamma: ScreenRange = Field(
        default_factory=lambda: _r(0.3, 1.0), description="Hill inflexion, share of max adstock"
    )


class ScreenSpace(BaseModel):
    """What to screen: model settings and hyperparameter bounds."""

    model_config = ConfigDict(extra="forbid")

    space_version: Literal["1"] = "1"
    adstock: Literal["geometric", "weibull_cdf", "weibull_pdf"] = "geometric"
    default: ScreenChannelSpace = Field(
        default_factory=ScreenChannelSpace, description="Bounds for channels not listed"
    )
    channels: dict[str, ScreenChannelSpace] = Field(
        default_factory=dict, description="Per-channel bounds by channel_id"
    )
    lambda_hp: ScreenRange = Field(
        default_factory=lambda: _r(0.0, 1.0),
        description="Robyn's lambda_hp: 0 is the weakest ridge penalty searched, 1 the strongest",
    )
    ts_validation: bool = Field(
        default=False, description="Score NRMSE on a validation split (Robyn ts_validation)"
    )
    train_size: ScreenRange = Field(
        default_factory=lambda: _r(0.5, 0.8), description="Training share, with ts_validation"
    )
    use_exposure: bool = Field(
        default=False, description="Model impressions instead of spend (spend still sets ROI)"
    )
    controls: list[str] | None = Field(
        default=None, description="Controls to include (None: all in the snapshot)"
    )
    control_signs: dict[str, Literal["default", "positive", "negative"]] = Field(
        default_factory=dict
    )
    decomposition: Literal["builtin", "none"] = Field(
        default="builtin",
        description="builtin: trend and yearly-season columns fitted by least squares "
        "(stands in for Robyn's Prophet step, which is not ported)",
    )
    intercept: bool = True
    intercept_sign: Literal["non_negative", "unconstrained"] = "non_negative"
    rssd_zero_penalty: bool = True
    calibrate: bool = Field(default=True, description="Use the snapshot's experiments (MAPE.LIFT)")
    algo: Literal["two_points_de", "de", "cma_es", "random_search"] = "two_points_de"
    workers: int = Field(
        default=8, ge=1, le=256, description="Points per round (Robyn's cores): changes the search"
    )
    solver: Literal["glmnet", "exact"] = Field(
        default="glmnet",
        description="glmnet: glmnet's default convergence, as Robyn; exact: the exact ridge",
    )
    window_start: date | None = None
    window_end: date | None = None
    pareto_fronts: int | None = Field(default=None, ge=1, description="None: Robyn's auto")
    min_candidates: int = Field(default=100, ge=1)

    def channel(self, channel_id: str) -> ScreenChannelSpace:
        return self.channels.get(channel_id, self.default)


class ScreenObjectives(BaseModel):
    nrmse: float | None = Field(description="The searched NRMSE (validation with ts_validation)")
    nrmse_train: float | None
    nrmse_val: float | None
    nrmse_test: float | None
    decomp_rssd: float | None = Field(description="Distance of effect shares from spend shares")
    mape_lift: float | None = Field(description="Mean lift-study error; null without studies")
    rsq_train: float | None
    error_score: float | None = Field(description="Robyn's combined, normalised error")


class ScreenChannelHyper(BaseModel):
    theta: float | None = None
    shape: float | None = None
    scale: float | None = None
    alpha: float
    gamma: float
    inflexion: float | None = Field(description="Hill inflexion in adstocked units")


class ScreenTerm(BaseModel):
    """One term of the decomposition over the modelling window."""

    term: str
    coef: float
    contribution: float = Field(description="Total over the window, in KPI units")
    share: float | None = Field(description="Share of the fitted KPI")


class ScreenChannel(BaseModel):
    channel_id: str
    variable: Literal["spend", "exposure"] = Field(
        description="What the channel was modelled on: exposure needs use_exposure and "
        "exposure data for the channel, else spend"
    )
    spend: float = Field(description="Spend over the modelling window")
    contribution: float = Field(description="Modelled incremental KPI over the window")
    roi: float | None = Field(description="Incremental KPI per unit of spend")
    revenue_roi: float | None = Field(
        description="Incremental revenue per unit of spend (KPI ROI x revenue_per_kpi)"
    )
    effect_share: float | None
    spend_share: float | None


class ScreenLift(BaseModel):
    experiment_id: str
    measured: float = Field(description="Measured incremental KPI")
    modelled: float | None = Field(description="Model's estimate over the same days")
    mape: float | None


class ScreenModel(BaseModel):
    sol_id: str = Field(description="Robyn's solID: trial_round_position")
    trial: int
    front: int = Field(description="Pareto front (1 = best)")
    cluster: int | None = None
    top_in_cluster: bool = False
    objectives: ScreenObjectives
    hyperparameters: dict[str, ScreenChannelHyper]
    ridge_lambda: float = Field(description="Ridge penalty (Robyn's lambda)")
    lambda_hp: float
    train_size: float
    decomposition: list[ScreenTerm]
    channels: list[ScreenChannel]
    lift: list[ScreenLift] = Field(default_factory=list)


class ScreenStudy(BaseModel):
    experiment_id: str
    channels: list[str]
    start_date: date
    end_date: date
    lift_abs: float = Field(description="Incremental KPI used, national")
    scope: Literal["immediate", "total"]


class ScreenSkipped(BaseModel):
    experiment_id: str
    reason: str


class ScreenData(BaseModel):
    weeks: int
    first_week: date
    last_week: date
    window_start: date
    window_end: date
    kpi_name: str | None = Field(
        default=None, description="The snapshot's KPI (null if its definition wasn't given)"
    )
    kpi_is_revenue: bool
    revenue_per_kpi: float | None
    channels: list[str]
    controls: list[str]
    decomposition: list[str]
    studies: list[ScreenStudy]
    skipped_experiments: list[ScreenSkipped]


class ScreenEngine(BaseModel):
    name: Literal["caliper-screen"] = "caliper-screen"
    version: str
    port_of: str = "Robyn 3.12.1 (MIT) with nevergrad 1.0.12 (MIT); ridge clean-room (D151)"


class ScreenSettings(BaseModel):
    iterations: int
    trials: int
    seed: int
    space: ScreenSpace


class ScreenTiming(BaseModel):
    seconds: float
    fits_per_second: float


class ScreenResult(BaseModel):
    """What `caliper screen` returns."""

    result_version: Literal["1"] = "1"
    snapshot_id: str | None
    engine: ScreenEngine
    settings: ScreenSettings
    data: ScreenData
    n_models: int
    failed_fits: int
    pareto_fronts: int = Field(description="Fronts kept")
    n_clusters: int | None
    models: list[ScreenModel] = Field(description="Models in the kept fronts, best error first")
    timing: ScreenTiming
    warnings: list[str] = Field(default_factory=list)
