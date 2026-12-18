"""Model specification: the versioned input to every engine.

A spec fully describes a model so a run can be reproduced from it. Its hash
identifies the model in run manifests and lineage.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class AdstockFamily(StrEnum):
    GEOMETRIC = "geometric"
    BINOMIAL = "binomial"
    WEIBULL_CDF = "weibull_cdf"
    WEIBULL_PDF = "weibull_pdf"
    DELAYED = "delayed"
    NONE = "none"


class SaturationFamily(StrEnum):
    HILL = "hill"
    LOGISTIC = "logistic"
    TANH = "tanh"
    MICHAELIS_MENTEN = "michaelis_menten"


class LogNormalPrior(BaseModel):
    """Prior on a positive quantity (e.g. ROI): log of it is Normal(mu, sigma)."""

    family: Literal["lognormal"] = "lognormal"
    mu: float
    sigma: float = Field(gt=0)


class Adstock(BaseModel):
    family: AdstockFamily = AdstockFamily.GEOMETRIC
    max_lag: int = Field(default=8, ge=0, le=365, description="Longest carryover, in time steps")


class Saturation(BaseModel):
    family: SaturationFamily = SaturationFamily.HILL


class CalibrationPeriod(BaseModel):
    """Dates an experiment measured, both inclusive."""

    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> CalibrationPeriod:
        if self.end < self.start:
            raise ValueError("end is before start")
        return self


class CalibrationSource(BaseModel):
    """One experiment's part in a channel's ROI prior (D202)."""

    experiment_id: str
    period: CalibrationPeriod = Field(description="The test's dates inside the fitted window")
    roi: float = Field(description="The ROI the experiment implies (revenue per unit of spend)")
    roi_se: float = Field(gt=0, description="Its standard error, from the reported interval")
    weight: float = Field(
        ge=0, le=1, description="Its share of the spend the prior's ROI is measured over"
    )


class RoiCalibration(BaseModel):
    """Which experiments shaped a channel's ROI prior, and over which dates (D202).

    With a calibration, the channel's `roi_prior` is a prior on the ROI of the spend in
    `periods` only (Meridian's `roi_calibration_period`): the outcome lost by setting
    that spend to zero, carryover included, over that spend. Reported ROI is still over
    the whole fitted window."""

    periods: list[CalibrationPeriod] = Field(min_length=1)
    roi: float = Field(description="Combined ROI over the periods (spend-weighted)")
    roi_se: float = Field(gt=0)
    experiments: list[CalibrationSource] = Field(min_length=1)
    prior_rule: Literal["product"] | None = Field(
        default=None,
        description="How the experiments enter the model (D258). `product`: `roi_prior` is "
        "the channel's prior before the tests and the engine multiplies it by their Gaussian "
        "likelihood on ROI, N(roi; ROI, roi_se), exactly. Unset: Meridian's recipe, "
        "`roi_prior` is the tests' distribution and replaces the prior (D202).",
    )


class ChannelSpec(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9_]+$")
    spend_column: str
    exposure_column: str | None = Field(
        default=None, description="Impressions or similar; spend is used if absent"
    )
    adstock: Adstock = Field(default_factory=Adstock)
    saturation: Saturation = Field(default_factory=Saturation)
    roi_prior: LogNormalPrior | None = Field(
        default=None, description="Prior on ROI; set from experiments via calibration"
    )
    calibration: RoiCalibration | None = Field(
        default=None,
        description="Set by `caliper fit --calibrate`: the experiments behind `roi_prior` and "
        "the dates it applies to (D202). Unset: the prior is on ROI over the whole window.",
    )

    @model_validator(mode="after")
    def _calibration_needs_prior(self) -> ChannelSpec:
        if self.calibration is not None and self.roi_prior is None:
            raise ValueError("calibration is set but roi_prior isn't")
        return self


class SamplerSettings(BaseModel):
    chains: int = Field(default=4, ge=1, le=64)
    warmup: int = Field(default=1000, ge=0)
    draws: int = Field(default=1000, ge=1)
    seed: int = Field(default=0, ge=0)
    target_accept: float | None = Field(
        default=None,
        gt=0.5,
        lt=1.0,
        description="NUTS step-size target acceptance. Default (unset): 0.85, Meridian's. "
        "Higher (0.95) takes smaller steps: slower, but fewer divergences in the funnels of "
        "few-region models (D205, D384). The Caliper engine only.",
    )
    init_radius: float | None = Field(
        default=None,
        gt=0.0,
        le=4.0,
        description="Half-width r for Uniform(-r, r) unconstrained NUTS initialisation "
        "(default unset -> 2.0, Stan's). Smaller values (e.g. 0.5) keep chains out of extreme "
        "eta_m funnels during warmup (D715). The Caliper engine only.",
    )


class Holdout(BaseModel):
    """Out-of-sample evaluation. The final evaluation set is never shown to search agents."""

    last_n_periods: int = Field(default=0, ge=0)


#: ModelSpec fields added after spec version 1 shipped (D161): not in the hash while unset.
_OMIT_WHEN_UNSET = ("knots", "likelihood", "geo_scale", "geo_trend", "changepoints")
#: The same for SamplerSettings fields (D384, D715).
_SAMPLER_OMIT_WHEN_UNSET = ("target_accept", "init_radius")
#: The same for ChannelSpec fields (D202).
_CHANNEL_OMIT_WHEN_UNSET = ("calibration",)


class ModelSpec(BaseModel):
    """A complete, reproducible description of one MMM."""

    spec_version: Literal["1"] = "1"
    kpi: str = Field(
        description="The KPI's name, as in the loaded dataset's dataset.yaml (`kpi.name`), "
        "e.g. revenue"
    )
    kpi_is_revenue: bool = True
    time_grain: Literal["day", "week"] = "week"
    geo_level: str = Field(
        default="region",
        description="The dataset's geo unit (dataset.yaml `geo_unit`: country, region or market)",
    )
    channels: list[ChannelSpec] = Field(min_length=1)
    controls: list[str] = Field(
        default_factory=list,
        description="Control names from the dataset's controls_daily table (`control_name`)",
    )
    seasonality: Literal["none", "fourier", "knots"] = "knots"
    knots: int | None = Field(
        default=None,
        ge=1,
        description="With seasonality='knots': how many knots the time baseline has, equally "
        "spaced. Default (unset): one per period, Meridian's default for geo models. Use fewer "
        "than the number of periods (e.g. one per 4 weeks) when a control or channel is the "
        "same in every geo, which one knot per period can't tell apart from time (D161).",
    )
    likelihood: Literal["normal", "poisson", "negative_binomial"] | None = Field(
        default=None,
        description="The KPI's likelihood. Default (unset): normal, Meridian's. For a count "
        "KPI (orders, sign-ups) with small counts, poisson or negative_binomial (overdispersed "
        "counts) models the counts themselves, with the same mean structure (D204). Needs "
        "whole, non-negative KPI values; the Caliper engine only.",
    )
    geo_scale: Literal["population", "kpi"] | None = Field(
        default=None,
        description="What each region's KPI and media are divided by before fitting. Default "
        "(unset) or 'population': its population, Meridian's. 'kpi': its mean KPI per "
        "person over the training periods, holdout excluded, times its population and "
        "rescaled to the total population, so a region's baseline is its own level times "
        "one national shape. Use it when regions differ in more than size: with population "
        "scaling, regions whose baseline swings more than their size explains push that "
        "swing onto media that follows demand (D380, D381, D390).",
    )
    geo_trend: bool | None = Field(
        default=None,
        description="Add a hierarchically shrunk per-region linear time trend (centred across "
        "geos, so national knots keep the shared trend). Absorbs differential regional growth "
        "rates that otherwise inflate media credit (D703, D712). Default (unset/False): off.",
    )
    changepoints: dict[str, list[date]] | None = Field(
        default=None,
        description="Optional per-channel changepoint dates for partially-pooled time-varying "
        "media effects (Meridian-style piecewise-constant intervals shrunk toward static ROI). "
        "Maps channel name -> sorted list of change dates. Future budget projections use the "
        "most recent interval.",
    )
    sampler: SamplerSettings = Field(default_factory=SamplerSettings)
    holdout: Holdout = Field(default_factory=Holdout)

    @model_validator(mode="after")
    def _unique_channels(self) -> ModelSpec:
        names = [c.name for c in self.channels]
        if len(names) != len(set(names)):
            raise ValueError("channel names must be unique")
        if self.changepoints:
            known = set(names)
            unknown = sorted(set(self.changepoints) - known)
            if unknown:
                raise ValueError(f"changepoints reference unknown channels: {unknown}")
        return self

    @model_validator(mode="after")
    def _knots_need_knot_seasonality(self) -> ModelSpec:
        if self.knots is not None and self.seasonality != "knots":
            raise ValueError(
                f"knots is set but seasonality is {self.seasonality!r}; knots apply only with "
                "seasonality='knots'"
            )
        return self

    def canonical_json(self) -> str:
        """Stable JSON: sorted keys, no whitespace. Basis for the spec hash.

        Fields added after a spec version shipped are left out while unset, so
        specs written before them keep their hash (and their cached fits)."""
        body = self.model_dump(mode="json")
        for name in _OMIT_WHEN_UNSET:
            if body.get(name) is None:
                body.pop(name, None)
        if body.get("geo_scale") == "population":
            body.pop("geo_scale")  # the default spelt out: the same model, the same hash
        for name in _SAMPLER_OMIT_WHEN_UNSET:
            if (body.get("sampler") or {}).get(name) is None:
                (body.get("sampler") or {}).pop(name, None)
        for ch in body.get("channels", []):
            for name in _CHANNEL_OMIT_WHEN_UNSET:
                if ch.get(name) is None:
                    ch.pop(name, None)
            cal = ch.get("calibration")
            if cal is not None and cal.get("prior_rule") is None:
                cal.pop("prior_rule", None)  # Meridian-rule calibrations keep their hash
        return json.dumps(body, sort_keys=True, separators=(",", ":"))

    def spec_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()
