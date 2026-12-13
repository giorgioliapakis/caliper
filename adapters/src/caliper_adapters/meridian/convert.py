"""Caliper ModelSpec + MMMDataset -> Meridian 2.1 InputData, ModelSpec and priors.

`plan()` does all the checking in plain Python, so unsupported specs fail fast
on the local side (and in CI) without Meridian installed. `to_meridian()` and
`meridian_model_spec()` import Meridian and only run inside the Modal image.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from caliper.contracts import ModelSpec
from caliper.contracts.spec import AdstockFamily, SaturationFamily
from caliper.engines import MMMDataset, model_population
from caliper_adapters.checks import (
    require_geo_variation,
    require_grain,
    require_observed_kpi,
    require_separable_channels,
)
from caliper_adapters.errors import UnsupportedSpecError

#: Meridian's default ROI prior, LogNormal(0.2, 0.9), used for channels without one.
DEFAULT_ROI_MU = 0.2
DEFAULT_ROI_SIGMA = 0.9

_ADSTOCK = {AdstockFamily.GEOMETRIC: "geometric", AdstockFamily.BINOMIAL: "binomial"}


@dataclass
class MeridianPlan:
    """Everything needed to build Meridian objects, already validated."""

    channels: list[str]
    channel_idx: list[int]
    use_exposure: list[bool]
    control_idx: list[int]
    control_names: list[str]
    kpi_type: str  # revenue | non_revenue
    revenue_per_kpi: float | None
    max_lag: int
    adstock_decay_spec: dict[str, str]
    knots: int | None
    holdout_periods: int
    roi_mu: list[float] = field(default_factory=list)
    roi_sigma: list[float] = field(default_factory=list)
    n_chains: int = 4
    n_adapt: int = 500
    n_burnin: int = 500
    n_keep: int = 1000
    seed: int = 0


def plan(spec: ModelSpec, data: MMMDataset) -> MeridianPlan:
    """Validate a spec against Meridian's capabilities and the dataset.

    Raises UnsupportedSpecError (listing every spec problem), then TimeGrainError
    if the calendar isn't weekly, then GeoInvariantError if a control or channel is
    the same in every geo under one knot per period (which Meridian refuses, D161),
    then CollinearChannelsError if channels move in lockstep (D310),
    then KpiUnobservedError if any KPI cell is missing.
    """
    problems: list[str] = []

    if spec.time_grain != "week":
        problems.append("Meridian adapter supports weekly data only (time_grain='week')")
    if spec.sampler.target_accept is not None:
        problems.append(
            "sampler.target_accept is a Caliper engine setting; the Meridian adapter keeps "
            "Meridian's own step-size adaptation"
        )
    if len(data.geos) < 2:
        problems.append("Meridian adapter builds geo-level models; the dataset has one geo")

    idx, use_exposure = [], []
    for ch in spec.channels:
        if ch.name not in data.channels:
            problems.append(f"channel {ch.name!r} is not in the dataset {data.channels}")
            continue
        idx.append(data.channels.index(ch.name))
        if ch.exposure_column is not None and data.exposure is None:
            problems.append(f"channel {ch.name!r} wants exposure but the dataset has none")
        use_exposure.append(ch.exposure_column is not None and data.exposure is not None)
        if ch.saturation.family != SaturationFamily.HILL:
            problems.append(
                f"channel {ch.name!r}: Meridian only supports Hill saturation, "
                f"not {ch.saturation.family.value!r}"
            )
        if ch.adstock.family not in _ADSTOCK:
            problems.append(
                f"channel {ch.name!r}: Meridian supports geometric or binomial adstock, "
                f"not {ch.adstock.family.value!r}"
            )
    lags = {ch.adstock.max_lag for ch in spec.channels}
    if len(lags) > 1:
        problems.append(f"Meridian uses one max_lag for all channels; spec has {sorted(lags)}")

    control_idx = []
    for name in spec.controls:
        if name not in data.control_names:
            problems.append(f"control {name!r} is not in the dataset {data.control_names}")
        else:
            control_idx.append(data.control_names.index(name))

    if spec.kpi_is_revenue:
        kpi_type, rpk = "revenue", None
    else:
        if data.revenue_per_kpi is None:
            problems.append(
                "non-revenue KPI needs revenue_per_kpi in the dataset "
                "(ROI priors are on revenue); Meridian's KPI-only mode isn't supported"
            )
        kpi_type, rpk = "non_revenue", data.revenue_per_kpi

    if spec.seasonality == "fourier":
        problems.append(
            "Meridian models time effects with knots; seasonality='fourier' isn't supported"
        )
    # None is Meridian's default for a geo model: one knot per period
    knots = spec.knots if spec.seasonality == "knots" else 1

    n_holdout = spec.holdout.last_n_periods
    if n_holdout >= len(data.dates):
        problems.append(f"holdout of {n_holdout} periods leaves no training data")

    if problems:
        raise UnsupportedSpecError("; ".join(problems))
    require_grain(spec, data)
    require_geo_variation(spec, data)
    require_separable_channels(spec, data)
    require_observed_kpi(data)

    roi_mu = [ch.roi_prior.mu if ch.roi_prior else DEFAULT_ROI_MU for ch in spec.channels]
    roi_sigma = [ch.roi_prior.sigma if ch.roi_prior else DEFAULT_ROI_SIGMA for ch in spec.channels]
    warmup = spec.sampler.warmup
    n_adapt = max(1, warmup - warmup // 2)
    return MeridianPlan(
        channels=[ch.name for ch in spec.channels],
        channel_idx=idx,
        use_exposure=use_exposure,
        control_idx=control_idx,
        control_names=list(spec.controls),
        kpi_type=kpi_type,
        revenue_per_kpi=rpk,
        max_lag=lags.pop(),
        adstock_decay_spec={ch.name: _ADSTOCK[ch.adstock.family] for ch in spec.channels},
        knots=knots,
        holdout_periods=n_holdout,
        roi_mu=roi_mu,
        roi_sigma=roi_sigma,
        n_chains=spec.sampler.chains,
        n_adapt=n_adapt,
        n_burnin=warmup // 2,
        n_keep=spec.sampler.draws,
        seed=spec.sampler.seed,
    )


def media_arrays(p: MeridianPlan, data: MMMDataset) -> tuple[np.ndarray, np.ndarray]:
    """(media, media_spend), each (G, T, C) in spec channel order."""
    spend = np.asarray(data.spend, dtype=float)[:, :, p.channel_idx]
    media = spend.copy()
    for j, (i, exp) in enumerate(zip(p.channel_idx, p.use_exposure, strict=True)):
        if exp:
            media[:, :, j] = np.asarray(data.exposure, dtype=float)[:, :, i]
    return media, spend


def to_meridian(spec: ModelSpec, data: MMMDataset):
    """Build a Meridian `InputData` (geo-level)."""
    from meridian.data import nd_array_input_data_builder as ndb

    p = plan(spec, data)
    b = ndb.NDArrayInputDataBuilder(kpi_type=p.kpi_type)
    b.time_coords = [d.isoformat() for d in data.dates]
    b.media_time_coords = [d.isoformat() for d in data.dates]
    b.geos = list(data.geos)
    b = b.with_kpi(np.asarray(data.kpi, dtype=float))
    # the same per-region scale the Caliper engine fits with (`ModelSpec.geo_scale`, D381)
    b = b.with_population(
        np.asarray(model_population(spec.geo_scale, data, spec.holdout.last_n_periods), dtype=float)
    )
    if p.revenue_per_kpi is not None:
        b = b.with_revenue_per_kpi(np.full((len(data.geos), len(data.dates)), p.revenue_per_kpi))
    if p.control_idx:
        controls = np.asarray(data.controls, dtype=float)[:, :, p.control_idx]
        b = b.with_controls(controls, control_names=p.control_names)
    media, spend = media_arrays(p, data)
    b = b.with_media(m_nd=media, ms_nd=spend, media_channels=p.channels)
    return b.build()


def meridian_model_spec(spec: ModelSpec, data: MMMDataset):
    """Build a Meridian `ModelSpec` with ROI priors, adstock and knots from the Caliper spec."""
    from meridian import backend
    from meridian import constants as mc
    from meridian.model import prior_distribution
    from meridian.model import spec as mspec

    p = plan(spec, data)
    prior = prior_distribution.PriorDistribution(
        roi_m=backend.tfd.LogNormal(
            np.asarray(p.roi_mu, dtype=backend.np_float_dtype),
            np.asarray(p.roi_sigma, dtype=backend.np_float_dtype),
            name=mc.ROI_M,
        )
    )
    holdout = None
    if p.holdout_periods:
        start = data.dates[len(data.dates) - p.holdout_periods].isoformat()
        holdout = mspec.HoldoutSpec(spec=[mspec.DateRange(start_date=start, end_date=None)])
    decay = p.adstock_decay_spec
    return mspec.ModelSpec(
        prior=prior,
        media_prior_type=mc.TREATMENT_PRIOR_TYPE_ROI,
        max_lag=p.max_lag,
        adstock_decay_spec=next(iter(decay.values())) if len(set(decay.values())) == 1 else decay,
        saturation_spec=mc.HILL,
        knots=p.knots,
        holdout=holdout,
    )
