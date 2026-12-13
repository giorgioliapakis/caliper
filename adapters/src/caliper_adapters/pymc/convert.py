"""Caliper ModelSpec + MMMDataset -> PyMC-Marketing (>=1.2) multidimensional MMM.

`plan()` validates in plain Python (runs locally and in CI). `to_pymc()` builds
the model and the long-format X / y frames; it imports PyMC-Marketing and only
runs inside the Modal image.

Mapping:
- geo-level data -> `MMM(dims=("geo",))`, partially pooled across geos.
- Channels are fitted on spend (PyMC-Marketing's ROI is contribution / channel
  input, so the input must be spend). Specs that ask for exposure
  (`exposure_column`) are rejected until exposure modelling, with spend kept
  separately for ROI, is supported: silently fitting spend instead changes the
  modelled response whenever CPM moves.
- Controls are standardised (PyMC-Marketing doesn't scale them).
- seasonality: "fourier" -> yearly_seasonality=2, "knots" -> time-varying
  intercept (HSGP), the closest analogue of Meridian's knots; "none" -> neither.
- Hill saturation maps to `HillSaturationSigmoid`: PyMC-Marketing's
  `HillSaturation` has a non-finite gradient at zero spend (x**s at x=0), so
  nutpie can't initialise on data with zero-spend weeks. Logistic maps directly.
- ROI priors are not supported: PyMC-Marketing puts priors on coefficients, and
  calibrating ROI goes through lift tests, which this adapter doesn't wire yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from caliper.contracts import ModelSpec
from caliper.contracts.spec import AdstockFamily, SaturationFamily
from caliper.engines import MMMDataset
from caliper_adapters.checks import require_grain, require_observed_kpi
from caliper_adapters.errors import UnsupportedSpecError

_ADSTOCK = {
    AdstockFamily.GEOMETRIC: "GeometricAdstock",
    AdstockFamily.BINOMIAL: "BinomialAdstock",
    AdstockFamily.DELAYED: "DelayedAdstock",
    AdstockFamily.WEIBULL_CDF: "WeibullCDFAdstock",
    AdstockFamily.WEIBULL_PDF: "WeibullPDFAdstock",
    AdstockFamily.NONE: "NoAdstock",
}
_SATURATION = {
    SaturationFamily.LOGISTIC: "LogisticSaturation",
    SaturationFamily.HILL: "HillSaturationSigmoid",
    SaturationFamily.TANH: "TanhSaturation",
    SaturationFamily.MICHAELIS_MENTEN: "MichaelisMentenSaturation",
}
#: Which posterior variable is the adstock decay, per adstock class.
DECAY_PARAM = {"GeometricAdstock": "adstock_alpha", "DelayedAdstock": "adstock_alpha"}


@dataclass
class PymcPlan:
    channels: list[str]
    channel_idx: list[int]
    control_idx: list[int]
    control_names: list[str]
    adstock: str
    saturation: str
    max_lag: int
    yearly_seasonality: int | None
    time_varying_intercept: bool
    revenue_per_kpi: float  # 1.0 when the KPI is revenue
    train_periods: int
    chains: int
    tune: int
    draws: int
    seed: int


def plan(spec: ModelSpec, data: MMMDataset) -> PymcPlan:
    problems: list[str] = []
    idx = []
    for ch in spec.channels:
        if ch.name not in data.channels:
            problems.append(f"channel {ch.name!r} is not in the dataset {data.channels}")
            continue
        idx.append(data.channels.index(ch.name))
        if ch.exposure_column is not None:
            problems.append(
                f"channel {ch.name!r} asks for exposure ({ch.exposure_column!r}); the "
                "PyMC-Marketing adapter fits on spend only. Remove exposure_column to fit on "
                "spend, or use Meridian for an exposure-based model"
            )
        if ch.roi_prior is not None:
            problems.append(
                f"channel {ch.name!r}: the PyMC-Marketing adapter doesn't support ROI priors "
                "(its priors are on coefficients; ROI calibration needs lift tests)"
            )
        if ch.saturation.family not in _SATURATION:
            problems.append(f"channel {ch.name!r}: unsupported saturation {ch.saturation.family}")
    families = {ch.adstock.family for ch in spec.channels}
    sats = {ch.saturation.family for ch in spec.channels}
    lags = {ch.adstock.max_lag for ch in spec.channels}
    if len(families) > 1 or len(sats) > 1:
        problems.append("PyMC-Marketing uses one adstock and one saturation for all channels")
    if len(lags) > 1:
        problems.append(
            f"PyMC-Marketing uses one max_lag (l_max) for all channels; got {sorted(lags)}"
        )
    if min(lags) < 1:
        problems.append("PyMC-Marketing needs max_lag >= 1")

    control_idx = []
    for name in spec.controls:
        if name not in data.control_names:
            problems.append(f"control {name!r} is not in the dataset {data.control_names}")
        else:
            control_idx.append(data.control_names.index(name))

    if spec.kpi_is_revenue:
        rpk = 1.0
    elif data.revenue_per_kpi is None:
        problems.append("non-revenue KPI needs revenue_per_kpi in the dataset to report ROI")
        rpk = 1.0
    else:
        rpk = float(data.revenue_per_kpi)

    n_train = len(data.dates) - spec.holdout.last_n_periods
    if n_train < 2:
        problems.append(f"holdout of {spec.holdout.last_n_periods} periods leaves no training data")
    if spec.knots is not None:
        problems.append(
            "PyMC-Marketing's time-varying intercept has no knot count; leave `knots` unset"
        )

    if problems:
        raise UnsupportedSpecError("; ".join(problems))
    require_grain(spec, data)
    require_observed_kpi(data)

    return PymcPlan(
        channels=[ch.name for ch in spec.channels],
        channel_idx=idx,
        control_idx=control_idx,
        control_names=list(spec.controls),
        adstock=_ADSTOCK[families.pop()],
        saturation=_SATURATION[sats.pop()],
        max_lag=lags.pop(),
        yearly_seasonality=2 if spec.seasonality == "fourier" else None,
        time_varying_intercept=spec.seasonality == "knots",
        revenue_per_kpi=rpk,
        train_periods=n_train,
        chains=spec.sampler.chains,
        tune=spec.sampler.warmup,
        draws=spec.sampler.draws,
        seed=spec.sampler.seed,
    )


def long_frames(p: PymcPlan, data: MMMDataset):
    """Long-format X (date, geo, channels..., controls...) and y for the training periods."""
    import pandas as pd

    T = p.train_periods
    G = len(data.geos)
    dates = np.array([np.datetime64(d) for d in data.dates[:T]])
    cols: dict[str, np.ndarray] = {
        "date": np.tile(dates, G),
        "geo": np.repeat(np.asarray(data.geos, dtype=object), T),
    }
    spend = np.asarray(data.spend, dtype=float)[:, :T, :]
    for j, i in enumerate(p.channel_idx):
        cols[p.channels[j]] = spend[:, :, i].reshape(-1)
    if p.control_idx:
        ctrl = np.asarray(data.controls, dtype=float)[:, :T, :]
        for j, i in enumerate(p.control_idx):
            v = ctrl[:, :, i].reshape(-1)
            sd = v.std()
            cols[p.control_names[j]] = (v - v.mean()) / (sd if sd > 0 else 1.0)
    X = pd.DataFrame(cols)
    y = pd.Series(np.asarray(data.kpi, dtype=float)[:, :T].reshape(-1), name="y")
    return X, y


def to_pymc(spec: ModelSpec, data: MMMDataset):
    """(model, X, y). The model is unfitted."""
    from pymc_marketing.mmm import MMM
    from pymc_marketing.mmm.components import adstock as ad
    from pymc_marketing.mmm.components import saturation as sat

    p = plan(spec, data)
    X, y = long_frames(p, data)
    if len(data.geos) == 1:
        X = X.drop(columns="geo")
    kwargs = {}
    if p.yearly_seasonality:
        kwargs["yearly_seasonality"] = p.yearly_seasonality
    if p.control_names:
        kwargs["control_columns"] = p.control_names
    mmm = MMM(
        date_column="date",
        channel_columns=p.channels,
        target_column="y",
        dims=("geo",) if len(data.geos) > 1 else None,
        adstock=getattr(ad, p.adstock)(l_max=p.max_lag),
        saturation=getattr(sat, p.saturation)(),
        time_varying_intercept=p.time_varying_intercept,
        **kwargs,
    )
    return mmm, X, y
