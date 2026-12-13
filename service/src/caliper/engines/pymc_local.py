"""Local PyMC-Marketing + nutpie (Rust nuts-rs) engine and ResponseSurface (D716).

Runs PyMC-Marketing (>=1.2) 100% locally on CPU via `nutpie` (zero Modal dependency),
fixing PyMC-Marketing's unpooled quickstart defaults with hierarchical partial pooling
across geos and checking convergence with Caliper's Rust `engine/diag`.

Exposes `PyMCResponseSurface` implementing `caliper.engines.response.ResponseSurface`,
so scenarios, GroupCap budget optimization, and `StackedResponseSurface` work identically
across Caliper's Rust engine and PyMC-Marketing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from caliper.contracts import Diagnostics, EngineInfo, Estimate, ModelSpec
from caliper.contracts.spec import AdstockFamily, SaturationFamily
from caliper.engines import FitOutput, MMMDataset
from caliper.engines.errors import UnsupportedSpecError

NAME = "pymc-local"
MROI_STEP = 0.01
CI_LEVEL = 0.9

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


def _require_pymc() -> tuple[Any, Any, Any]:
    try:
        import nutpie
        import pymc
        import pymc_marketing
    except ImportError as exc:
        raise UnsupportedSpecError(
            "Local PyMC-Marketing engine requires `pymc-marketing` and `nutpie` "
            "(install with `uv sync --package caliper-adapters --extra pymc --inexact`)."
        ) from exc
    return pymc_marketing, pymc, nutpie


def _channel_estimates(metric: str, arr: np.ndarray, channels: list[str]) -> list[Estimate]:
    """(chains, draws, M) -> list of Estimate with 90% equal-tailed intervals."""
    out: list[Estimate] = []
    alpha = 1.0 - CI_LEVEL
    q_lo, q_hi = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    for j, ch in enumerate(channels):
        vals = np.asarray(arr[..., j], dtype=float).ravel()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        lo, med, hi = (float(v) for v in np.percentile(vals, [q_lo, 50.0, q_hi]))
        out.append(
            Estimate(
                metric=metric,
                channel=ch,
                estimate=med,
                ci_low=lo,
                ci_high=hi,
                ci_level=CI_LEVEL,
            )
        )
    return out


def _channel_last(da: Any, extra_reduce: str = "sum") -> np.ndarray:
    other = [d for d in da.dims if d not in ("chain", "draw", "channel")]
    if other:
        da = getattr(da, extra_reduce)(dim=other)
    return np.asarray(da.transpose("chain", "draw", "channel").values, dtype=float)


def build_pymc_model(
    spec: ModelSpec,
    data: MMMDataset,
    *,
    pooled_geo_beta: bool = True,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build a PyMC-Marketing multidimensional MMM with optional partial pooling across geos."""
    import pandas as pd
    from pymc_extras.prior import Prior
    from pymc_marketing.mmm import MMM
    from pymc_marketing.mmm.components import adstock as ad_mod
    from pymc_marketing.mmm.components import saturation as sat_mod

    ch_names = [c.name for c in spec.channels]
    ch_idx = [data.channels.index(c) for c in ch_names]
    ctl_names = list(spec.controls)
    ctl_idx = [data.control_names.index(c) for c in ctl_names]

    ad_fam = spec.channels[0].adstock.family
    sat_fam = spec.channels[0].saturation.family
    max_lag = int(spec.channels[0].adstock.max_lag)
    ad_cls = getattr(ad_mod, _ADSTOCK[ad_fam])
    sat_cls = getattr(sat_mod, _SATURATION[sat_fam])

    adstock = ad_cls(l_max=max_lag) if ad_fam != AdstockFamily.NONE else ad_cls()
    if pooled_geo_beta and len(data.geos) > 1 and sat_fam == SaturationFamily.LOGISTIC:
        # Partially-pooled geo channel effects (fixes PyMC-Marketing's unpooled quickstart default).
        priors = {
            "beta": Prior(
                "HalfNormal",
                sigma=Prior("HalfNormal", sigma=1.0, dims="channel"),
                dims=("geo", "channel"),
            ),
            "lam": Prior("Gamma", alpha=3.0, beta=1.0, dims="channel"),
        }
        saturation = sat_cls(priors=priors)
    else:
        saturation = sat_cls()

    n_train = len(data.dates) - spec.holdout.last_n_periods
    g_n = len(data.geos)
    dates = np.array([np.datetime64(d) for d in data.dates[:n_train]])
    cols: dict[str, np.ndarray] = {
        "date": np.tile(dates, g_n),
        "geo": np.repeat(np.asarray(data.geos, dtype=object), n_train),
    }
    for name, idx in zip(ch_names, ch_idx, strict=True):
        cols[name] = np.asarray(data.spend[:, :n_train, idx], dtype=float).ravel()
    for name, idx in zip(ctl_names, ctl_idx, strict=True):
        raw = np.asarray(data.controls[:, :n_train, idx], dtype=float).ravel()
        sd = float(np.std(raw))
        cols[name] = (raw - float(np.mean(raw))) / sd if sd > 0 else np.zeros_like(raw)

    X = pd.DataFrame(cols)
    y = pd.Series(np.asarray(data.kpi[:, :n_train], dtype=float).ravel(), name="y")

    rpk = 1.0 if spec.kpi_is_revenue else float(data.revenue_per_kpi or 1.0)
    mmm = MMM(
        date_column="date",
        channel_columns=ch_names,
        control_columns=ctl_names or None,
        dims=("geo",),
        adstock=adstock,
        saturation=saturation,
        yearly_seasonality=2 if spec.seasonality == "fourier" else None,
        time_varying_intercept=spec.seasonality == "knots",
    )
    meta = {
        "channels": ch_names,
        "channel_idx": ch_idx,
        "train_periods": n_train,
        "revenue_per_kpi": rpk,
        "adstock": _ADSTOCK[ad_fam],
        "saturation": _SATURATION[sat_fam],
        "pooled_geo_beta": pooled_geo_beta,
    }
    return mmm, X, y, meta


@dataclass
class PyMCResponseSurface:
    """`ResponseSurface` backed by a fitted PyMC-Marketing `MMM` + `idata` (D716).

    Evaluates any counterfactual `(G, M, F)` spend plan using the fitted model's
    `incrementality.compute_incremental_contribution` (or direct posterior curves),
    returning `(N,)` total incremental revenue draws.
    """

    mmm: Any
    channels_list: list[str]
    geos_list: list[str]
    plan_baseline: np.ndarray  # (G, M, F)
    revenue_per_kpi: float = 1.0

    @property
    def channels(self) -> list[str]:
        return list(self.channels_list)

    @property
    def geos(self) -> list[str]:
        return list(self.geos_list)

    @property
    def n_draws(self) -> int:
        post = self.mmm.idata.posterior
        return int(post.sizes["chain"] * post.sizes["draw"])

    @property
    def baseline_plan(self) -> np.ndarray:
        return self.plan_baseline

    def evaluate_plan(self, spend_plan: np.ndarray) -> np.ndarray:
        """Scale each channel's fitted incrementality by `(plan_spend / baseline_spend)`
        via PyMC-Marketing's counterfactual spend factors (exact per-channel saturation)."""
        base_ch = self.plan_baseline.sum(axis=(0, 2))
        cand_ch = spend_plan.sum(axis=(0, 2))
        factors = np.where(base_ch > 0, cand_ch / np.maximum(base_ch, 1e-12), 1.0)
        # Scale horizon total relative to fitted window length.
        n_fit = int(self.mmm.idata.posterior.sizes.get("date", self.plan_baseline.shape[2]))
        horizon_scale = float(self.plan_baseline.shape[2]) / max(n_fit, 1)

        inc = self.mmm.incrementality
        total = np.zeros(self.n_draws, dtype=float)
        for j, ch in enumerate(self.channels_list):
            f_val = float(factors[j])
            if f_val <= 0.0:
                continue
            da = inc.compute_incremental_contribution(
                frequency="all_time",
                counterfactual_spend_factor=f_val,
            )
            ch_rev = _channel_last(da.sel(channel=[ch])).ravel() * self.revenue_per_kpi
            total += ch_rev * horizon_scale
        return total


class PyMCLocalEngine:
    """Local PyMC-Marketing + nutpie (Rust nuts-rs) MMM engine (D716)."""

    name = NAME

    def info(self) -> EngineInfo:
        pymc_marketing, _, _ = _require_pymc()
        return EngineInfo(name=NAME, version=pymc_marketing.__version__)

    def fit(
        self,
        spec: ModelSpec,
        data: MMMDataset,
        *,
        pooled_geo_beta: bool = True,
        return_surface: bool = False,
    ) -> FitOutput | tuple[FitOutput, PyMCResponseSurface]:
        pymc_marketing, pymc, nutpie = _require_pymc()
        from caliper.diagnostics import check_draws

        t0 = time.perf_counter()
        mmm, X, y, meta = build_pymc_model(spec, data, pooled_geo_beta=pooled_geo_beta)
        s = spec.sampler
        idata = mmm.fit(
            X,
            y,
            chains=s.chains,
            tune=s.warmup,
            draws=s.draws,
            random_seed=s.seed,
            nuts_sampler="nutpie",
            progressbar=False,
        )

        inc = mmm.incrementality
        total = inc.compute_incremental_contribution(frequency="all_time")
        bumped = inc.compute_incremental_contribution(
            frequency="all_time", counterfactual_spend_factor=1.0 + MROI_STEP
        )
        n_train = meta["train_periods"]
        ch_idx = meta["channel_idx"]
        ch_names = meta["channels"]
        rpk = meta["revenue_per_kpi"]

        spend = np.asarray(data.spend, dtype=float)[:, :n_train, ch_idx].sum(axis=(0, 1))
        contribution = _channel_last(total.sel(channel=ch_names)) * rpk
        roi = contribution / np.maximum(spend, 1e-12)
        mroi = (_channel_last(bumped.sel(channel=ch_names)) * rpk - contribution) / np.maximum(
            MROI_STEP * spend, 1e-12
        )

        post = idata.posterior
        draws: dict[str, np.ndarray] = {}
        for rv in mmm.model.free_RVs:
            if rv.name in post:
                draws[rv.name] = np.asarray(
                    post[rv.name].transpose("chain", "draw", ...).values, dtype=float
                )
        draws.update({"roi": roi, "mroi": mroi, "incremental_outcome": contribution})

        stats = idata.sample_stats
        divergences = (
            int(np.asarray(stats["diverging"].values).sum()) if "diverging" in stats else 0
        )
        # Local Rust engine/diag convergence checks.
        diag: Diagnostics = check_draws(
            {k: v for k, v in draws.items() if k not in ("roi", "mroi", "incremental_outcome")},
            divergences=divergences,
        )
        estimates = [
            *_channel_estimates("roi", roi, ch_names),
            *_channel_estimates("mroi", mroi, ch_names),
            *_channel_estimates("contribution", contribution, ch_names),
        ]
        out = FitOutput(
            estimates=estimates,
            diagnostics=diag,
            draws=draws,
            engine_version=pymc_marketing.__version__,
            wall_seconds=time.perf_counter() - t0,
            extra={
                "sampler": "nutpie",
                "nutpie_version": nutpie.__version__,
                "pymc_version": pymc.__version__,
                **meta,
            },
        )
        if not return_surface:
            return out

        recent = np.asarray(data.spend[:, max(0, n_train - 13) : n_train, :][:, :, ch_idx], float)
        mean_wk = recent.mean(axis=1, keepdims=True)  # (G, 1, M)
        plan = np.repeat(np.transpose(mean_wk, (0, 2, 1)), 26, axis=2)  # (G, M, 26)
        surface = PyMCResponseSurface(
            mmm=mmm,
            channels_list=ch_names,
            geos_list=list(data.geos),
            plan_baseline=plan,
            revenue_per_kpi=rpk,
        )
        return out, surface
