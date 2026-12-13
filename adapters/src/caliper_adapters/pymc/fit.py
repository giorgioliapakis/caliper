"""Fit PyMC-Marketing with nutpie and summarise it as a FitOutput. Runs only inside Modal."""

from __future__ import annotations

import time

import numpy as np

from caliper.contracts import Diagnostics, ModelSpec
from caliper.engines import FitOutput, MMMDataset
from caliper_adapters.pymc.convert import DECAY_PARAM, plan, to_pymc
from caliper_adapters.summarize import channel_estimates

MROI_STEP = 0.01


def _channel_last(da, extra_reduce: str = "sum") -> np.ndarray:
    """DataArray with (chain, draw, channel, *other) -> (chain, draw, channel), reducing others."""
    other = [d for d in da.dims if d not in ("chain", "draw", "channel")]
    if other:
        da = getattr(da, extra_reduce)(dim=other)
    return np.asarray(da.transpose("chain", "draw", "channel").values, dtype=float)


def fit_pymc(spec: ModelSpec, data: MMMDataset) -> FitOutput:
    import pymc_marketing

    t0 = time.perf_counter()
    p = plan(spec, data)
    mmm, X, y = to_pymc(spec, data)
    t_build = time.perf_counter()
    mmm.sample_prior_predictive(X, y, samples=min(p.draws, 500), random_seed=p.seed)
    t_prior = time.perf_counter()
    idata = mmm.fit(
        X,
        y,
        chains=p.chains,
        tune=p.tune,
        draws=p.draws,
        random_seed=p.seed,
        nuts_sampler="nutpie",
        progressbar=False,
    )
    t_post = time.perf_counter()

    inc = mmm.incrementality
    total = inc.compute_incremental_contribution(frequency="all_time")
    bumped = inc.compute_incremental_contribution(
        frequency="all_time", counterfactual_spend_factor=1.0 + MROI_STEP
    )
    t_analysis = time.perf_counter()

    spend = np.asarray(data.spend, dtype=float)[:, : p.train_periods, p.channel_idx].sum(
        axis=(0, 1)
    )
    contribution = _channel_last(total.sel(channel=p.channels)) * p.revenue_per_kpi
    roi = contribution / spend
    mroi = _channel_last(bumped.sel(channel=p.channels)) * p.revenue_per_kpi / (MROI_STEP * spend)

    post = idata.posterior
    free = [rv.name for rv in mmm.model.free_RVs if rv.name in post]
    draws = {}
    for name in free:
        da = post[name]
        draws[name] = np.asarray(da.transpose("chain", "draw", ...).values)
    draws.update({"roi": roi, "mroi": mroi, "incremental_outcome": contribution})

    stats = idata.sample_stats
    divergences = int(np.asarray(stats["diverging"].values).sum()) if "diverging" in stats else 0
    # R-hat and ESS are computed locally from the returned draws (caliper.diagnostics, D108).
    diagnostics = Diagnostics(
        divergences=divergences, converged=False, problems=["not yet checked locally"]
    )

    estimates = [
        *channel_estimates("roi", roi, p.channels),
        *channel_estimates("mroi", mroi, p.channels),
        *channel_estimates("contribution", contribution, p.channels),
    ]
    decay_name = DECAY_PARAM.get(p.adstock)
    if decay_name and decay_name in post:
        decay = _channel_last(post[decay_name].sel(channel=p.channels), extra_reduce="mean")
        draws["adstock_decay"] = decay
        estimates.extend(channel_estimates("adstock_decay", decay, p.channels))

    import nutpie
    import pymc

    return FitOutput(
        estimates=estimates,
        diagnostics=diagnostics,
        draws=draws,
        engine_version=pymc_marketing.__version__,
        wall_seconds=time.perf_counter() - t0,
        extra={
            "sampler": "nutpie",
            "nutpie_version": nutpie.__version__,
            "pymc_version": pymc.__version__,
            "adstock": p.adstock,
            "saturation": p.saturation,
            "n_geos": len(data.geos),
            "n_periods": p.train_periods,
            "chains": p.chains,
            "tune": p.tune,
            "draws": p.draws,
            "seconds": {
                "build": t_build - t0,
                "prior": t_prior - t_build,
                "posterior": t_post - t_prior,
                "analysis": t_analysis - t_post,
            },
        },
    )
