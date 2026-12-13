"""Fit Meridian 2.1 and summarise it as a FitOutput. Runs only inside the Modal image."""

from __future__ import annotations

import time

import numpy as np

from caliper.contracts import Diagnostics, ModelSpec
from caliper.engines import FitOutput, MMMDataset
from caliper_adapters.meridian.convert import meridian_model_spec, plan, to_meridian
from caliper_adapters.summarize import channel_estimates

#: Sampled parameters returned as draws (every returned draw is convergence-checked locally
#: except MeridianEngine.excluded_params).
DIAG_PARAMS = (
    "roi_m",
    "alpha_m",
    "ec_m",
    "slope_m",
    "eta_m",
    "gamma_c",
    "xi_c",
    "knot_values",
    "tau_g_excl_baseline",
    "sigma",
)
#: Posterior variables returned as raw draws.
DRAW_PARAMS = (*DIAG_PARAMS, "mroi_m", "beta_m", "beta_gm", "tau_g")


def fit_meridian(spec: ModelSpec, data: MMMDataset) -> FitOutput:
    import jax
    import meridian
    from meridian.analysis import analyzer as man
    from meridian.model import model as mmodel

    t0 = time.perf_counter()
    p = plan(spec, data)
    mmm = mmodel.Meridian(
        input_data=to_meridian(spec, data), model_spec=meridian_model_spec(spec, data)
    )
    t_build = time.perf_counter()
    mmm.sample_prior(p.n_keep, seed=p.seed)
    t_prior = time.perf_counter()
    mmm.sample_posterior(
        n_chains=p.n_chains,
        n_adapt=p.n_adapt,
        n_burnin=p.n_burnin,
        n_keep=p.n_keep,
        seed=p.seed,
    )
    t_post = time.perf_counter()

    a = man.Analyzer(mmm)
    roi = np.asarray(a.roi(), dtype=float)
    mroi = np.asarray(a.marginal_roi(), dtype=float)
    incremental = np.asarray(a.incremental_outcome(), dtype=float)
    t_analysis = time.perf_counter()

    post = mmm.inference_data.posterior
    draws = {k: np.asarray(post[k].values) for k in DRAW_PARAMS if k in post}
    draws.update({"roi": roi, "mroi": mroi, "incremental_outcome": incremental})
    divergences = int(np.asarray(mmm.inference_data.sample_stats["diverging"].values).sum())
    # R-hat and ESS are computed locally from the returned draws (caliper.diagnostics, D108).
    diagnostics = Diagnostics(
        divergences=divergences, converged=False, problems=["not yet checked locally"]
    )

    chans = p.channels
    estimates = [
        *channel_estimates("roi", roi, chans),
        *channel_estimates("mroi", mroi, chans),
        *channel_estimates("contribution", incremental, chans),
        *channel_estimates("adstock_decay", draws["alpha_m"], chans),
    ]
    return FitOutput(
        estimates=estimates,
        diagnostics=diagnostics,
        draws=draws,
        engine_version=meridian.__version__,
        wall_seconds=time.perf_counter() - t0,
        extra={
            "backend": "jax",
            "jax_version": jax.__version__,
            "devices": [str(d) for d in jax.devices()],
            "n_geos": len(data.geos),
            "n_periods": len(data.dates),
            "n_chains": p.n_chains,
            "n_adapt": p.n_adapt,
            "n_burnin": p.n_burnin,
            "n_keep": p.n_keep,
            "seconds": {
                "build": t_build - t0,
                "prior": t_prior - t_build,
                "posterior": t_post - t_prior,
                "analysis": t_analysis - t_post,
            },
        },
    )
