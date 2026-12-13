"""The Stan twin of Caliper's core model, through BridgeStan.

`stan_data` turns Caliper's prepared (Meridian-transformed) data and a model
config into the twin's data block; `stan_model` compiles the twin once into
`oracles/core/.build/` and loads it with BridgeStan. Only Meridian's default
prior families are expressed in the twin (hyperparameters are free).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAN_FILE = HERE / "meridian_twin.stan"
BUILD = HERE / ".build"

DEFAULT_PRIORS = {
    "knot_values": {"dist": "normal", "loc": 0.0, "scale": 5.0},
    "tau_g_excl_baseline": {"dist": "normal", "loc": 0.0, "scale": 5.0},
    "alpha_m": [{"dist": "uniform", "low": 0.0, "high": 1.0}],
    "ec_m": [{"dist": "truncated_normal", "loc": 0.8, "scale": 0.8, "low": 0.1, "high": 10.0}],
    "eta_m": [{"dist": "half_normal", "scale": 1.0}],
    "roi_m": [{"dist": "log_normal", "mu": 0.2, "sigma": 0.9}],
    "slope_m": [1.0],
    "gamma_c": [{"dist": "normal", "loc": 0.0, "scale": 5.0}],
    "xi_c": [{"dist": "half_normal", "scale": 5.0}],
    "sigma": {"dist": "half_normal", "scale": 5.0},
    "dispersion": {"dist": "half_normal", "scale": 1.0},
}

LIKELIHOODS = {"normal": 0, "poisson": 1, "negative_binomial": 2}


def _per(block: list, n: int) -> list:
    if len(block) == 1:
        return block * n
    assert len(block) == n, (block, n)
    return block


def _need(prior: dict, family: str) -> dict:
    if prior["dist"] != family:
        raise ValueError(f"the Stan twin only expresses {family} here, got {prior}")
    return prior


def stan_data(prep: dict, config: dict) -> dict:
    """Stan data from `_caliper_engine.prepare` output and a ModelConfig dict."""
    priors = {**DEFAULT_PRIORS, **config.get("priors", {})}
    g, t, m, c = prep["n_geos"], prep["n_times"], prep["n_channels"], prep["n_controls"]
    alpha = [_need(p, "uniform") for p in _per(priors["alpha_m"], m)]
    ec = [_need(p, "truncated_normal") for p in _per(priors["ec_m"], m)]
    eta = [_need(p, "half_normal") for p in _per(priors["eta_m"], m)]
    roi = [_need(p, "log_normal") for p in _per(priors["roi_m"], m)]
    gamma = [_need(p, "normal") for p in _per(priors["gamma_c"], max(c, 1))][:c]
    xi = [_need(p, "half_normal") for p in _per(priors["xi_c"], max(c, 1))][:c]
    knot = _need(priors["knot_values"], "normal")
    tau = _need(priors["tau_g_excl_baseline"], "normal")
    sigma = _need(priors["sigma"], "half_normal")
    dispersion = _need(priors["dispersion"], "half_normal")
    return {
        "G": g,
        "T": t,
        "M": m,
        "C": c,
        "K": prep["n_knots"],
        "W": prep["window"],
        "y": np.asarray(prep["kpi_scaled"]).tolist(),
        "obs": np.asarray(prep["observed"]).tolist(),
        "media": np.asarray(prep["media_scaled"]).tolist(),
        "ctrl": np.asarray(prep["controls_scaled"]).tolist(),
        "rpk": np.asarray(prep["revenue_per_kpi"]).tolist(),
        "outcome_scale": np.asarray(prep["outcome_scale"]).tolist(),
        "spend": np.asarray(prep.get("roi_denominator", prep["spend_total"])).tolist(),
        "calibrated": [int(c) for c in prep.get("calibrated", [False] * m)],
        "media_cf": np.asarray(prep.get("media_scaled_cf", prep["media_scaled"])).tolist(),
        "knot_w": np.asarray(prep["knot_weights"]).tolist(),
        "baseline": prep["baseline_geo"] + 1,
        "slope": list(prep["slope"]),
        "lognormal_effects": int(config.get("media_effects_dist", "log_normal") == "log_normal"),
        "unique_sigma": int(bool(config.get("unique_sigma_for_each_geo", False))),
        "likelihood": LIKELIHOODS[config.get("likelihood", "normal")],
        "y_count": np.rint(np.asarray(prep.get("kpi_count", np.zeros((g, t)))))
        .astype(int)
        .tolist(),
        "kpi_shift": prep["kpi_pop_mean"] / prep["kpi_pop_std"],
        "dispersion_sd": dispersion["scale"],
        "knot_mu": knot["loc"],
        "knot_sd": knot["scale"],
        "tau_mu": tau["loc"],
        "tau_sd": tau["scale"],
        "alpha_lo": [p["low"] for p in alpha],
        "alpha_hi": [p["high"] for p in alpha],
        "ec_mu": [p["loc"] for p in ec],
        "ec_sd": [p["scale"] for p in ec],
        "ec_lo": [p["low"] for p in ec],
        "ec_hi": [p["high"] for p in ec],
        "eta_sd": [p["scale"] for p in eta],
        "roi_mu": [p["mu"] for p in roi],
        "roi_sd": [p["sigma"] for p in roi],
        "gamma_mu": [p["loc"] for p in gamma],
        "gamma_sd": [p["scale"] for p in gamma],
        "xi_sd": [p["scale"] for p in xi],
        "sigma_sd": sigma["scale"],
    }


def available() -> bool:
    try:
        import bridgestan  # noqa: F401
    except ImportError:
        return False
    return shutil.which("make") is not None


def compiled_library() -> Path:
    """Compile the twin with BridgeStan (once; reused while the .stan file is unchanged)."""
    import bridgestan

    BUILD.mkdir(exist_ok=True)
    src = BUILD / STAN_FILE.name
    lib = BUILD / f"{STAN_FILE.stem}_model.so"
    if not (src.exists() and src.read_text() == STAN_FILE.read_text() and lib.exists()):
        shutil.copy(STAN_FILE, src)
        lib.unlink(missing_ok=True)
        bridgestan.compile_model(src, make_args=["-j6"])
    return lib


def stan_model(prep: dict, config: dict):
    import bridgestan

    return bridgestan.StanModel(
        str(compiled_library()), json.dumps(stan_data(prep, config)), capture_stan_prints=False
    )
