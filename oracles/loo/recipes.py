"""Deterministic log-likelihood matrices for the PSIS-LOO oracle.

As for the diagnostics oracle (D19), fixtures store a recipe and the SHA-256
of the array, and the arrays must be bit-identical on every machine: only
PCG64 uniforms and IEEE-exact elementwise operations (+, -, *, /, sqrt,
floor), never log/exp/pow or numpy reductions. The draw generators are the
diagnostics oracle's (Irwin-Hall normals, scale-mixture heavy tails).

A log-likelihood case is a toy model. Posterior draws of a location `mu_s`
and a precision `prec_s` give, for observation i at draw s,

    ll[s, i] = C - 0.5 * prec_s * (y_i - mu_s)^2 + 0.5 * (prec_s - 1)

(the last term stands in for 0.5 * log(prec_s), its tangent at 1, so that
no logarithm is needed). The values need not be a proper density: the
oracle only needs smooth, realistic, reproducible matrices. Outliers in y,
heavy-tailed or autocorrelated draws, few draws, ties and constant columns
make the cases that matter (k-hat above 0.7, r_eff below 1, unfittable
tails).
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from oracles.diag.recipes import _ar1, _normal, _student

Recipe = dict[str, Any]
C = -0.9189385332046727  # literal, not computed


def _draws(rng: np.random.Generator, c: int, n: int, p: Recipe) -> np.ndarray:
    kind = p.get("kind", "normal")
    shape = (c, n)
    if kind == "normal":
        z = _normal(rng, shape)
    elif kind == "student":
        z = _student(rng, shape, p["df"])
    elif kind == "ar1":
        z = _ar1(_normal(rng, shape), p["rho"])
    else:
        raise ValueError(kind)
    return z


def make_log_lik(recipe: Recipe) -> np.ndarray:
    """The (chain, draw, obs) log-likelihood array described by `recipe`."""
    rng = np.random.Generator(np.random.PCG64(recipe["seed"]))
    c, n, m = recipe["chains"], recipe["draws"], recipe["n_obs"]
    y = _normal(rng, (m,)) * float(recipe.get("y_scale", 1.0)) + float(recipe.get("y_loc", 0.0))
    for i, v in recipe.get("outliers", []):
        y[i] = float(v)
    mu = recipe.get("mu", {})
    z = _draws(rng, c, n, mu)
    mu_s = float(mu.get("loc", 0.0)) + float(mu.get("sd", 0.15)) * z
    prec = recipe.get("prec")
    if prec is None:
        prec_s = np.ones((c, n))
    else:
        w = 1.0 + float(prec["sd"]) * _draws(rng, c, n, prec)
        prec_s = w * w * float(prec.get("scale", 1.0))
    r = y[None, None, :] - mu_s[:, :, None]
    ll = C - 0.5 * prec_s[:, :, None] * (r * r) + 0.5 * (prec_s[:, :, None] - 1.0)
    if "offset" in recipe:
        ll = ll + float(recipe["offset"])
    if recipe.get("round"):
        q = float(recipe["round"])
        ll = np.floor(ll * q) / q
    for i, value in recipe.get("constant", []):
        ll[:, :, i] = float(value)
    for i in recipe.get("half_constant", []):
        # 90% of draws share one value: the tail's first quartile equals its minimum
        k = (c * n * 9) // 10
        flat = ll[:, :, i].reshape(-1).copy()
        flat[:k] = flat[0]
        ll[:, :, i] = flat.reshape(c, n)
    return np.ascontiguousarray(ll, dtype="<f8")


def digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def _case(name: str, seed: int, chains: int, draws: int, n_obs: int, **kw) -> Recipe:
    return {"name": name, "seed": seed, "chains": chains, "draws": draws, "n_obs": n_obs, **kw}


#: PSIS-LOO cases. `r_eff`: a float, or "relative_eff" (R loo's
#: relative_eff(exp(ll), chain_id), recorded in the fixture as an input).
LOO_CASES: list[Recipe] = [
    _case("well_specified_4x1000", 1, 4, 1000, 60, r_eff=1.0),
    _case("well_specified_reff0.7", 2, 4, 1000, 60, r_eff=0.7),
    _case(
        "outliers_khat_over_0.7",
        3,
        4,
        1000,
        40,
        outliers=[[0, 6.0], [7, -7.5], [20, 9.0], [31, 4.0]],
        r_eff=1.0,
    ),
    _case(
        "heavy_tailed_draws_t2",
        4,
        4,
        1000,
        40,
        mu={"kind": "student", "df": 2, "sd": 0.3},
        outliers=[[3, 5.0]],
        r_eff=1.0,
    ),
    _case(
        "heavy_tailed_draws_t1",
        5,
        4,
        500,
        30,
        mu={"kind": "student", "df": 1, "sd": 0.2},
        r_eff=1.0,
    ),
    _case(
        "precision_uncertain",
        6,
        4,
        1000,
        50,
        prec={"sd": 0.2},
        outliers=[[10, 4.5]],
        r_eff=1.0,
    ),
    _case(
        "autocorrelated_draws_relative_eff",
        7,
        4,
        1000,
        40,
        mu={"kind": "ar1", "rho": 0.8, "sd": 0.2},
        outliers=[[5, 5.0]],
        r_eff="relative_eff",
    ),
    _case("tiny_S20_tail_below_5", 8, 1, 20, 8, r_eff=1.0),
    _case("tiny_S30", 9, 2, 15, 8, r_eff=1.0),
    _case("small_S100_threshold_0.5", 10, 4, 25, 20, outliers=[[2, 4.0]], r_eff=1.0),
    _case("S226_tail_rule_boundary", 11, 2, 113, 12, r_eff=1.0),
    _case(
        "constant_columns",
        12,
        4,
        200,
        6,
        constant=[[0, -1.3], [4, 0.25]],
        r_eff=1.0,
    ),
    _case("all_constant", 13, 2, 200, 3, constant=[[0, -2.0], [1, -2.0], [2, 0.5]], r_eff=1.0),
    _case("ties_rounded", 14, 4, 250, 15, round=4.0, outliers=[[1, 3.0]], r_eff=1.0),
    _case("first_quartile_at_minimum", 15, 4, 250, 5, half_constant=[1, 3], r_eff=1.0),
    _case("many_obs_few_draws", 16, 2, 100, 400, outliers=[[17, 5.0]], r_eff=0.9),
    _case("one_observation", 17, 4, 500, 1, r_eff=1.0),
    # well specified on a large scale: |log_lik| ~ 1000
    _case(
        "large_values",
        18,
        4,
        500,
        20,
        y_loc=1000.0,
        y_scale=50.0,
        mu={"loc": 1000.0, "sd": 7.0},
        prec={"sd": 0.1, "scale": 0.0004},
        offset=-1000.0,
        r_eff=1.0,
    ),
    # badly misspecified: log ratios span thousands of nats, exp() underflows in the tail
    _case(
        "extreme_ratio_range",
        18,
        4,
        500,
        20,
        y_loc=1000.0,
        y_scale=50.0,
        mu={"loc": 1000.0, "sd": 7.0},
        prec={"sd": 0.0},
        r_eff=1.0,
    ),
]

#: Model sets for comparison and weights: several models scored on the same
#: data (same seed and y), differing in their posteriors.
COMPARE_CASES: list[dict[str, Any]] = [
    {
        "name": "three_models_one_better",
        "models": [
            _case("m1", 21, 4, 500, 80, mu={"loc": 0.0, "sd": 0.12}),
            _case("m2", 21, 4, 500, 80, mu={"loc": 0.3, "sd": 0.12}),
            _case("m3", 21, 4, 500, 80, mu={"loc": 0.0, "sd": 0.12}, prec={"sd": 0.3}),
        ],
    },
    {
        "name": "similar_models_with_outliers",
        "models": [
            _case("m1", 22, 4, 500, 60, outliers=[[4, 5.0], [30, -4.0]], mu={"loc": 0.05}),
            _case("m2", 22, 4, 500, 60, outliers=[[4, 5.0], [30, -4.0]], mu={"loc": -0.05}),
            _case(
                "m3",
                22,
                4,
                500,
                60,
                outliers=[[4, 5.0], [30, -4.0]],
                mu={"loc": 0.0, "sd": 0.4},
                prec={"sd": 0.4},
            ),
            _case("m4", 22, 4, 500, 60, outliers=[[4, 5.0], [30, -4.0]], mu={"loc": 0.6}),
        ],
    },
]

#: Pointwise-elpd matrices for the weights alone, (n_obs, n_models), built as
#: base_i + offset_k + spread_k * z_ik.
WEIGHT_CASES: list[dict[str, Any]] = [
    {
        "name": "dominated",
        "seed": 31,
        "n_obs": 100,
        "offsets": [0.0, -0.3, -0.5],
        "spreads": [0.1, 0.1, 0.1],
    },
    {
        "name": "close_four",
        "seed": 32,
        "n_obs": 200,
        "offsets": [0.0, 0.02, -0.01, 0.1],
        "spreads": [0.3, 0.4, 0.6, 0.2],
    },
    {
        "name": "complementary_halves",
        "seed": 33,
        "n_obs": 120,
        "offsets": [0.0, 0.0],
        "spreads": [0.0, 0.0],
        "halves": 1.5,
    },
    {
        "name": "twelve_models",
        "seed": 34,
        "n_obs": 300,
        "offsets": [0.01 * k for k in range(12)],
        "spreads": [0.2 + 0.05 * k for k in range(12)],
    },
    {
        "name": "few_obs",
        "seed": 35,
        "n_obs": 5,
        "offsets": [0.0, 0.1, -0.2],
        "spreads": [0.5, 0.5, 0.5],
    },
    {
        "name": "large_differences",
        "seed": 36,
        "n_obs": 50,
        "offsets": [0.0, -20.0, -3.0],
        "spreads": [1.0, 5.0, 2.0],
    },
]


def make_lpd(case: dict[str, Any]) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(case["seed"]))
    n = case["n_obs"]
    k = len(case["offsets"])
    base = _normal(rng, (n,)) * 0.5 - 1.0
    z = _normal(rng, (n, k))
    lpd = base[:, None] + np.asarray(case["offsets"], dtype=float)[None, :]
    lpd = lpd + z * np.asarray(case["spreads"], dtype=float)[None, :]
    if case.get("halves"):
        h = float(case["halves"])
        lpd[: n // 2, 1] = lpd[: n // 2, 1] - h
        lpd[n // 2 :, 0] = lpd[n // 2 :, 0] - h
    return np.ascontiguousarray(lpd, dtype="<f8")
