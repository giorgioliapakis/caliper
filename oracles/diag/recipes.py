"""Deterministic draw sets for the diagnostics oracle.

Fixtures store a recipe (seed + generator) and a SHA-256 of the draws instead
of the draws themselves, to keep them small. The draws must then be
bit-identical on every machine, so the generators use only PCG64 uniforms
(`Generator.random`, exact integer arithmetic) and IEEE-exact operations
(+, -, *, /, sqrt, floor, comparisons) applied elementwise in a fixed order.
No log/exp/pow (libm differs across platforms) and no reductions (numpy may
reorder them). See DECISIONS.md.

"Normal" draws are Irwin-Hall(12) - 6: bounded but close to normal. Heavy
tails come from scale mixtures z / sqrt(v / df), where v is a sum of df squared
normals; their tails decay like Student-t with df degrees of freedom.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

Recipe = dict[str, Any]


def _normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    s = rng.random(shape)
    for _ in range(11):
        s = s + rng.random(shape)
    return s - 6.0


def _student(rng: np.random.Generator, shape: tuple[int, ...], df: int) -> np.ndarray:
    z = _normal(rng, shape)
    v = np.zeros(shape)
    for _ in range(df):
        e = _normal(rng, shape)
        v = v + e * e
    return z / np.sqrt(v / float(df))


def _chisq(rng: np.random.Generator, shape: tuple[int, ...], k: int) -> np.ndarray:
    v = np.zeros(shape)
    for _ in range(k):
        e = _normal(rng, shape)
        v = v + e * e
    return v


def _ar1(innov: np.ndarray, rho: float) -> np.ndarray:
    x = np.empty_like(innov)
    x[:, 0] = innov[:, 0]
    s = float(np.sqrt(1.0 - rho * rho))
    for t in range(1, innov.shape[1]):
        x[:, t] = rho * x[:, t - 1] + s * innov[:, t]
    return x


def _param(rng: np.random.Generator, c: int, n: int, p: Recipe) -> np.ndarray:
    kind = p["kind"]
    shape = (c, n)
    if kind == "normal":
        x = _normal(rng, shape)
    elif kind == "ar1":
        x = _ar1(_normal(rng, shape), p["rho"])
    elif kind == "ar1_t":
        x = _ar1(_student(rng, shape, p["df"]), p["rho"])
    elif kind == "student":
        x = _student(rng, shape, p["df"])
    elif kind == "chisq":
        x = _chisq(rng, shape, p["k"])
    elif kind == "uniform":
        x = rng.random(shape)
    elif kind == "random_walk":
        e = _normal(rng, shape)
        x = np.empty_like(e)
        x[:, 0] = e[:, 0]
        for t in range(1, n):
            x[:, t] = x[:, t - 1] + e[:, t]
    elif kind == "mixture":
        # well-mixed two-component mixture: each draw picks a mode
        z = _normal(rng, shape)
        u = rng.random(shape)
        x = np.where(u < p["weight"], z * p["sd"] + p["modes"][0], z * p["sd"] + p["modes"][1])
    elif kind == "constant":
        x = np.full(shape, float(p["value"]))
    else:
        raise ValueError(f"unknown kind {kind!r}")
    x = np.array(x, dtype=np.float64)
    if "chain_scale" in p:
        x = x * np.asarray(p["chain_scale"], dtype=float)[:, None]
    if "chain_offset" in p:
        x = x + np.asarray(p["chain_offset"], dtype=float)[:, None]
    if "scale" in p:
        x = x * float(p["scale"])
    if "loc" in p:
        x = x + float(p["loc"])
    if p.get("round"):
        x = np.floor(x * float(p["round"])) / float(p["round"])
    for chain in p.get("stuck_chains", []):
        x[chain, :] = x[chain, 0]
    for chain, draw, value in p.get("set", []):
        x[chain, draw] = float(value)
    return x


def make_draws(recipe: Recipe) -> np.ndarray:
    """Build the (chain, draw, param) array described by `recipe`."""
    rng = np.random.Generator(np.random.PCG64(recipe["seed"]))
    c, n = recipe["chains"], recipe["draws"]
    params = [_param(rng, c, n, p) for p in recipe["params"]]
    return np.ascontiguousarray(np.stack(params, axis=-1), dtype="<f8")


def digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def _case(name: str, seed: int, chains: int, draws: int, *params: Recipe, **flags) -> Recipe:
    return {
        "name": name,
        "seed": seed,
        "chains": chains,
        "draws": draws,
        "params": list(params),
        **flags,
    }


N = {"kind": "normal"}

CASES: list[Recipe] = [
    _case("iid_normal_4x1000", 1, 4, 1000, N),
    _case("iid_normal_4x1001_odd", 2, 4, 1001, N),
    _case("iid_normal_1x1000_one_chain", 3, 1, 1000, N),
    _case("iid_normal_16x100_many_chains", 4, 16, 100, N),
    _case("iid_uniform_4x500", 5, 4, 500, {"kind": "uniform"}),
    _case("ar1_rho0.3", 6, 4, 1000, {"kind": "ar1", "rho": 0.3}),
    _case("ar1_rho0.7", 7, 4, 1000, {"kind": "ar1", "rho": 0.7}),
    _case("ar1_rho0.9", 8, 4, 1000, {"kind": "ar1", "rho": 0.9}),
    _case("ar1_rho0.99_sticky", 9, 4, 1000, {"kind": "ar1", "rho": 0.99}),
    _case("ar1_rho-0.5_antithetic", 10, 4, 1000, {"kind": "ar1", "rho": -0.5}),
    _case("student_df1_cauchy_like", 11, 4, 1000, {"kind": "student", "df": 1}),
    _case("student_df2", 12, 4, 1000, {"kind": "student", "df": 2}),
    _case("student_df3", 13, 4, 1000, {"kind": "student", "df": 3}),
    _case("ar1_student_df2", 14, 4, 1000, {"kind": "ar1_t", "rho": 0.6, "df": 2}),
    _case("skewed_chisq1", 15, 4, 1000, {"kind": "chisq", "k": 1}),
    _case("skewed_chisq3_scaled", 16, 4, 800, {"kind": "chisq", "k": 3, "scale": 1e3, "loc": 5e3}),
    _case("shifted_chain_means", 17, 4, 1000, {"kind": "normal", "chain_offset": [0, 0, 0, 1.5]}),
    _case("different_chain_scales", 18, 4, 1000, {"kind": "normal", "chain_scale": [1, 1, 1, 3]}),
    _case("stuck_chain", 19, 4, 500, {"kind": "ar1", "rho": 0.5, "stuck_chains": [2]}),
    _case("constant", 20, 4, 100, {"kind": "constant", "value": 2.5}),
    _case("short_n4", 21, 2, 4, N),
    _case("short_n5_odd", 22, 2, 5, N),
    _case("short_n10", 23, 4, 10, N),
    _case("short_n3_too_few", 24, 2, 3, N),
    _case("with_nan", 25, 4, 200, {"kind": "normal", "set": [[1, 17, "nan"]]}),
    _case("with_inf", 26, 4, 200, {"kind": "normal", "set": [[0, 3, "inf"], [2, 50, "-inf"]]}),
    _case(
        "bimodal_well_mixed",
        27,
        4,
        1000,
        {"kind": "mixture", "weight": 0.3, "modes": [-3.0, 3.0], "sd": 0.7},
    ),
    _case(
        "multimodal_chains_stuck_in_modes",
        28,
        4,
        1000,
        {"kind": "ar1", "rho": 0.5, "chain_offset": [-4, -4, 4, 4]},
    ),
    _case("ties_rounded", 29, 4, 500, {"kind": "normal", "round": 2}),
    _case("random_walk_nonstationary", 30, 4, 1000, {"kind": "random_walk"}),
    _case("long_2x4000", 31, 2, 4000, {"kind": "ar1", "rho": 0.8}),
    _case(
        "multi_param",
        32,
        4,
        500,
        N,
        {"kind": "ar1", "rho": 0.95},
        {"kind": "student", "df": 2},
        {"kind": "chisq", "k": 2},
        {"kind": "normal", "chain_offset": [0, 0.5, 0, 0]},
        {"kind": "constant", "value": -1},
    ),
    # sd/mean = 1e-12: raw-value statistics lose ~12 digits to cancellation
    _case(
        "ill_conditioned_loc1e6_sd1e-6",
        33,
        4,
        500,
        {"kind": "ar1", "rho": 0.3, "scale": 1e-6, "loc": 1e6},
        ill_conditioned=True,
    ),
]
