"""Oracle: the screening engine (`engine/screen`, via `_caliper_engine`) against
Robyn 3.12.1 at fixed hyperparameters, and against glmnet 5.1 used as a black
box (D151).

Fixtures come from `python -m oracles.screen.generate_fixtures` (Robyn runs on
Modal; see that module for the cases). Each fixed-hyperparameter set was run
through Robyn's training loop twice: as installed ("stock": glmnet's default
convergence, which Caliper's "glmnet" solver reproduces), and with glmnet
converged fully ("tight", against Caliper's "exact" solver). The exact
solver's coefficients are also checked to reach a ridge objective no worse
than glmnet's converged one: the remaining gap is glmnet's.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import _caliper_engine as engine
from oracles.harness import FIXTURES, assert_matches, load_reference
from oracles.screen.compare import EXACT, STOCK, fixed_quantities, run
from oracles.screen.convert import as_list, screen_data
from oracles.screen.reference import cols_to_dict, dec

FIXED = sorted(
    p.stem for p in (FIXTURES / "screen").glob("*.json") if p.stem not in ("transforms", "glmnet")
)


def test_fixtures_present() -> None:
    assert {"demo_geometric", "demo_weibull_cdf", "demo_weibull_pdf", "world_us_dtc"} <= set(FIXED)


@pytest.fixture(scope="module", params=FIXED)
def fixed(request) -> tuple[str, dict]:
    fx = load_reference("screen", request.param)
    return request.param, fx


def test_reference_version(fixed) -> None:
    _, fx = fixed
    assert fx["reference"]["versions"]["Robyn"] == "3.12.1"
    assert fx["reference"]["versions"]["glmnet"] == "5.1"


def test_fixed_hyperparameters(fixed) -> None:
    name, fx = fixed
    q = fixed_quantities(fx)
    assert set(q) == {
        "screen_lambda",
        "screen_transforms",
        "screen_ridge",
        "screen_fit",
        "screen_ridge_exact",
        "screen_fit_exact",
    }
    for oracle, pairs in q.items():
        for label, actual, expected in pairs:
            c = assert_matches(oracle, np.atleast_1d(actual), np.atleast_1d(expected))
            assert c.n > 0, (name, label)


def _ridge_objective(
    x: np.ndarray, y: np.ndarray, lam: float, b0: float, b: np.ndarray, intercept: bool = True
) -> float:
    """glmnet's gaussian ridge objective on the original scale (standardize =
    TRUE), as documented: 1/(2n) sum r^2 + (lam / ys) / 2 * sum (b_j xs_j)^2,
    xs the population sd of each column, ys the population sd of y (its root
    mean square without an intercept). Summed with fsum so the comparison
    sees the solutions' difference, not rounding."""
    n = len(y)
    r = y - b0 - x @ b
    sse = math.fsum((r * r).tolist())
    xs = x.std(axis=0)
    ys = y.std() if intercept else math.sqrt(math.fsum((y * y).tolist()) / n)
    pen = math.fsum(((b * xs) ** 2).tolist())
    return sse / (2 * n) + lam / ys / 2 * pen


def test_exact_solver_reaches_lower_objective(fixed) -> None:
    """The exact solver's coefficients are at least as good as glmnet's fully
    converged ones on glmnet's own objective, so the differences
    screen_ridge_exact allows are glmnet's residual error."""
    _, fx = fixed
    if not fx["outputs"].get("tight"):
        pytest.skip("no tight pass")
    _, mine, refs = run(fx, "tight")
    stock = fx["outputs"]["stock"]
    for m, r, s in zip(mine, refs, stock, strict=True):
        sat = cols_to_dict(s["transforms"]["dt_modSaturated"])
        names = r["refit"]["coef_names"][1:]
        rows = len(sat["dep_var"])
        train = rows
        if m["fit"]["train_size"] < 1:
            train = int(np.floor(np.quantile(np.arange(1, rows + 1), m["fit"]["train_size"])))
        x = np.column_stack([sat[nm][:train] for nm in names])
        y = sat["dep_var"][:train]
        lam = r["refit"]["lambda"]
        c = dec(r["refit"]["coefs"])
        if m["fit"]["df_int"] == 0:
            continue  # refit without an intercept: a different objective (centring)
        ours = _ridge_objective(x, y, lam, m["fit"]["intercept"], np.array(m["fit"]["coefs"]))
        theirs = _ridge_objective(x, y, lam, c[0], c[1:])
        assert ours <= theirs * (1 + 1e-13), (ours, theirs)


TRANSFORMS = load_reference("screen", "transforms")


def test_transforms() -> None:
    cases = TRANSFORMS["inputs"]["cases"]
    outs = TRANSFORMS["outputs"]
    assert len(cases) == len(outs) > 100
    for c, o in zip(cases, outs, strict=True):
        x = dec(c["x"])
        kw = {k: c[k] for k in ("theta", "shape", "scale", "alpha", "gamma") if k in c}
        if "x_marginal" in c:
            kw["x_marginal"] = dec(c["x_marginal"])
        mine = engine.screen_transform(c["kind"], x, **kw)
        if c["kind"] in ("hill", "hill_range_quantile"):
            assert_matches("screen_transforms", mine["x_saturated"], dec(o["x_saturated"]))
            assert_matches("screen_transforms", [mine["inflexion"]], [o["inflexion"]])
        else:
            assert_matches("screen_transforms", mine["x_decayed"], dec(o["x_decayed"]))
            assert_matches("screen_transforms", mine["theta_vec_cum"], dec(o["theta_vec_cum"]))
            assert_matches("screen_transforms", [mine["inflation"]], [o["inflation"]])
            if "x_imme" in o:
                assert_matches("screen_transforms", mine["x_imme"], dec(o["x_imme"]))


GLMNET = load_reference("screen", "glmnet")


def test_glmnet_black_box() -> None:
    cases = GLMNET["inputs"]["cases"]
    outs = GLMNET["outputs"]
    assert len(cases) == len(outs) >= 40
    for c, o in zip(cases, outs, strict=True):
        x = dec(c["x"]).reshape(c["p"], c["n"]).T
        y = dec(c["y"])
        lo, hi = dec(c["lower"]), dec(c["upper"])
        args = (x, y, c["lambda"], lo, hi, bool(c["intercept"]))
        b0, b, _ = engine.screen_ridge(*args, json.dumps(STOCK))
        assert_matches("screen_ridge", [b0, *b], dec(o["default"]))
        b0, b, _ = engine.screen_ridge(*args, json.dumps(EXACT))
        t = dec(o["tight"])
        assert_matches("screen_ridge_exact", [b0, *b], t)
        ours = _ridge_objective(x, y, c["lambda"], b0, np.array(b), bool(c["intercept"]))
        theirs = _ridge_objective(x, y, c["lambda"], t[0], t[1:], bool(c["intercept"]))
        assert ours <= theirs * (1 + 1e-13), (ours, theirs)


def test_screen_data_roles() -> None:
    """The converter keeps Robyn's column order: prophet, context, paid, organic."""
    fx = load_reference("screen", "demo_geometric")
    d = screen_data(fx["outputs"]["inputs"])
    roles = [v["role"] for v in d["vars"]]
    assert roles == sorted(roles, key=["prophet", "context", "paid", "organic"].index)
    assert [v["name"] for v in d["vars"] if v["role"] in ("paid", "organic")] == as_list(
        fx["outputs"]["inputs"]["all_media"]
    )
