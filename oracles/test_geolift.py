"""Oracle: the synthetic control port (`caliper_geo::synth`, via `_caliper_engine`)
against GeoLift 2.7.5 and augsynth 0.2.0 (DECISIONS D430-D439).

Fixtures come from `python -m oracles.geolift.generate_fixtures` (R runs on Modal
only; see that module for the cases). The Rust port runs on the data the R side
read back, with the geos in augsynth's order.

- "exact" fixtures swap augsynth's OSQP weight solver for quadprog's exact solution
  of the same problem, so every deterministic step is held to `geolift_exact`:
  weights, lambda and its CV errors, imbalance, ATT, counterfactual, GeoLift's
  interval and bounds, the pointwise intervals, jackknife+, and GeoLift's 251-point
  interval grid recomputed point by point. Block permutations (every cyclic shift)
  are deterministic, so their p-values must match to rounding (`geolift_pvalue`).
- "stock" fixtures are augsynth as installed. The remaining gap is OSQP's
  tolerance (1e-8), held to `geolift_stock`; p-values still match exactly.
- The wide panel (more control geos than pre-periods) has no unique weights and
  quadprog can't take its singular problem, so R fell back to OSQP: the port must
  reach the same objective (`geolift_wide`).
- iid permutations are random (R's `sample` against Caliper's ChaCha streams), so
  their p-values are compared statistically: within `Z_P` binomial standard errors
  of the difference of two independent estimates; intervals within
  `GRID_STEPS` steps of GeoLift's grid; and iid market selection's power curves must
  agree on at least `MIN_POWER_AGREEMENT` of rows.
- Market selection and power on the block "exact" fixtures: every number of
  GeoLift's BestMarkets and PowerCurves tables (`geolift_market`), and its ranks,
  IDs and location sets exactly.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

import _caliper_engine as engine
from oracles.geolift.compare import (
    geolift_config,
    loads,
    panel,
    pvalue,
    readout_inputs,
    run_geolift,
)
from oracles.geolift.reference import dec
from oracles.harness import FIXTURES, assert_matches, load_reference

#: iid p-values: |p_rust - p_R| <= Z_P * sqrt(2 p (1 - p) / ns) + 1 / ns
Z_P = 4.0
#: iid intervals: each bound within this many steps of GeoLift's 250-point grid
GRID_STEPS = 3.0
#: iid market selection (power 0/1 per row at lookback 1): rows whose power agrees
MIN_POWER_AGREEMENT = 0.98

CASES = sorted(p.stem for p in (FIXTURES / "geolift").glob("*.json"))
READOUTS = [c for c in CASES if c.startswith(("test_", "sim_", "world_"))]
EXACT = [c for c in READOUTS if c.endswith("_exact") and not c.startswith("sim_wide")]
STOCK = [c for c in READOUTS if c.endswith("_block_stock") and not c.startswith("sim_wide")]
WIDE = [c for c in READOUTS if c.startswith("sim_wide")]
IID = [c for c in READOUTS if "_iid_" in c]


def _f(x) -> np.ndarray:
    return dec(x) if isinstance(x, dict) else np.asarray(x, dtype=float)


def _fx(case: str) -> dict:
    return load_reference("geolift", case)


@pytest.fixture(scope="module")
def ours():
    cache: dict[str, dict] = {}

    def get(case: str) -> dict:
        if case not in cache:
            cache[case] = run_geolift(_fx(case))
        return cache[case]

    return get


def test_fixtures_present() -> None:
    assert len(CASES) == 35
    assert {"market_vignette_block_exact", "power_pretest_block_exact", "numerics"} <= set(CASES)
    assert len(EXACT) == 15 and len(STOCK) == 5 and len(WIDE) == 4 and len(IID) == 6


def test_reference_versions() -> None:
    for case in CASES:
        v = _fx(case)["reference"]["versions"]
        assert v["GeoLift"] == "2.7.5" and v["augsynth"] == "0.2.0" and v["collate"] == "C"


def test_iid_fixtures_exercise_the_conformal_interval() -> None:
    """Most iid cases must get their interval from the conformal grid, not GeoLift's
    jackknife+ fallback, or the iid check would mostly test jackknife+."""
    methods = [_fx(c)["outputs"]["ci_method"] for c in IID]
    assert methods.count("conformal") >= 4, methods


def test_exact_runs_used_the_exact_solver() -> None:
    for case in EXACT:
        o = _fx(case)["outputs"]
        assert o["qp_calls"] > 0 and o["qp_fallbacks"] == 0, case


def _post(fx: dict, x) -> np.ndarray:
    """The post periods of a full-length R series."""
    _, _, t0, times = readout_inputs(fx)
    return _f(x)[-(len(times) - t0) :]


def _readout_quantities(fx: dict, r: dict) -> dict[str, tuple]:
    o = fx["outputs"]
    f = r["fit"]
    q = {
        "weights": (f["weights"], _f(o["weights"])),
        "att": (r["att"], _f(o["att"])),
        "y_hat": (r["y_hat"], _f(o["y_hat"])),
        "att_average": ([r["att_average"]], [o["att_average"]]),
        "incremental": ([r["incremental"]], [o["incremental"]]),
        "percent_lift": ([r["percent_lift"]], [o["perc_lift"]]),
        "l2": (
            [f["l2_imbalance"], f["scaled_l2_imbalance"]],
            [o["l2_imbalance"], o["scaled_l2_imbalance"]],
        ),
        "ci": ([r["ci_lower"], r["ci_upper"]], _f(o["ci"])),
        "bounds": ([r["lower_bound"], r["upper_bound"]], _f(o["bounds"])),
        "pointwise": (
            np.concatenate([r["pointwise_lower"], r["pointwise_upper"]]),
            np.concatenate([_post(fx, o["pointwise_lower"]), _post(fx, o["pointwise_upper"])]),
        ),
    }
    if o.get("lambda") is not None:
        q["lambda"] = ([f["lambda"]], [o["lambda"]])
        q["lambdas"] = (f["lambdas"], _f(o["lambdas"]))
        q["lambda_errors"] = (
            np.concatenate([f["lambda_errors"], f["lambda_errors_se"]]),
            np.concatenate([_f(o["lambda_errors"]), _f(o["lambda_errors_se"])]),
        )
    return q


def _pvalues(fx: dict, r: dict) -> tuple[list, list]:
    o = fx["outputs"]
    return (
        [r["p_value"], *r["pointwise_p_values"]],
        [o["pvalue"], *_post(fx, o["pointwise_p"])],
    )


@pytest.mark.parametrize("case", EXACT)
def test_exact_readout(case, ours) -> None:
    fx = _fx(case)
    r = ours(case)
    assert r["ci_method"] == fx["outputs"]["ci_method"]
    for name, (a, e) in _readout_quantities(fx, r).items():
        c = assert_matches("geolift_cv" if name == "lambda_errors" else "geolift_exact", a, e)
        assert c.n > 0, name
    assert_matches("geolift_pvalue", *_pvalues(fx, r))


@pytest.mark.parametrize("case", [c for c in EXACT if "grid" in _fx(c)["outputs"]])
def test_exact_interval_grid(case) -> None:
    """GeoLift's interval grid (0, then mean +- 6 RMS of the post ATT), p-value by
    p-value, through the binding the readout uses."""
    fx = _fx(case)
    grid, gp = _f(fx["outputs"]["grid"]), _f(fx["outputs"]["grid_p"])
    assert len(grid) == 251 and grid[0] == 0.0
    assert_matches("geolift_pvalue", [pvalue(fx, h) for h in grid], gp)


@pytest.mark.parametrize("case", [c for c in READOUTS if "jack_average" in _fx(c)["outputs"]])
def test_jackknife_plus(case) -> None:
    fx = _fx(case)
    y, trt, t0, _ = readout_inputs(fx)
    cfg = geolift_config(fx["inputs"])
    j = loads(engine.geo_synth_jackknife(y, trt, t0, json.dumps(cfg["ascm"]), cfg["alpha"]))
    o = fx["outputs"]
    oracle = "geolift_wide" if case.startswith("sim_wide") else "geolift_exact"
    assert_matches(oracle, [j["average_lower"], j["average_upper"]], _f(o["jack_average"]))
    assert_matches(
        oracle,
        np.concatenate([j["lower"], j["upper"]]),
        np.concatenate([_post(fx, o["jack_lower"]), _post(fx, o["jack_upper"])]),
    )


@pytest.mark.parametrize("case", STOCK)
def test_stock_readout(case, ours) -> None:
    """Against augsynth as installed: OSQP's tolerance is the only gap."""
    fx = _fx(case)
    r = ours(case)
    assert r["ci_method"] == fx["outputs"]["ci_method"]
    for _, (a, e) in _readout_quantities(fx, r).items():
        assert_matches("geolift_stock", a, e)
    assert_matches("geolift_pvalue", *_pvalues(fx, r))


def _objective(fx: dict, w: np.ndarray) -> float:
    """augsynth's SCM objective: the treated mean's pre-period distance from the
    weighted controls, after the fixed effects and the control centring."""
    y, trt, t0, _ = readout_inputs(fx)
    x = y[:t0].T  # geo x period
    if fx["inputs"]["fixed_effects"]:
        x = x - x.mean(axis=1, keepdims=True)
    t = trt != 0
    return float(np.linalg.norm(x[t].mean(axis=0) - w @ x[~t]))


@pytest.mark.parametrize("case", WIDE)
def test_wide_panel_reaches_the_same_objective(case, ours) -> None:
    """More control geos than pre-periods: the simplex weights aren't unique, so the
    port must reach R's objective; everything downstream follows to the same order."""
    fx = _fx(case)
    o = fx["outputs"]
    r = ours(case)
    w_r, w_ours = _f(o["synw"]), np.asarray(r["fit"]["synw"])
    assert w_ours.min() >= -1e-12 and abs(w_ours.sum() - 1) < 1e-12
    assert _objective(fx, w_ours) <= _objective(fx, w_r) * (1 + 1e-6)
    for _, (a, e) in _readout_quantities(fx, r).items():
        assert_matches("geolift_wide", a, e)
    assert_matches("geolift_pvalue", *_pvalues(fx, r))


@pytest.mark.parametrize("case", IID)
def test_iid_inference_is_statistically_the_same(case, ours) -> None:
    fx = _fx(case)
    o, task = fx["outputs"], fx["inputs"]
    r = ours(case)
    ns = int(task.get("ns", 1000))
    # R recorded which method gave its interval; with random permutations a grid
    # point near alpha can flip, but none of these fixtures sits that close
    assert r["ci_method"] == o["ci_method"]
    for a, e in zip(*_pvalues(fx, r), strict=True):
        p = (a + e) / 2
        assert abs(a - e) <= Z_P * math.sqrt(2 * p * (1 - p) / ns) + 1 / ns, (a, e)
    # the point estimate doesn't depend on the permutations
    assert_matches("geolift_stock", r["att"], _f(o["att"]))
    post = _post(fx, o["att"])
    step = 12 * math.sqrt(float(np.mean(post**2))) / 249  # GeoLift's grid step
    ci = _f(o["ci"])
    assert abs(r["ci_lower"] - ci[0]) <= GRID_STEPS * step
    assert abs(r["ci_upper"] - ci[1]) <= GRID_STEPS * step


# --- market selection and power ----------------------------------------------------


def _market_config(task: dict, ix: dict[str, int], seed: int = 0) -> dict:
    perm = (
        {"type": "block"}
        if task["conformal_type"] == "block"
        else {"type": "iid", "ns": int(task.get("ns", 1000))}
    )
    return {
        "power": {
            "treatment_periods": task["treatment_periods"],
            "effect_sizes": task["effect_size"],
            "lookback_window": task["lookback_window"],
            "cpic": task["cpic"],
            "alpha": task["alpha"],
            "normalize": task["normalize"],
            "ascm": {"progfunc": task["model"].lower(), "fixed_effects": task["fixed_effects"]},
            "one_sided": task["side_of_test"] == "one_sided",
            "permutation": perm,
            "seed": seed,
        },
        "n": task["N"],
        "include": [ix[g] for g in task["include_markets"]],
        "exclude": [ix[g] for g in task["exclude_markets"]],
        "holdout": task["holdout"],
        "budget": task["budget"],
        "run_stochastic_process": False,
        "correlations": True,
    }


def _market(case: str) -> tuple[dict, dict]:
    fx = _fx(case)
    y, names, _ = panel(fx["outputs"]["data"])
    ix = {g: i for i, g in enumerate(names)}
    cfg = _market_config(fx["inputs"], ix)
    out = loads(engine.geo_market_selection(np.ascontiguousarray(y), names, json.dumps(cfg)))
    return fx, out


BEST = {
    "EffectSize": "effect_size",
    "Power": "power",
    "AvgScaledL2Imbalance": "avg_scaled_l2_imbalance",
    "Investment": "investment",
    "AvgATT": "avg_att",
    "Average_MDE": "average_mde",
    "ProportionTotal_Y": "proportion_total_y",
    "abs_lift_in_zero": "abs_lift_in_zero",
    "Holdout": "holdout",
    "correlation": "correlation",
}
CURVES = {
    "EffectSize": "effect_size",
    "power": "power",
    "AvgScaledL2Imbalance": "avg_scaled_l2_imbalance",
    "Investment": "investment",
    "AvgATT": "avg_att",
    "AvgDetectedLift": "avg_detected_lift",
}


def _check_table(oracle: str, rows: list[dict], table: dict, cols: dict, keys: dict) -> None:
    n = len(_f(table[next(iter(cols))]))
    assert len(rows) == n
    for r_col, ours_col in keys.items():
        assert [str(x[ours_col]) for x in rows] == [
            str(int(v)) if isinstance(v, float) else str(v)
            for v in (_f(table[r_col]) if isinstance(table[r_col], dict) else table[r_col])
        ], r_col
    for r_col, ours_col in cols.items():
        assert_matches(
            oracle, [np.nan if x[ours_col] is None else x[ours_col] for x in rows], _f(table[r_col])
        )


@pytest.mark.parametrize("case", ["market_vignette_block_exact", "market_sim_b_ridge_exact"])
def test_market_selection(case) -> None:
    fx, out = _market(case)
    o = fx["outputs"]
    assert o["qp"]["calls"] > 0 and o["qp"]["fallbacks"] == 0
    keys = {"ID": "id", "location": "location", "duration": "duration", "rank": "rank"}
    _check_table("geolift_market", out["best_markets"], o["best"], BEST, keys)
    _check_table(
        "geolift_market",
        out["power_curves"],
        o["curves"],
        CURVES,
        {"location": "location", "duration": "duration"},
    )


def test_market_selection_iid() -> None:
    fx, out = _market("market_vignette_iid_stock")
    c = fx["outputs"]["curves"]
    rows = out["power_curves"]
    assert [x["location"] for x in rows] == list(c["location"])
    agree = np.mean([x["power"] for x in rows] == _f(c["power"]))
    assert agree >= MIN_POWER_AGREEMENT, agree
    # imbalance, ATT and detected lift don't depend on the permutations
    for col in ("AvgScaledL2Imbalance", "AvgATT", "AvgDetectedLift", "Investment"):
        assert_matches("geolift_stock", [x[CURVES[col]] for x in rows], _f(c[col]))


def test_power() -> None:
    """GeoLiftPower's simulation table, averaged per duration and effect size as its
    plots and Caliper summarise it."""
    fx = _fx("power_pretest_block_exact")
    task, o = fx["inputs"], fx["outputs"]
    y, names, _ = panel(o["data"])
    ix = {g: i for i, g in enumerate(names)}
    cfg = {
        "treatment_periods": task["treatment_periods"],
        "effect_sizes": task["effect_size"],
        "lookback_window": task["lookback_window"],
        "cpic": task["cpic"],
        "alpha": task["alpha"],
        "ascm": {"progfunc": "none", "fixed_effects": task["fixed_effects"]},
        "one_sided": task["side_of_test"] == "one_sided",
        "permutation": {"type": "block"},
    }
    rows = loads(
        engine.geo_geolift_power(
            np.ascontiguousarray(y), names, [ix[g] for g in task["locations"]], json.dumps(cfg)
        )
    )
    t = pd.DataFrame({k: (_f(v) if isinstance(v, dict) else v) for k, v in o["table"].items()})
    assert len(t) == 2 * 6 * task["lookback_window"]
    g = t.groupby(["duration", "EffectSize"]).mean(numeric_only=True).reset_index()
    assert [(x["duration"], x["effect_size"]) for x in rows] == list(
        zip(g["duration"], g["EffectSize"], strict=True)
    )
    for r_col, ours_col in {
        "power": "power",
        "ScaledL2Imbalance": "avg_scaled_l2_imbalance",
        "Investment": "investment",
        "att_estimator": "avg_att",
        "detected_lift": "avg_detected_lift",
    }.items():
        assert_matches("geolift_market", [x[ours_col] for x in rows], g[r_col])


def test_r_numerics() -> None:
    fx = _fx("numerics")
    i, o = fx["inputs"], fx["outputs"]
    x = dec(i["x"])
    assert np.array_equal(engine.geo_r_round(x, 3), dec(o["round3"]))
    assert np.array_equal(engine.geo_r_round(x, 1), dec(o["round1"]))
    for n, s in enumerate(o["sizes"], start=1):
        assert list(engine.geo_market_default_sizes(n)) == (s if isinstance(s, list) else [s]), n
    q = engine.geo_r_quantile7(list(dec(i["q_x"])), list(dec(i["probs"])))
    assert np.array_equal(q, dec(o["quantile7"]))
    assert np.array_equal(engine.geo_r_seq(-1.37, 2.91, 50), dec(o["seq50"]))
    assert np.array_equal(engine.geo_r_seq(-123.4, 567.8, 250), dec(o["seq250"]))
