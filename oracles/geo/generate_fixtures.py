"""Record reference outputs for the geo oracles (`oracles/test_geo.py`).

References: meridian-geox 1.0.1 (primary) and matched_markets (classic TBR).
Needs the `geo-oracle` dependency group; every case runs in seconds:

    uv run --group geo-oracle python -m oracles.geo.generate_fixtures

JAX runs in float64 (`jax_enable_x64`) so the comparison measures the port,
not float32 rounding; `--float32` also records the reference's default
precision for the single-cell cases (`*_f32`), to report how far default
meridian-geox is from its own float64 results.

The reference's stages are wrapped (not modified) to record exactly what each
one received and returned: the processed panels, strata, candidates, R²,
MDE, placebos, and every `tbr.analyze` call. Writes
`oracles/fixtures/geo/<case>.json` plus `<case>.npz` for arrays.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import importlib.metadata as md
import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oracles.geo.arrays import digest, save_npz
from oracles.geo.data import design_frame
from oracles.harness import FIXTURES

OUT = FIXTURES / "geo"


def _setup(x64: bool) -> None:
    import jax

    jax.config.update("jax_enable_x64", x64)
    jax.config.update("jax_platforms", "cpu")


def _ref(x64: bool) -> dict[str, Any]:
    import jax

    return {
        "name": "meridian-geox",
        "version": md.version("meridian-geox"),
        "jax": jax.__version__,
        "x64": x64,
    }


class Capture:
    """Wrap module functions to record their inputs and outputs."""

    def __init__(self) -> None:
        self.calls: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._undo: list[tuple[Any, str, Any]] = []

    def wrap(self, module: Any, name: str, key: str | None = None) -> None:
        orig = getattr(module, name)
        tag = key or name

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            out = orig(*args, **kwargs)
            self.calls[tag].append({"args": args, "kwargs": kwargs, "out": out})
            return out

        setattr(module, name, wrapper)
        self._undo.append((module, name, orig))

    def __enter__(self) -> Capture:
        return self

    def __exit__(self, *exc: Any) -> None:
        for module, name, orig in reversed(self._undo):
            setattr(module, name, orig)


def _f(a: Any) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


def _write(case: str, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    arrays = {k: np.ascontiguousarray(_small(v)) for k, v in arrays.items()}
    meta = dict(meta)
    meta["inputs"] = dict(meta.get("inputs", {}))
    meta["inputs"]["arrays"] = f"{case}.npz"
    meta["inputs"]["arrays_sha256"] = digest(arrays)
    save_npz(OUT / f"{case}.npz", arrays)
    (OUT / f"{case}.json").write_text(json.dumps(meta, indent=1, default=_json_default))
    print(f"  {case}: {len(arrays)} arrays")


def _small(a: np.ndarray) -> np.ndarray:
    """Store masks and labels as int8 (fixture size); readers cast as needed."""
    a = np.asarray(a)
    if a.dtype.kind in "iu" and a.size and a.min() >= -128 and a.max() <= 127:
        return a.astype(np.int8)
    return a


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, dt.date)):
        return o.isoformat()
    raise TypeError(type(o))


# ---------------------------------------------------------------------------
# Unit cases mirroring meridian-geox's methodology tests (tbr_test.py,
# methodology/util_test.py): same input construction, outputs from the code.


def unit_cases(x64: bool) -> None:
    import jax
    import jax.numpy as jnp
    from meridian_geox import api
    from meridian_geox.methodology import tbr
    from meridian_geox.methodology import util as mu

    arrays: dict[str, np.ndarray] = {}
    cases: list[dict[str, Any]] = []

    def add(kind: str, name: str, inputs: dict[str, Any], outputs: dict[str, Any], params=None):
        for k, v in inputs.items():
            arrays[f"{name}__in__{k}"] = np.asarray(v)
        for k, v in outputs.items():
            arrays[f"{name}__out__{k}"] = _f(v)
        cases.append(
            {
                "kind": kind,
                "name": name,
                "inputs": sorted(inputs),
                "outputs": sorted(outputs),
                "params": params or {},
            }
        )

    # fit_linear_regression
    for name, x, y in [
        ("fit_line", [0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 5.0, 7.0, 9.0]),
        ("fit_constant_x", [100.0, 100.0, 100.0], [110.0, 120.0, 130.0]),
        ("fit_negative_slope", [1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0]),
    ]:
        a, b = tbr._fit_linear_regression(jnp.array(x), jnp.array(y))
        add("fit", name, {"x": x, "y": y}, {"intercept": a, "slope": b})
    key = jax.random.PRNGKey(7)
    x = jax.random.normal(key, (40,)) * 3 + 10
    y = 2.5 * x + jax.random.normal(jax.random.PRNGKey(8), (40,))
    a, b = tbr._fit_linear_regression(x, y)
    add("fit", "fit_noisy", {"x": x, "y": y}, {"intercept": a, "slope": b})

    # get_r2
    control = jax.random.normal(jax.random.PRNGKey(0), (10, 2))
    for name, data, mask, cells in [
        (
            "r2_perfect",
            jnp.concatenate([2.0 * control + 1.0, control], axis=1),
            [[1.0, 1.0, 0.0, 0.0]],
            [1.0],
        ),
        (
            "r2_negative_clamped",
            jnp.concatenate([-2.0 * control + 1.0, control], axis=1),
            [[1.0, 1.0, 0.0, 0.0]],
            [1.0],
        ),
        (
            "r2_multicell",
            jnp.concatenate([2.0 * control + 1.0, 0.5 * control - 1.0, control], axis=1),
            [[1.0, 1.0, 2.0, 2.0, 0.0, 0.0]],
            [1.0, 2.0],
        ),
        ("r2_invalid", jnp.zeros((10, 4)), [[0.0] * 4, [1.0] * 4], [1.0]),
    ]:
        r2 = tbr.get_r2(data, data, jnp.array(mask), jnp.array(cells))
        add("r2", name, {"pre": data, "val": data, "masks": mask, "cells": cells}, {"r2": r2})
    pre = jax.random.normal(jax.random.PRNGKey(3), (20, 9)) + 5
    val = jax.random.normal(jax.random.PRNGKey(4), (8, 9)) + 5
    masks = np.array(jax.random.randint(jax.random.PRNGKey(5), (25, 9), 0, 3))
    r2 = tbr.get_r2(pre, val, jnp.array(masks), jnp.array([1.0, 2.0]))
    add(
        "r2",
        "r2_random_batch",
        {"pre": pre, "val": val, "masks": masks, "cells": [1.0, 2.0]},
        {"r2": r2},
    )

    # get_mde
    def mde_case(name, pre, val, masks, z, cells, test_type):
        r = tbr.get_mde(pre, val, jnp.array(masks), z, test_type, cell_ids=jnp.array(cells))
        add(
            "mde",
            name,
            {"pre": pre, "val": val, "masks": masks, "cells": cells},
            {
                "mde_abs": r.mde_abs,
                "mde_pct": r.mde_pct,
                "p_value": r.p_value,
                "observed": r.observed_conversions,
                "counterfactual": r.counterfactual_conversions,
            },
            {"z_score_sum": z, "test_type": test_type.name.lower()},
        )

    ts = jnp.arange(15, dtype=jnp.float64 if x64 else jnp.float32)
    data = jnp.tile(ts[:, None], (1, 3))
    mde_case(
        "mde_identical",
        data[:10],
        data[10:],
        [[1.0, 0.0, 0.0]],
        1.96,
        [1.0],
        api.TestType.TWO_SIDED,
    )
    k42 = jax.random.PRNGKey(42)
    masks = np.zeros((3, 10))
    for i in range(3):
        masks[i, i : i + 4] = 1.0
    for tt in (api.TestType.TWO_SIDED, api.TestType.ONE_SIDED):
        mde_case(
            f"mde_random_{tt.name.lower()}",
            jax.random.normal(k42, (10, 10)),
            jax.random.normal(k42, (5, 10)),
            masks,
            1.96,
            [1.0],
            tt,
        )
    k123 = jax.random.PRNGKey(123)
    m1 = np.zeros((1, 5))
    m1[0, :2] = 1.0
    mde_case(
        "mde_single_design",
        jax.random.normal(k123, (10, 5)),
        jax.random.normal(k123, (5, 5)) + 10.0,
        m1,
        1.96,
        [1.0],
        api.TestType.TWO_SIDED,
    )
    mm = np.zeros((3, 12))
    for i in range(3):
        mm[i, i % 12] = 1.0
        mm[i, (i + 1) % 12] = 1.0
        mm[i, (i + 2) % 12] = 2.0
        mm[i, (i + 3) % 12] = 2.0
    for tt in (api.TestType.TWO_SIDED, api.TestType.ONE_SIDED):
        mde_case(
            f"mde_multicell_{tt.name.lower()}",
            jax.random.normal(k42, (10, 12)) + 10.0,
            jax.random.normal(k42, (5, 12)) + 10.0,
            mm,
            1.96,
            [1.0, 2.0],
            tt,
        )
    big_masks = np.array(jax.random.randint(jax.random.PRNGKey(11), (60, 9), 0, 2))
    big_masks[:, 0] = 1
    big_masks[:, 1] = 0
    mde_case(
        "mde_batch_60",
        jax.random.normal(jax.random.PRNGKey(12), (30, 9)) * 2 + 20,
        jax.random.normal(jax.random.PRNGKey(13), (10, 9)) * 2 + 20,
        big_masks,
        2.4865,
        [1.0],
        api.TestType.TWO_SIDED,
    )

    # util: p-values, cis, percent lift, regularized log ratio
    for name, est, rmse, tp, tt in [
        ("pval_two_sided", 10.0, 1.0, [0.0, 5.0, 10.0, 15.0], api.TestType.TWO_SIDED),
        ("pval_one_sided", 2.0, 0.5, [-3.0, 1.0, 4.0, 5.0, 9.0], api.TestType.ONE_SIDED),
    ]:
        p = mu.compute_studentized_p_value(est, rmse, jnp.array(tp), tt)
        add(
            "pvalue",
            name,
            {"t_placebo": tp},
            {"p": p},
            {"estimate": est, "rmse": rmse, "test_type": tt.name.lower()},
        )
    tp = np.array(jax.random.normal(jax.random.PRNGKey(21), (37,)))
    for tt in (api.TestType.TWO_SIDED, api.TestType.ONE_SIDED):
        for alpha in (0.1, 0.05):
            lo, hi = mu.compute_cis(100.0, 10.0, jnp.array(tp), alpha, tt)
            add(
                "cis",
                f"cis_{tt.name.lower()}_{alpha}",
                {"t_placebo": tp},
                {"lower": lo, "upper": hi},
                {"estimate": 100.0, "rmse": 10.0, "alpha": alpha, "test_type": tt.name.lower()},
            )
    yt = np.array(1.0 + 0.1 * jax.random.normal(jax.random.PRNGKey(31), (50,)))
    yp = np.array(1.0 + 0.1 * jax.random.normal(jax.random.PRNGKey(32), (50,)))
    lr = np.array(0.05 + 0.01 * jax.random.uniform(jax.random.PRNGKey(33), (50,)))
    for et in api.ExperimentType:
        for tt in api.TestType:
            for ytest, ypred in [(1.1, 1.0), (0.9, 1.0)]:
                e = mu.get_percent_lift(
                    ytest, ypred, 0.04, jnp.array(yt), jnp.array(yp), jnp.array(lr), 0.1, et, tt
                )
                add(
                    "percent_lift",
                    f"pct_{et.name.lower()}_{tt.name.lower()}_{ytest}",
                    {"y_test_placebos": yt, "y_pred_placebos": yp, "placebo_log_rmses": lr},
                    {
                        "point_estimate": e.point_estimate,
                        "lower_bound": e.lower_bound,
                        "upper_bound": e.upper_bound,
                        "standard_deviation": e.standard_deviation,
                        "p_value": e.p_value,
                    },
                    {
                        "y_test": ytest,
                        "y_pred": ypred,
                        "log_rmse": 0.04,
                        "alpha": 0.1,
                        "experiment_type": et.name.lower(),
                        "test_type": tt.name.lower(),
                    },
                )

    # tbr.analyze on the methodology tests' toy panels (flat series with a
    # step in the test period), with their hand-written placebo masks.
    from meridian_geox.methodology.tbr import analyze

    placebos = np.array(
        [
            [0, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 1, 0, 1, 0],
            [0, 0, 0, 1, 0, 1],
            [0, 0, 1, 0, 0, 1],
            [0, 0, 0, 1, 1, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 1, 0, 1, 0],
            [0, 0, 0, 1, 0, 1],
        ]
    )
    noise = np.array(jax.random.normal(jax.random.PRNGKey(99), (15, 6)))
    for et, step, sp_step in [
        (api.ExperimentType.HOLDBACK, 10.0, 20.0),
        (api.ExperimentType.GO_DARK, -10.0, 0.0),
        (api.ExperimentType.HEAVY_UP, 10.0, 30.0),
    ]:
        conv = 100.0 + noise
        conv[10:, :2] += step
        spend = np.full((15, 6), 10.0) + 0.1 * noise
        spend[10:, :2] = sp_step
        mask = np.array([1, 1, 0, 0, 0, 0])
        r = analyze(
            jnp.array(conv[:7]),
            jnp.array(conv[7:10]),
            jnp.array(conv[10:]),
            jnp.array(mask),
            jnp.array(placebos),
            0.1,
            et,
            api.TestType.TWO_SIDED,
            1.0,
            jnp.array(spend[:10]),
            jnp.array(spend[10:]),
        )
        _add_analysis(
            add,
            f"analyze_toy_{et.name.lower()}",
            conv,
            spend,
            10,
            3,
            mask,
            placebos,
            r,
            et,
            api.TestType.TWO_SIDED,
            0.1,
            1,
        )

    arrays = {k: _small(v) for k, v in arrays.items()}
    (OUT / "units.json").write_text(
        json.dumps(
            {
                "reference": _ref(x64),
                "inputs": {"arrays": "units.npz", "arrays_sha256": digest(arrays), "cases": cases},
                "outputs": {"note": "outputs are the __out__ arrays"},
            },
            indent=1,
        )
    )
    arrays = {k: _small(v) for k, v in arrays.items()}
    save_npz(OUT / "units.npz", arrays)
    print(f"  units: {len(cases)} cases")


def _add_analysis(add, name, conv, spend, n_pre, n_val, mask, placebos, r, et, tt, alpha, cell):
    outs = {}
    for est in ("lift", "percent_lift", "icpd"):
        e = getattr(r, est)
        if e is not None:
            for f in (
                "point_estimate",
                "lower_bound",
                "upper_bound",
                "standard_deviation",
                "p_value",
            ):
                outs[f"{est}__{f}"] = getattr(e, f)
    outs["cumulative_lift"] = r.cumulative_lift_with_cis
    outs["counterfactual"] = r.counterfactual_conversions_with_cis
    outs["pointwise"] = r.pointwise_difference_with_cis
    if r.cumulative_icpd_with_cis is not None:
        outs["cumulative_icpd"] = r.cumulative_icpd_with_cis
        outs["counterfactual_spend"] = r.counterfactual_spend
    inputs = {"conversions": conv, "mask": mask, "placebos": placebos}
    if spend is not None:
        inputs["spend"] = spend
    add(
        "analyze",
        name,
        inputs,
        outs,
        {
            "n_pre": n_pre,
            "n_val": n_val,
            "experiment_type": et.name.lower(),
            "test_type": tt.name.lower(),
            "alpha": alpha,
            "cell": cell,
        },
    )


# ---------------------------------------------------------------------------
# Pieces of the design search.


def sobol_case(x64: bool) -> None:
    from scipy.stats import qmc

    arrays = {}
    seeds = [0, 1, 12345, 2**31 - 2]
    import scipy.stats._qmc as qmc_impl

    orig = qmc_impl.rng_integers
    for s in seeds:
        drawn: list[np.ndarray] = []

        def rec(*a, _drawn=drawn, **k):
            out = orig(*a, **k)
            _drawn.append(out)
            return out

        qmc_impl.rng_integers = rec
        try:
            sampler = qmc.Sobol(d=1, scramble=True, rng=s)
        finally:
            qmc_impl.rng_integers = orig
        shift_bits = np.asarray(drawn[0])[0]
        ltm = np.tril(np.asarray(drawn[1]))[0]
        assert int(shift_bits @ (2 ** np.arange(30, dtype=np.uint64))) == int(sampler._shift[0])
        sv = np.array(sampler._sv[0], dtype=np.uint64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            points = sampler.random(10_113).ravel()
        arrays[f"s{s}__shift_bits"] = shift_bits.astype(np.uint8)
        arrays[f"s{s}__ltm"] = ltm.astype(np.uint8)
        arrays[f"s{s}__sv"] = sv
        arrays[f"s{s}__shift"] = np.array([sampler._shift[0]], dtype=np.uint64)
        arrays[f"s{s}__points"] = points
    import scipy

    _write(
        "sobol",
        {
            "reference": {"name": "scipy.stats.qmc.Sobol", "version": scipy.__version__},
            "inputs": {"seeds": seeds, "n": 10_113},
            "outputs": {},
        },
        arrays,
    )


# ---------------------------------------------------------------------------
# Design and readout on example data and Caliper worlds.


def _processed_panels(processed, data: pd.DataFrame) -> dict[str, np.ndarray]:
    from meridian_geox import util

    full = np.concatenate(
        [np.asarray(processed.estimation_train), np.asarray(processed.estimation_eval)]
    )
    out = {"conversions": full}
    fd = processed.filtered_data
    for col in fd.columns:
        if col == "spend" or col.startswith("spend_cell_"):
            out[col] = util.pivot_and_sort_data(fd, col).to_numpy(dtype=float)
    return out


def _cluster_pieces(processed, design_config, key) -> dict[str, np.ndarray]:
    """Replay `cluster_geos` step by step with the same library calls."""
    import jax
    import jax.numpy as jnp
    from jaxkd import extras
    from meridian_geox import generate_candidates as gc
    from tslearn import metrics

    conversions = processed.selection_train.T
    mean = jnp.nanmean(conversions, axis=1)
    cv = jnp.nanstd(conversions, axis=1) / mean
    slope = np.apply_along_axis(gc.linear_fit, axis=1, arr=conversions)
    acf = np.apply_along_axis(gc.autocorrelation, axis=1, arr=conversions)
    ref_ts = jnp.nanmean(conversions, axis=0)
    dtw = np.apply_along_axis(metrics.dtw, axis=1, arr=np.array(conversions), s2=np.array(ref_ts))
    feats = jnp.nan_to_num(jnp.stack([mean, cv, slope, acf, dtw], axis=1))
    std = jax.nn.standardize(feats, axis=0)
    init = extras.k_means_plus_plus_init(key, std, k=design_config.num_strata)
    means, labels = extras.k_means_optimize(std, init, steps=design_config.k_means_iterations)
    return {
        "features": _f(feats),
        "standardized": _f(std),
        "kmeans_init": _f(init),
        "kmeans_means": _f(means),
        "kmeans_labels": np.asarray(labels, dtype=np.int64),
    }


def _design_rows(design_set, geos: list[str], cells: list[str]) -> dict[str, np.ndarray]:
    m = design_set.design_metrics
    ids = list(dict.fromkeys(m["design_id"].astype(str)))
    masks = np.zeros((len(ids), len(geos)), dtype=np.int64)
    gi = {g: i for i, g in enumerate(geos)}
    cols = [
        "mde",
        "mde_abs",
        "p_value (AA)",
        "budget",
        "design_implied_cpic",
        "r2",
        "treatment_conversions_pct",
        "treatment_geo_count",
    ]
    out = {c: np.zeros((len(ids), len(cells))) for c in cols}
    for i, d in enumerate(ids):
        des = design_set.designs[d]
        for c, cell in enumerate(cells):
            k = int(cell.split("_")[1])
            for g in des.designs[cell].treatment_geos:
                masks[i, gi[g]] = k
            row = m[(m["design_id"].astype(str) == d) & (m["cell"] == cell)].iloc[0]
            for col in cols:
                out[col][i, c] = float(row[col])
    res = {f"ranked__{c.split(' ')[0]}": v for c, v in out.items()}
    res["ranked__masks"] = masks
    return res


def design_case(
    case: str,
    data: pd.DataFrame,
    design_config,
    constraints,
    x64: bool,
    note: str,
) -> None:
    from jaxkd import extras
    from meridian_geox import design, generate_candidates
    from meridian_geox.methodology import tbr

    with Capture() as cap:
        cap.wrap(design, "prepare_data")
        cap.wrap(generate_candidates, "cluster_geos")
        cap.wrap(extras, "k_means")
        cap.wrap(generate_candidates, "get_stratified_sampling_candidates", "stratified")
        cap.wrap(generate_candidates, "get_random_candidates", "random")
        cap.wrap(tbr, "get_r2")
        cap.wrap(tbr, "get_mde")
        ds = design.run_design(data, design_config, constraints)

    processed = cap.calls["prepare_data"][0]["out"]
    geos = sorted(processed.filtered_data["location"].unique())
    cells = list(design_config.experiment_types)
    arrays = _processed_panels(processed, data)
    gen = cap.calls["stratified"] or cap.calls["random"]
    arrays["candidates"] = np.asarray(gen[0]["out"], dtype=np.int64)
    arrays["r2"] = _f(cap.calls["get_r2"][0]["out"])
    mde_call = cap.calls["get_mde"][0]
    arrays["top_candidates"] = np.asarray(mde_call["args"][2], dtype=np.int64)
    arrays["mde_pct"] = _f(mde_call["out"].mde_pct)
    arrays["mde_abs"] = _f(mde_call["out"].mde_abs)
    arrays["mde_p_value"] = _f(mde_call["out"].p_value)
    arrays["mde_observed"] = _f(mde_call["out"].observed_conversions)
    arrays["mde_counterfactual"] = _f(mde_call["out"].counterfactual_conversions)
    if cap.calls["cluster_geos"]:
        call = cap.calls["cluster_geos"][0]
        arrays["geo_strata"] = np.asarray(call["out"].labels, dtype=np.int64)
        pieces = _cluster_pieces(call["args"][0], design_config, call["args"][2])
        # The replay must be the call the reference made: same standardised
        # features into k-means, same means and labels out.
        km = cap.calls["k_means"][0]
        assert np.array_equal(pieces["standardized"], _f(km["args"][1]))
        assert np.array_equal(pieces["kmeans_means"], _f(call["out"].means))
        assert np.array_equal(pieces["kmeans_labels"], arrays["geo_strata"])
        arrays.update(pieces)
    arrays.update(_design_rows(ds, geos, cells))
    forced = [g in constraints.included_control_geos for g in geos]
    et = {c: t.name.lower() for c, t in design_config.experiment_types.items()}
    budgets = constraints.budget_constraint
    if not isinstance(budgets, dict):
        budgets = {c: budgets for c in cells} if budgets is not None else {}
    cpic = design_config.cost_per_incremental_conversion
    cfg = {
        "experiment_duration": design_config.experiment_duration.days,
        "cells": [
            {
                "experiment_type": et[c],
                "cost_per_incremental_conversion": cpic.get(c) if isinstance(cpic, dict) else cpic,
                "budget": budgets[c].budget if c in budgets else None,
                "budget_pct": budgets[c].budget_pct if c in budgets else None,
            }
            for c in cells
        ],
        "assignment": design_config.geo_assignment_rule.name.lower(),
        "alpha": design_config.alpha,
        "power": design_config.power,
        "test_type": design_config.test_type.name.lower(),
        "design_output_count": design_config.design_output_count,
        "n_candidates": design_config.n_candidates,
        "n_ranked_candidates": design_config.n_ranked_candidates,
        "max_candidate_generation_retries": design_config.max_candidate_generation_retries,
        "seed": design_config.seed,
        "slope_tolerance": design_config.slope_tolerance,
        "min_r2": design_config.min_r2,
        "num_strata": design_config.num_strata,
        "k_means_iterations": design_config.k_means_iterations,
        "max_conversions_percent": constraints.max_conversions_percent,
    }
    q = ds.designs[next(iter(ds.designs))].quality_check_result
    _write(
        case,
        {
            "reference": _ref(x64),
            "inputs": {
                "note": note,
                "geos": geos,
                "cells": cells,
                "forced_control": forced,
                "config": cfg,
                "request_excluded_geos": sorted(constraints.excluded_geos or []),
                "request_included_control_geos": sorted(constraints.included_control_geos or []),
                "excluded_geos": sorted(next(iter(ds.designs.values())).excluded_geos),
                "outlier_dates": sorted(str(d.date()) for d in (q.outlier_dates if q else [])),
                "outlier_geos": sorted(q.outlier_geos) if q else [],
            },
            "outputs": {"n_designs": len(ds.designs), "z_score_sum": float(mde_call["args"][3])},
        },
        arrays,
    )


def readout_case(
    case: str,
    data: pd.DataFrame,
    design_obj,
    start: str,
    end: str,
    x64: bool,
    note: str,
    **analysis_options: Any,
) -> None:
    from meridian_geox import analysis, api, design, generate_candidates
    from meridian_geox.methodology import tbr

    cfg = api.AnalysisConfig(
        design=design_obj,
        analysis_start_date=pd.to_datetime(start),
        analysis_end_date=pd.to_datetime(end),
        **analysis_options,
    )
    with Capture() as cap:
        cap.wrap(design, "prepare_data")
        cap.wrap(generate_candidates, "get_stratified_sampling_candidates", "stratified")
        cap.wrap(generate_candidates, "get_random_candidates", "random")
        cap.wrap(tbr, "get_r2")
        cap.wrap(analysis, "_get_placebo_masks")
        cap.wrap(tbr, "analyze")
        res = analysis.analyze(data, cfg)

    calls = cap.calls["analyze"]
    first = calls[0]["kwargs"]
    arrays: dict[str, np.ndarray] = {
        "pretest": np.concatenate(
            [_f(first["pretest_train_conversions"]), _f(first["pretest_val_conversions"])]
        ),
        "test": _f(first["test_conversions"]),
        "treatment_mask": np.asarray(first["treatment_mask"], dtype=np.int64),
        "placebos": np.asarray(first["placebo_masks"], dtype=np.int64),
    }
    cells = list(res.results)
    params = []
    for c, call in zip(cells, calls, strict=True):
        kw, r = call["kwargs"], call["out"]
        ps, ts = kw.get("pretest_spend"), kw.get("test_spend")
        if ps is not None:
            arrays[f"{c}__pretest_spend"] = _f(ps)
            arrays[f"{c}__test_spend"] = _f(ts)
        for est in ("lift", "percent_lift", "icpd"):
            e = getattr(r, est)
            if e is not None:
                for f in (
                    "point_estimate",
                    "lower_bound",
                    "upper_bound",
                    "standard_deviation",
                    "p_value",
                ):
                    arrays[f"{c}__{est}__{f}"] = np.array([getattr(e, f)])
        arrays[f"{c}__cumulative_lift"] = _f(r.cumulative_lift_with_cis)
        arrays[f"{c}__counterfactual"] = _f(r.counterfactual_conversions_with_cis)
        arrays[f"{c}__pointwise"] = _f(r.pointwise_difference_with_cis)
        if r.cumulative_icpd_with_cis is not None:
            arrays[f"{c}__cumulative_icpd"] = _f(r.cumulative_icpd_with_cis)
            arrays[f"{c}__counterfactual_spend"] = _f(r.counterfactual_spend)
        params.append(
            {
                "cell": c,
                "cell_id": int(kw["treatment_cell_id"]),
                "experiment_type": kw["experiment_type"].name.lower(),
                "alpha": float(kw["alpha"]),
                "test_type": kw["test_type"].name.lower(),
                "has_spend": ps is not None,
            }
        )
    # Placebo selection: raw candidates over non-treatment geos and their R²
    # on the design-data windows. Storing all 100k would make the fixture
    # megabytes, so keep, in original order, every candidate whose min-R² is
    # in the top 4 * n_top_placebos (which contains the 500 the reference
    # kept, with their tie order preserved) plus 1000 others for the R² check.
    gen = cap.calls["stratified"] or cap.calls["random"]
    raw = np.asarray(gen[0]["out"], dtype=np.int64)
    r2 = _f(cap.calls["get_r2"][0]["out"])
    r2min = np.min(r2, axis=1)
    n_valid = int(np.sum(r2min >= cfg.min_placebo_r2))
    keep_top = 4 * cfg.n_top_placebos
    order = np.argsort(-np.nan_to_num(r2min, nan=-np.inf), kind="stable")
    rest = np.random.default_rng(0).choice(order[keep_top:], 1000, replace=False)
    idx = np.sort(np.concatenate([order[:keep_top], rest]))
    arrays["placebo_raw_index"] = idx
    arrays["placebo_raw"] = raw[idx]
    arrays["placebo_r2"] = r2[idx]
    arrays["placebo_top_cut"] = np.array([np.sort(r2min)[::-1][keep_top - 1]])
    pp = cap.calls["prepare_data"][0]["out"]
    arrays["placebo_selection_train"] = _f(pp.selection_train)
    arrays["placebo_selection_eval"] = _f(pp.selection_eval)
    dc = design_obj.design_config
    q = res.quality_check_result
    _write(
        case,
        {
            "reference": _ref(x64),
            "inputs": {
                "note": note,
                "n_val": dc.experiment_duration.days,
                "cells": params,
                "analysis_start_date": start,
                "analysis_end_date": end,
                "n_top_placebos": cfg.n_top_placebos,
                "min_placebo_r2": cfg.min_placebo_r2,
                "n_placebo_candidates": int(raw.shape[0]),
                "n_placebo_valid": n_valid,
                "outlier_dates": sorted(str(d.date()) for d in (q.outlier_dates if q else [])),
            },
            "outputs": {"cells": cells},
        },
        arrays,
    )


def example_cases(x64: bool, suffix: str = "") -> None:
    from meridian_geox import api

    single = design_frame("design_single_holdback")
    cfg = api.DesignConfig(
        experiment_duration=dt.timedelta(days=30),
        experiment_types=api.ExperimentType.HOLDBACK,
        methodology=api.Methodology.TBR,
        geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
        cost_per_incremental_conversion=1.0,
        cell_count=1,
        design_output_count=5,
        n_candidates=1000,
    )
    cons = api.Constraints(
        excluded_geos={"105"},
        budget_constraint=api.Budget(budget=500000),
        max_conversions_percent=0.3,
    )
    design_case(
        f"design_single_holdback{suffix}",
        single,
        cfg,
        cons,
        x64,
        "meridian-geox e2e_test.test_single_cell_stratified_sampling_holdback_design",
    )
    if suffix:
        readout_case(
            f"readout_single_holdback{suffix}",
            _example("example_analysis_data_single_cell_holdback.csv"),
            _saved_design("example_design_stratified_sampling_holdback.json"),
            "2020-04-01",
            "2020-04-30",
            x64,
            "meridian-geox e2e_test.test_single_cell_stratified_sampling_holdback_analysis",
        )
        return
    rnd = api.DesignConfig(
        experiment_duration=dt.timedelta(days=30),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        cost_per_incremental_conversion=1.0,
        design_output_count=5,
        n_candidates=1000,
    )
    design_case(
        "design_single_random",
        single,
        rnd,
        cons,
        x64,
        "meridian-geox e2e_test.test_single_cell_random_holdback_design",
    )
    bad = design_frame("design_single_outliers")
    design_case(
        "design_single_outliers",
        bad,
        cfg,
        cons,
        x64,
        "meridian-geox e2e_test.test_single_cell_stratified_sampling_holdback_design_with_outliers",
    )
    multi = design_frame("design_multi_go_dark_heavy_up")
    mcfg = api.DesignConfig(
        experiment_duration=dt.timedelta(days=30),
        experiment_types={
            "cell_1": api.ExperimentType.GO_DARK,
            "cell_2": api.ExperimentType.HEAVY_UP,
        },
        geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
        cell_count=2,
        design_output_count=5,
        n_candidates=1000,
    )
    mcons = api.Constraints(
        excluded_geos={"105"},
        budget_constraint={
            "cell_1": api.Budget(budget_pct=-1.0),
            "cell_2": api.Budget(budget_pct=1.0),
        },
        max_conversions_percent=0.3,
    )
    design_case(
        "design_multi_go_dark_heavy_up",
        multi,
        mcfg,
        mcons,
        x64,
        "meridian-geox e2e_test.test_multicell_stratified_sampling_design_go_dark_heavy_up",
    )
    readout_case(
        "readout_single_holdback",
        _example("example_analysis_data_single_cell_holdback.csv"),
        _saved_design("example_design_stratified_sampling_holdback.json"),
        "2020-04-01",
        "2020-04-30",
        x64,
        "meridian-geox e2e_test.test_single_cell_stratified_sampling_holdback_analysis",
    )
    # One-sided, at another alpha, without spend (so no iCPD).
    nospend = _example("example_analysis_data_single_cell_holdback.csv")
    nospend = nospend.drop(columns=[c for c in nospend.columns if c.startswith("spend")])
    readout_case(
        "readout_single_holdback_one_sided",
        nospend,
        _saved_design("example_design_stratified_sampling_holdback.json"),
        "2020-04-01",
        "2020-04-30",
        x64,
        "single-cell holdback analysis, one-sided at alpha 0.05, spend columns dropped",
        test_type=api.TestType.ONE_SIDED,
        alpha=0.05,
    )
    readout_case(
        "readout_multi_go_dark_heavy_up",
        _example("example_analysis_data_multi_cell_go_dark_heavy_up.csv"),
        _saved_design("example_multicell_design_stratified_sampling_go_dark_heavy_up.json"),
        "2020-04-01",
        "2020-04-30",
        x64,
        "meridian-geox e2e_test.test_multicell_stratified_sampling_analysis_go_dark_heavy_up",
    )
    pieces_case(single, x64)


def _example(name: str) -> pd.DataFrame:
    from oracles.geo.data import meridian_geox_example

    return meridian_geox_example(name)


def _saved_design(name: str):
    import meridian_geox
    from meridian_geox import api

    path = Path(meridian_geox.__file__).parent / "data" / name
    return api.Design.load_from_json(path.read_text())


def pieces_case(single: pd.DataFrame, x64: bool) -> None:
    """Stratified-mask construction, slope filter and outlier dates."""
    import jax.numpy as jnp
    from meridian_geox import api, design
    from meridian_geox import generate_candidates as gc
    from meridian_geox.data_quality import data_quality as dq
    from meridian_geox.methodology import tbr

    data = single[single["location"] != "105"]
    processed = design.prepare_data(data, dt.timedelta(days=30), api.Constraints())
    train = np.asarray(processed.selection_train)
    n = train.shape[1]
    rng = np.random.default_rng(2026)
    strata = rng.integers(0, 4, n)
    _, counts = np.unique(strata, return_counts=True)
    from scipy.stats import qmc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sobol = qmc.Sobol(d=1, scramble=True, rng=5).random(n + 10_000).ravel()
    geo_conv = train.sum(axis=0)
    maxc = 0.3 * geo_conv.sum()
    arrays: dict[str, np.ndarray] = {
        "train": train,
        "strata": strata.astype(np.int64),
        "counts": counts.astype(np.int64),
        "sobol": sobol,
    }
    offsets, perms, seqs, geos_out, masks1, masks2 = [], [], [], [], [], []
    for _ in range(40):
        off = int(rng.integers(0, 9_999))
        perm = rng.permutation(n)
        seq = gc.get_minimal_discrepancy_stratum_labels(off, jnp.array(counts), jnp.array(sobol), n)
        geos = gc.get_stratified_geo_sequence(seq, jnp.array(perm), jnp.array(strata))
        gs = np.take(strata, np.array(geos))
        m1 = gc.compute_mask_maximizing_conversions(np.array(geos), gs, geo_conv, maxc, 1)
        m2 = gc.compute_mask_maximizing_conversions(np.array(geos), gs, geo_conv, maxc / 2, 2)
        offsets.append(off)
        perms.append(perm)
        seqs.append(np.asarray(seq))
        geos_out.append(np.asarray(geos))
        masks1.append(m1)
        masks2.append(m2)
    arrays.update(
        offsets=np.array(offsets, dtype=np.int64),
        perms=np.array(perms, dtype=np.int64),
        stratum_seqs=np.array(seqs, dtype=np.int64),
        geo_sequences=np.array(geos_out, dtype=np.int64),
        masks_1cell=np.array(masks1, dtype=np.int64),
        masks_2cell=np.array(masks2, dtype=np.int64),
        max_conversions=np.array([maxc]),
    )
    # Slope filter on the multi-cell data for random assignments.
    multi = _example("example_design_data_multi_cell_go_dark_heavy_up.csv")
    multi = multi[multi["location"] != "105"]
    mp = design.prepare_data(multi, dt.timedelta(days=30), api.Constraints())
    sm = rng.integers(0, 3, (400, mp.selection_train.shape[1]))
    arrays["slope_masks"] = sm.astype(np.int64)
    arrays["slope_conversions"] = _f(mp.selection_train)
    for cell in ("cell_1", "cell_2"):
        sp = mp.selection_train_spend[cell]
        arrays[f"slope_spend_{cell}"] = _f(sp)
        for tol in (0.1, 0.2, 0.5):
            ok = tbr.check_slope_similarity(
                jnp.array(sm), mp.selection_train, sp, tol, float(cell[-1])
            )
            arrays[f"slope_ok_{cell}_{tol}"] = np.asarray(ok).astype(np.int64)
    # Outlier pretest dates (data_quality._detect_pretest_date_outliers).
    bad = single.copy()
    bad.loc[bad["date"] == pd.to_datetime("2020-01-15"), "conversions"] *= 99999.0
    by_date = bad.groupby("date")["conversions"].sum().sort_index()
    t = (by_date.index - by_date.index[0]).days.values.astype(float)
    y = by_date.to_numpy(dtype=float)
    gaps, cutoff = dq._detect_pretest_date_outliers(y=y, t=t, multiplier=3.0)
    arrays.update(
        outlier_y=y, outlier_t=t, outlier_gaps=_f(gaps), outlier_cutoff=np.array([cutoff])
    )
    for name, (yy, tt) in {
        "smooth": (single.groupby("date")["conversions"].sum().to_numpy(dtype=float), None),
    }.items():
        tt = np.arange(len(yy), dtype=float)
        g2, c2 = dq._detect_pretest_date_outliers(y=yy, t=tt, multiplier=3.0)
        arrays.update(
            {
                f"outlier_{name}_y": yy,
                f"outlier_{name}_gaps": _f(g2),
                f"outlier_{name}_cutoff": np.array([c2]),
            }
        )
    _write(
        "pieces",
        {
            "reference": _ref(x64),
            "inputs": {
                "note": "meridian-geox example design data; numpy-drawn strata, offsets, permutations"
            },
            "outputs": {},
        },
        arrays,
    )


def world_cases(x64: bool) -> None:
    """A Caliper world (us_dtc preset) with a known go-dark test on Meta."""
    from meridian_geox import api, design

    from caliper.contracts import Intervention
    from caliper_sim.worlds.presets import us_dtc
    from oracles.geo.data import true_effect, world_frame

    config = us_dtc(seed=11, n_days=150)
    pre = design_frame("design_world_go_dark")
    dcfg = api.DesignConfig(
        experiment_duration=dt.timedelta(days=30),
        experiment_types=api.ExperimentType.GO_DARK,
        geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
        design_output_count=5,
        n_candidates=2000,
        min_r2=0.5,
    )
    cons = api.Constraints(
        budget_constraint=api.Budget(budget_pct=-1.0), max_conversions_percent=0.3
    )
    design_case(
        "design_world_go_dark",
        pre,
        dcfg,
        cons,
        x64,
        "caliper_sim us_dtc(seed=11, n_days=150), first 120 days",
    )
    ds = design.run_design(pre, dcfg, cons)
    best = ds.designs[ds.design_metrics.design_id.iloc[0]]
    geos = sorted(best.designs["cell_1"].treatment_geos)
    iv = Intervention(
        channel_id="meta",
        geo_ids=geos,
        start_day=120,
        end_day=150,
        spend_multiplier=0.0,
        label="go-dark",
    )
    full = world_frame(config, [iv], ["meta"])
    start = pd.Timestamp(config.start_date) + pd.Timedelta(days=120)
    end = pd.Timestamp(config.start_date) + pd.Timedelta(days=149)
    readout_case(
        "readout_world_go_dark",
        full,
        best,
        str(start.date()),
        str(end.date()),
        x64,
        f"caliper_sim us_dtc(seed=11, n_days=150), meta go-dark in {len(geos)} geos, days 120-149; "
        f"true effect of ads {-true_effect(config, [iv], [], set(geos), start, end):.2f}",
    )


DISTRIBUTION_SEEDS = list(range(8))


def candidate_stats(
    masks: np.ndarray, r2_min: np.ndarray, train: np.ndarray, n_cells: int
) -> dict[str, float]:
    """Summary of a candidate set, shared with oracles/test_geo.py."""
    vol = train.sum(axis=0)
    out: dict[str, float] = {}
    for c in range(1, n_cells + 1):
        out[f"treated_geos_cell_{c}"] = float(np.mean(np.sum(masks == c, axis=1)))
        out[f"treated_share_cell_{c}"] = float(
            np.mean(((masks == c) * vol).sum(axis=1)) / vol.sum()
        )
    q90, q99 = np.nanquantile(r2_min, [0.9, 0.99])
    out["r2_q90"] = float(q90)
    out["r2_q99"] = float(q99)
    return out


def distribution_case(x64: bool) -> None:
    """The reference's design search over several seeds: what its random
    candidates look like and the best MDE it finds. Caliper's own generator
    is compared with these seed averages (its RNG differs from JAX's)."""
    import copy

    from meridian_geox import design, generate_candidates
    from meridian_geox.methodology import tbr

    configs = _distribution_configs()
    out: dict[str, Any] = {}
    for name, (data, cfg, cons) in configs.items():
        runs = []
        for seed in DISTRIBUTION_SEEDS:
            c = copy.deepcopy(cfg)
            c.seed = seed
            with Capture() as cap:
                cap.wrap(design, "prepare_data")
                cap.wrap(generate_candidates, "get_stratified_sampling_candidates", "stratified")
                cap.wrap(generate_candidates, "get_random_candidates", "random")
                cap.wrap(tbr, "get_r2")
                ds = design.run_design(data, c, cons)
            processed = cap.calls["prepare_data"][0]["out"]
            gen = cap.calls["stratified"] or cap.calls["random"]
            masks = np.asarray(gen[0]["out"])
            r2 = np.min(np.asarray(cap.calls["get_r2"][0]["out"], dtype=float), axis=1)
            st = candidate_stats(
                masks,
                r2,
                np.asarray(processed.selection_train, dtype=float),
                len(c.experiment_types),
            )
            m = ds.design_metrics
            first = m["design_id"].iloc[0]
            st["best_max_mde"] = float(m[m["design_id"] == first]["mde"].max())
            runs.append(st)
        out[name] = runs
    (OUT / "candidate_distribution.json").write_text(
        json.dumps(
            {
                "reference": _ref(x64),
                "inputs": {
                    "seeds": DISTRIBUTION_SEEDS,
                    "cases": {k: f"same data and config as {k}.json, seed varied" for k in configs},
                },
                "outputs": out,
            },
            indent=1,
        )
    )
    print(f"  candidate_distribution: {len(configs)} configs x {len(DISTRIBUTION_SEEDS)} seeds")


def _distribution_configs():
    from meridian_geox import api

    single = _example("example_design_data_single_cell.csv")
    multi = _example("example_design_data_multi_cell_go_dark_heavy_up.csv")
    cons = api.Constraints(
        excluded_geos={"105"},
        budget_constraint=api.Budget(budget=500000),
        max_conversions_percent=0.3,
    )
    mcons = api.Constraints(
        excluded_geos={"105"},
        budget_constraint={
            "cell_1": api.Budget(budget_pct=-1.0),
            "cell_2": api.Budget(budget_pct=1.0),
        },
        max_conversions_percent=0.3,
    )
    common = dict(
        experiment_duration=dt.timedelta(days=30), design_output_count=5, n_candidates=1000
    )
    return {
        "design_single_holdback": (
            single,
            api.DesignConfig(
                experiment_types=api.ExperimentType.HOLDBACK,
                geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
                cost_per_incremental_conversion=1.0,
                **common,
            ),
            cons,
        ),
        "design_single_random": (
            single,
            api.DesignConfig(
                experiment_types=api.ExperimentType.HOLDBACK,
                geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
                cost_per_incremental_conversion=1.0,
                **common,
            ),
            cons,
        ),
        "design_multi_go_dark_heavy_up": (
            multi,
            api.DesignConfig(
                experiment_types={
                    "cell_1": api.ExperimentType.GO_DARK,
                    "cell_2": api.ExperimentType.HEAVY_UP,
                },
                geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
                cell_count=2,
                **common,
            ),
            mcons,
        ),
    }


# ---------------------------------------------------------------------------
# matched_markets classic TBR.


def classic_cases() -> None:
    import matched_markets
    from matched_markets.examples import salesandcost
    from matched_markets.methodology import tbr as mm_tbr

    from oracles.geo.data import MATCHED_MARKETS_COMMIT, matched_markets_csv, sha256_file

    snc = matched_markets_csv("salesandcost.csv")
    ga = matched_markets_csv("geoassignment.csv")
    data = salesandcost.example_data_formatted(str(snc.parent))
    # The example's cost is 0 everywhere except the treatment group's test
    # period, so a fit on it is degenerate (zero pre-period scale, NaN
    # everywhere in the reference). For a real cost oracle, spend follows
    # sales with deterministic noise, plus the example's test-period cost.
    rng = np.random.default_rng(20151)
    spend = data.copy()
    spend["cost"] = data["cost"] + 0.05 * data["sales"] * rng.uniform(0.5, 1.5, len(data))
    # Constant non-zero control in the pre-period: statsmodels solves the
    # rank-deficient fit with a pseudo-inverse (DECISIONS D94).
    const = data.copy()
    ctrl_pre = (const["geo.group"] == 1) & (const["period"] == 0)
    n_ctrl = const.loc[ctrl_pre].groupby("date")["sales"].transform("size")
    const.loc[ctrl_pre, "sales"] = 24000.0 / n_ctrl
    variants = (("sales", data, "sales"), ("cost", spend, "cost"), ("constctrl", const, "sales"))
    arrays: dict[str, np.ndarray] = {}
    cases = []
    for label, frame, target in variants:
        for tails in (1, 2):
            for level in (0.8, 0.9):
                for cooldown in (True, False):
                    m = mm_tbr.TBR(use_cooldown=cooldown)
                    m.fit(
                        frame,
                        target,
                        key_response="sales",
                        key_cost="cost",
                        key_group="geo.group",
                        key_period="period",
                        key_date="date",
                    )
                    s = m.summary(level=level, tails=tails, report="all", threshold=0.0)
                    name = f"snc_{label}_t{tails}_l{level}_c{int(cooldown)}"
                    ad = m.analysis_data
                    periods = (1, 2) if cooldown else (1,)
                    pre = ad[ad["period"] == 0]
                    tst = ad[ad["period"].isin(periods)]
                    for grp, gname in ((2, "treatment"), (1, "control")):
                        arrays[f"{name}__pre_{gname}"] = pre.loc[grp][target].to_numpy(dtype=float)
                        arrays[f"{name}__test_{gname}"] = tst.loc[grp][target].to_numpy(dtype=float)
                    for col in ("estimate", "precision", "lower", "upper", "scale", "probability"):
                        arrays[f"{name}__{col}"] = s[col].to_numpy(dtype=float)
                    arrays[f"{name}__params"] = np.asarray(m.pre_period_model.params, dtype=float)
                    cases.append({"name": name, "level": level, "tails": tails, "threshold": 0.0})
    _write(
        "classic_tbr_salesandcost",
        {
            "reference": {
                "name": "matched_markets",
                "version": f"git {MATCHED_MARKETS_COMMIT}",
                "module": matched_markets.__name__,
            },
            "inputs": {
                "cases": cases,
                "salesandcost_sha256": sha256_file(snc),
                "geoassignment_sha256": sha256_file(ga),
            },
            "outputs": {},
        },
        arrays,
    )


# ---------------------------------------------------------------------------
# trimmed_match (port 7).

#: Test, cooldown and design windows of trimmed_match's example data, as in
#: the package's post-analysis and design colabs.
TM_TEST = ("2020-11-04", "2020-12-01")
TM_COOLDOWN_END = "2020-12-16"
TM_DESIGN = ("2020-01-01", "2020-10-01")
TM_EVAL = ("2020-09-03", "2020-10-01")


def trimmed_match_cases() -> None:
    import warnings as _w

    from oracles.geo.trimmed_match_ref import REPO, TRIMMED_MATCH_COMMIT, load

    est, ga, tmd = load()
    pa = importlib.import_module("trimmed_match.post_analysis.trimmed_match_post_analysis")
    cc = importlib.import_module("trimmed_match.design.common_classes")
    arrays: dict[str, np.ndarray] = {}
    cases: list[dict[str, Any]] = []

    def tm(name, dr, ds, max_trim=0.25, confidence=0.8, trim_rate=-1.0, note=""):
        dr, ds = np.asarray(dr, dtype=float), np.asarray(ds, dtype=float)
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            r = est.TrimmedMatch(list(dr), list(ds), max_trim).Report(confidence, trim_rate)
        arrays[f"{name}__dr"] = dr
        arrays[f"{name}__ds"] = ds
        arrays[f"{name}__scalars"] = np.array(
            [r.estimate, r.std_error, r.trim_rate, r.conf_interval_low, r.conf_interval_up]
        )
        arrays[f"{name}__epsilons"] = np.asarray(r.epsilons, dtype=float)
        arrays[f"{name}__trimmed"] = np.array(
            sorted(int(i) for i in r.trimmed_pairs_indices), dtype=np.int64
        )
        arrays[f"{name}__candidates"] = np.array(
            [[c.trim_rate, c.iroas, c.std_error] for c in r.candidate_results], dtype=float
        )
        cases.append(
            {
                "name": name,
                "max_trim_rate": max_trim,
                "confidence": confidence,
                "trim_rate": trim_rate,
                "note": note,
            }
        )

    # estimator_test.py's data, at its trim rates.
    dr0, ds0 = [1.0, 10.0, 3.0, 8.0], [1.0, 5.0, 2.0, 5.0]
    tm("unit_auto", dr0, ds0, note="estimator_test.py data, data-driven trim rate")
    tm("unit_trim0", dr0, ds0, trim_rate=0.0, note="estimator_test.py, trim 0")
    tm("unit_trim_020", dr0, ds0, trim_rate=0.2, note="estimator_test.py, trim 0.2")
    rng = np.random.default_rng(20201104)
    for n in (5, 8, 13, 25, 60, 101):
        ds = rng.gamma(2.0, 50.0, n)
        dr = 3.0 * ds + rng.normal(0.0, 80.0, n)
        dr[: max(1, n // 10)] += rng.normal(0.0, 2000.0, max(1, n // 10))  # a few odd pairs
        for conf in (0.8, 0.9):
            tm(
                f"random_n{n}_c{conf}",
                dr,
                ds,
                confidence=conf,
                note="positive spend gaps, outliers",
            )
        tm(f"random_n{n}_trim01", dr, ds, trim_rate=0.1, note="fixed trim 0.1")
    for n in (10, 30):
        ds = -rng.gamma(2.0, 40.0, n)
        dr = 2.0 * ds + rng.normal(0.0, 60.0, n)
        tm(f"negative_n{n}", dr, ds, note="go-dark style: negative spend gaps")
        dsm = rng.normal(0.0, 40.0, n)
        drm = 1.5 * dsm + rng.normal(0.0, 30.0, n)
        tm(f"mixed_n{n}", drm, dsm, note="spend gaps of both signs")
    ds = np.round(rng.uniform(1, 6, 20))
    tm("ties_spend", 2.0 * ds + rng.normal(0, 3, 20), ds, note="ties in delta spend")
    ds = rng.uniform(1, 10, 12)
    tm("ties_theta", 2.0 * ds, ds, note="every pairwise slope equal (ties in theta)")
    tm("max_trim_010", dr0 * 3, ds0 * 3, max_trim=0.1, note="max trim rate 0.1")
    ds = rng.gamma(2.0, 50.0, 25)
    dr = 3.0 * ds + rng.normal(0.0, 80.0, 25)
    dr[:4] += rng.normal(0.0, 3000.0, 4)
    tm("max_trim_045", dr, ds, max_trim=0.45, note="max trim above the core's 0.3 (clamped)")
    tm(
        "trim_035_above_core",
        dr,
        ds,
        max_trim=0.45,
        trim_rate=0.35,
        note="fixed trim between the core's 0.3 and the wrapper's max: falls back to data-driven",
    )

    # Inputs the reference refuses: record its message; Caliper must refuse too.
    errors = []

    def tm_error(name, dr, ds, max_trim=0.25, confidence=0.8, trim_rate=-1.0):
        try:
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                est.TrimmedMatch(list(map(float, dr)), list(map(float, ds)), max_trim).Report(
                    confidence, trim_rate
                )
        except Exception as e:  # noqa: BLE001 (the reference raises several types)
            errors.append(
                {
                    "name": name,
                    "dr": [float(x) for x in dr],
                    "ds": [float(x) for x in ds],
                    "max_trim_rate": max_trim,
                    "confidence": confidence,
                    "trim_rate": trim_rate,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            return
        raise AssertionError(f"{name}: the reference accepted it")

    r3 = rng.normal(0, 1, 7)
    s3 = rng.gamma(2, 1, 7)
    tm_error("n3_trim01", r3[:3], s3[:3], trim_rate=0.1)
    tm_error("n5_trim03", r3[:5], s3[:5], max_trim=0.4, trim_rate=0.3)
    tm_error("n7_trim03", r3, s3, max_trim=0.4, trim_rate=0.3)
    tm_error("length_mismatch", r3, s3[:6])
    tm_error("zero_spend", r3, np.zeros(7))
    tm_error("trim_above_max", r3, s3, trim_rate=0.3)
    tm_error("confidence_0", r3, s3, confidence=0.0)
    tm_error("confidence_15", r3, s3, confidence=1.5)
    tm_error("negative_max_trim", r3, s3, max_trim=-0.1)

    # Post-analysis of the package's example experiment.
    post = pd.read_csv(
        REPO / "trimmed_match" / "example_datasets" / "example_data_for_post_analysis.csv"
    )
    post["date"] = pd.to_datetime(post["date"])
    t0, t1 = pd.Timestamp(TM_TEST[0]), pd.Timestamp(TM_TEST[1])
    post["period"] = np.select(
        [post["date"] < t0, post["date"] <= t1, post["date"] <= pd.Timestamp(TM_COOLDOWN_END)],
        [0, 1, 2],
        default=-1,
    )
    post_out = {}
    for cooldown in (False, True):
        d = pa.prepare_data_for_post_analysis(post, exclude_cooldown=not cooldown)
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            res = pa.calculate_experiment_results(d)
        key = "post_cooldown" if cooldown else "post"
        for f in ("treatment_response", "control_response", "treatment_cost", "control_cost"):
            arrays[f"{key}__{f}"] = np.asarray(getattr(d, f), dtype=float)
        arrays[f"{key}__pair"] = np.asarray(d.pair, dtype=np.int64)
        arrays[f"{key}__results"] = np.array(
            [
                res.report.estimate,
                res.report.conf_interval_low,
                res.report.conf_interval_up,
                res.report.trim_rate,
                res.incremental_cost,
                res.incremental_response,
                res.incremental_response_lower,
                res.incremental_response_upper,
            ]
        )
        arrays[f"{key}__trimmed_pairs"] = np.array(
            sorted(int(p) for p in res.trimmed_pairs), dtype=np.int64
        )
        post_out[key] = {"n_pairs": len(d.pair)}

    # Pair design on the package's design example.
    design_data = pd.read_csv(
        REPO / "trimmed_match" / "example_datasets" / "example_data_for_design.csv"
    )
    design_data["date"] = pd.to_datetime(design_data["date"])
    obj = tmd.TrimmedMatchGeoXDesign(
        cc.GeoXType.HEAVY_UP,
        pretest_data=design_data,
        time_window_for_design=cc.TimeWindow(*TM_DESIGN),
        time_window_for_eval=cc.TimeWindow(*TM_EVAL),
        response="response",
        spend_proxy="cost",
        matching_metrics={"response": 1.0, "cost": 0.01},
    )
    obj.create_geo_pairs(use_cross_validation=True)
    pairs = obj.pairs[0]
    win = design_data[
        design_data["date"].between(*map(pd.Timestamp, TM_DESIGN))
        | design_data["date"].between(*map(pd.Timestamp, TM_EVAL))
    ]
    train = win[~win["date"].between(*map(pd.Timestamp, TM_EVAL))]
    geos = np.sort(design_data["geo"].unique())
    arrays["pairs__geos"] = geos.astype(np.int64)
    for col in ("response", "cost"):
        arrays[f"pairs__train_{col}"] = (
            train.groupby("geo")[col].sum().reindex(geos, fill_value=0.0).to_numpy(float)
        )
    arrays["pairs__total_response"] = (
        win.groupby("geo")["response"].sum().reindex(geos, fill_value=0.0).to_numpy(float)
    )
    arrays["pairs__pair"] = pairs["pair"].to_numpy(np.int64)
    arrays["pairs__geo1"] = pairs["geo1"].to_numpy(np.int64)
    arrays["pairs__geo2"] = pairs["geo2"].to_numpy(np.int64)
    arrays["pairs__distance"] = pairs["distance"].to_numpy(float)
    # An odd number of geos: the one with the largest response is left out.
    odd_geos = geos[1:]
    odd = design_data[design_data["geo"].isin(odd_geos)]
    obj = tmd.TrimmedMatchGeoXDesign(
        cc.GeoXType.HEAVY_UP,
        pretest_data=odd,
        time_window_for_design=cc.TimeWindow(*TM_DESIGN),
        time_window_for_eval=cc.TimeWindow(*TM_EVAL),
        response="response",
        spend_proxy="cost",
        matching_metrics={"response": 1.0, "cost": 0.01},
    )
    obj.create_geo_pairs(use_cross_validation=True)
    pairs = obj.pairs[0]
    owin = win[win["geo"].isin(odd_geos)]
    otrain = owin[~owin["date"].between(*map(pd.Timestamp, TM_EVAL))]
    arrays["pairs_odd__geos"] = odd_geos.astype(np.int64)
    for col in ("response", "cost"):
        arrays[f"pairs_odd__train_{col}"] = (
            otrain.groupby("geo")[col].sum().reindex(odd_geos, fill_value=0.0).to_numpy(float)
        )
    arrays["pairs_odd__total_response"] = (
        owin.groupby("geo")["response"].sum().reindex(odd_geos, fill_value=0.0).to_numpy(float)
    )
    arrays["pairs_odd__pair"] = pairs["pair"].to_numpy(np.int64)
    arrays["pairs_odd__geo1"] = pairs["geo1"].to_numpy(np.int64)
    arrays["pairs_odd__geo2"] = pairs["geo2"].to_numpy(np.int64)
    arrays["pairs_odd__distance"] = pairs["distance"].to_numpy(float)

    # Balance tests.
    sign_inputs = [rng.normal(0.2 * k, 1.0, n) for k, n in enumerate((7, 20, 21, 50, 87))]
    for i, x in enumerate(sign_inputs):
        arrays[f"sign_{i}__x"] = x
        arrays[f"sign_{i}__out"] = np.array(
            [ga.binomial_sign_test(x, c) for c in (0.2, 0.5, 0.8, 0.95)], dtype=np.int64
        )
        # The statistics behind it: positive and negative counts against the
        # binomial upper quantile (as geo_assignment.binomial_sign_test).
        from scipy import stats as _st

        arrays[f"sign_{i}__stats"] = np.array(
            [
                [
                    float(np.sum(x > 0)),
                    float(np.sum(x < 0)),
                    _st.binom.ppf(0.5 + 0.5 * c, len(x), 0.5),
                ]
                for c in (0.2, 0.5, 0.8, 0.95)
            ]
        )
    from scipy import stats

    qs = np.array([0.55, 0.6, 0.75, 0.9, 0.975])
    ns = np.array([1, 2, 7, 20, 21, 50, 87, 200])
    arrays["binom_ppf__q"] = qs
    arrays["binom_ppf__n"] = ns
    arrays["binom_ppf__out"] = np.array([[stats.binom.ppf(q, n, 0.5) for q in qs] for n in ns])
    for i in range(6):
        v = rng.gamma(1.5, 100.0, 24)
        a = rng.permutation(np.r_[np.ones(12, bool), np.zeros(12, bool)])
        arrays[f"repr_{i}__values"] = v
        arrays[f"repr_{i}__assignment"] = a.astype(np.int64)
        arrays[f"repr_{i}__out"] = np.array(
            [
                ga.representativeness_test(v, a, mr, mg, mf)
                for mr, mg, mf in (
                    (0.0, 1, 1.0),
                    (1000.0, 5, 0.3),
                    (1200.0, 12, 0.2),
                    (0.0, 13, 1.0),
                )
            ],
            dtype=np.int64,
        )
        dr, ds = rng.normal(0, 50, 12), rng.gamma(2, 20, 12)
        arrays[f"aa_{i}__dr"] = dr
        arrays[f"aa_{i}__ds"] = ds
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            arrays[f"aa_{i}__out"] = np.array(
                [ga.trimmed_match_aa_test(dr, ds, c) for c in (0.5, 0.8)], dtype=np.int64
            )
            # The interval the A/A test checks for 0 (as trimmed_match_aa_test).
            arrays[f"aa_{i}__ci"] = np.array(
                [
                    [r.conf_interval_low, r.conf_interval_up]
                    for r in (
                        est.TrimmedMatch(dr.tolist(), ds.tolist()).Report(confidence=c)
                        for c in (0.5, 0.8)
                    )
                ]
            )
    _write(
        "trimmed_match",
        {
            "reference": {"name": "trimmed_match", "version": f"git {TRIMMED_MATCH_COMMIT[:7]}"},
            "inputs": {
                "cases": cases,
                "post_analysis": {"test": TM_TEST, "cooldown_end": TM_COOLDOWN_END, **post_out},
                "pairs": {
                    "design": TM_DESIGN,
                    "eval": TM_EVAL,
                    "weights": {"response": 1.0, "cost": 0.01},
                },
                "sign_confidences": [0.2, 0.5, 0.8, 0.95],
                "repr_params": [[0.0, 1, 1.0], [1000.0, 5, 0.3], [1200.0, 12, 0.2], [0.0, 13, 1.0]],
                "aa_confidences": [0.5, 0.8],
                "errors": errors,
            },
            "outputs": {},
        },
        arrays,
    )


def norm_ppf_case() -> None:
    """scipy's normal quantile (Cephes ndtri) on a grid, for a bit-for-bit check.

    scipy's wheels compile ndtri's polynomial steps with fused multiply-adds
    on arm64 (this fixture's platform); Caliper fuses the same steps. The tail
    branch uses the platform `log`, so other platforms can be 1 ulp off on a
    few points (DECISIONS D93).
    """
    import platform

    import scipy
    from scipy import special

    tails = np.concatenate([10.0 ** -np.linspace(1, 300, 2000), [5e-324, 1e-310]])
    core = np.linspace(0.0, 1.0, 16_001)[1:-1]
    p = np.unique(np.concatenate([tails, core, 1 - tails[tails > 1e-16], [0.5, 0.135335283]]))
    _write(
        "norm_ppf",
        {
            "reference": {
                "name": "scipy.special.ndtri",
                "version": scipy.__version__,
                "machine": platform.machine(),
            },
            "inputs": {"note": "tails 1e-300..0.1, a uniform core grid, 1 - tails"},
            "outputs": {},
        },
        {"p": p, "ppf": special.ndtri(p)},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--float32", action="store_true", help="also record default-precision cases")
    ap.add_argument(
        "--only",
        default=None,
        help="comma-separated: units,sobol,example,world,classic,distribution,trimmed,norm_ppf",
    )
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    warnings.simplefilter("ignore")
    import logging

    logging.disable(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    _setup(True)
    steps = {
        "units": lambda: unit_cases(True),
        "sobol": lambda: sobol_case(True),
        "example": lambda: example_cases(True),
        "world": lambda: world_cases(True),
        "classic": classic_cases,
        "distribution": lambda: distribution_case(True),
        "trimmed": trimmed_match_cases,
        "norm_ppf": norm_ppf_case,
    }
    for name, fn in steps.items():
        if only is None or name in only:
            print(name)
            fn()
    if args.float32:
        import jax

        jax.config.update("jax_enable_x64", False)
        print("float32")
        example_cases(False, suffix="_f32")


if __name__ == "__main__":
    main()
