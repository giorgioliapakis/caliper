"""Oracle: the Rust geo engine (`_caliper_engine.geo_*`) against meridian-geox
1.0.1 and matched_markets.

Fixtures come from `python -m oracles.geo.generate_fixtures` (float64 JAX).
meridian-geox draws its candidates and placebos with JAX's random generator,
which Caliper doesn't reproduce bit for bit (DECISIONS D91). So the tight
oracles feed the reference's own random draws (candidates, placebos, Sobol
scramble bits, k-means starting means) into the deterministic stages and
require the same numbers and the same ranking; a separate distribution check
covers Caliper's own candidate generation.

Every comparison's worst error is written to
`data/cache/oracles/geo/worst_errors.json` for PROGRESS.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import _caliper_engine as engine
from oracles.geo.arrays import digest, load_npz
from oracles.geo.generate_fixtures import candidate_stats
from oracles.harness import FIXTURES, assert_matches, load_reference

GEO = FIXTURES / "geo"
WORST = Path(__file__).resolve().parents[1] / "data" / "cache" / "oracles" / "geo"
_worst: dict[str, dict[str, float]] = defaultdict(lambda: {"max_abs": 0.0, "max_rel": 0.0, "n": 0})


@pytest.fixture(scope="module", autouse=True)
def _record_worst():
    yield
    WORST.mkdir(parents=True, exist_ok=True)
    (WORST / "worst_errors.json").write_text(json.dumps(dict(_worst), indent=1, sort_keys=True))
    (WORST / "candidate_distribution.json").write_text(
        json.dumps(_DIST_LOG, indent=1, sort_keys=True)
    )


def check(oracle: str, actual: Any, expected: Any) -> None:
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(
        [np.ravel(e) for e in expected] if isinstance(expected, list) else expected, dtype=float
    )
    # Fixture scalars are stored as 1-element arrays.
    assert actual.size == expected.size, f"{oracle}: size {actual.shape} vs {expected.shape}"
    c = assert_matches(oracle, actual, expected.reshape(actual.shape))
    w = _worst[oracle]
    w["max_abs"] = max(w["max_abs"], c.max_abs_err)
    w["max_rel"] = max(w["max_rel"], c.max_rel_err)
    # Relative error where it means something (|reference| > 1e-6).
    e = expected.reshape(actual.shape)
    big = np.isfinite(e) & np.isfinite(actual) & (np.abs(e) > 1e-6)
    if big.any():
        rel = float(np.max(np.abs(actual[big] - e[big]) / np.abs(e[big])))
        w["max_rel_away_from_zero"] = max(w.get("max_rel_away_from_zero", 0.0), rel)
    w["n"] += c.n


def fixture(case: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    meta = load_reference("geo", case)
    arrays = load_npz(GEO / meta["inputs"]["arrays"])
    assert digest(arrays) == meta["inputs"]["arrays_sha256"], f"{case}: arrays changed"
    return meta, arrays


def f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64))


def u32(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a).astype(np.uint32))


def cases_with(prefix: str) -> list[str]:
    return sorted(p.stem for p in GEO.glob(f"{prefix}*.json") if not p.stem.endswith("_f32"))


# ---------------------------------------------------------------------------
# Unit cases (tbr_test / util_test inputs).

UNITS_META, UNITS = fixture("units")
UNIT_CASES = {c["name"]: c for c in UNITS_META["inputs"]["cases"]}


def _in(name: str, key: str) -> np.ndarray:
    return UNITS[f"{name}__in__{key}"]


def _out(name: str, key: str) -> np.ndarray:
    return UNITS[f"{name}__out__{key}"]


ESTIMATE_FIELDS = ("point_estimate", "lower_bound", "upper_bound", "standard_deviation", "p_value")


@pytest.mark.parametrize("name", sorted(UNIT_CASES))
def test_unit(name: str) -> None:
    case = UNIT_CASES[name]
    kind, p = case["kind"], case["params"]
    if kind == "fit":
        a, b = engine.geo_fit_line(list(f64(_in(name, "x"))), list(f64(_in(name, "y"))))
        check("geo_units", [a, b], [_out(name, "intercept"), _out(name, "slope")])
    elif kind == "r2":
        cells = [int(c) for c in _in(name, "cells")]
        r2 = engine.geo_r2(
            f64(_in(name, "pre")), f64(_in(name, "val")), u32(_in(name, "masks")), cells
        )
        check("geo_units", r2, _out(name, "r2"))
    elif kind == "mde":
        cells = [int(c) for c in _in(name, "cells")]
        r = engine.geo_mde(
            f64(_in(name, "pre")),
            f64(_in(name, "val")),
            u32(_in(name, "masks")),
            p["z_score_sum"],
            cells,
            p["test_type"],
        )
        for k in ("mde_abs", "mde_pct", "p_value", "observed", "counterfactual"):
            check("geo_units", r[k], _out(name, k).reshape(r[k].shape))
    elif kind == "pvalue":
        v = engine.geo_p_value(
            p["estimate"], p["rmse"], list(f64(_in(name, "t_placebo"))), p["test_type"]
        )
        check("geo_units", v, _out(name, "p"))
    elif kind == "cis":
        lo, hi = engine.geo_cis(
            p["estimate"], p["rmse"], list(f64(_in(name, "t_placebo"))), p["alpha"], p["test_type"]
        )
        check("geo_units", [lo, hi], [_out(name, "lower"), _out(name, "upper")])
    elif kind == "percent_lift":
        e = engine.geo_percent_lift(
            p["y_test"],
            p["y_pred"],
            p["log_rmse"],
            list(f64(_in(name, "y_test_placebos"))),
            list(f64(_in(name, "y_pred_placebos"))),
            list(f64(_in(name, "placebo_log_rmses"))),
            p["alpha"],
            p["experiment_type"],
            p["test_type"],
        )
        check(
            "geo_units", [e[k] for k in ESTIMATE_FIELDS], [_out(name, k) for k in ESTIMATE_FIELDS]
        )
    elif kind == "analyze":
        conv = f64(_in(name, "conversions"))
        n_pre = p["n_pre"]
        spend = f64(_in(name, "spend")) if f"{name}__in__spend" in UNITS else None
        r = engine.geo_tbr_analyze(
            conv[:n_pre],
            p["n_val"],
            conv[n_pre:],
            u32(_in(name, "mask")),
            u32(_in(name, "placebos")),
            p["alpha"],
            p["experiment_type"],
            p["test_type"],
            p["cell"],
            None if spend is None else spend[:n_pre],
            None if spend is None else spend[n_pre:],
        )
        _check_analysis(
            "geo_units", r, lambda k: _out(name, k), lambda k: f"{name}__out__{k}" in UNITS
        )
    else:
        raise AssertionError(kind)


def _check_analysis(oracle: str, r: dict[str, Any], get, has) -> None:
    for est in ("lift", "percent_lift", "icpd"):
        if has(f"{est}__point_estimate"):
            assert r[est] is not None, est
            check(
                oracle,
                [r[est][k] for k in ESTIMATE_FIELDS],
                [float(np.ravel(get(f"{est}__{k}"))[0]) for k in ESTIMATE_FIELDS],
            )
        elif est == "icpd":
            assert r["icpd"] is None
    for k in (
        "cumulative_lift",
        "counterfactual",
        "pointwise",
        "cumulative_icpd",
        "counterfactual_spend",
    ):
        if has(k):
            check(oracle, r[k], get(k).reshape(np.shape(r[k])))


# ---------------------------------------------------------------------------
# Design: the reference's candidates through Caliper's scoring.


def _design_inputs(arrays: dict[str, np.ndarray], meta: dict[str, Any]):
    conv = f64(arrays["conversions"])
    cells = meta["inputs"]["cells"]
    spend = []
    for i, _ in enumerate(cells):
        key = "spend" if len(cells) == 1 else f"spend_cell_{i + 1}"
        spend.append(f64(arrays[key]) if key in arrays else None)
    return conv, spend, list(meta["inputs"]["forced_control"]), json.dumps(meta["inputs"]["config"])


def _service_request(meta: dict[str, Any], channels: list[str | None]):
    from caliper.contracts.geo import GeoCell, GeoDesignRequest

    cfg = meta["inputs"]["config"]
    cells = [
        GeoCell(
            experiment_type=c["experiment_type"],
            channel_ids=[ch] if ch else [],
            cost_per_incremental_conversion=c["cost_per_incremental_conversion"]
            or (1.0 if c["experiment_type"] == "holdback" else None),
        )
        for c, ch in zip(cfg["cells"], channels, strict=True)
    ]
    return GeoDesignRequest(
        kpi="conversions",
        cells=cells,
        experiment_duration_days=cfg["experiment_duration"],
        excluded_geos=meta["inputs"]["request_excluded_geos"],
        included_control_geos=meta["inputs"]["request_included_control_geos"],
    )


@pytest.mark.parametrize("case", cases_with("design_"))
def test_data_preparation(case: str) -> None:
    """The service's data preparation (exclusions, meridian-geox's quality
    checks, pivoting) on the reference's raw input gives the reference's
    excluded geos, outlier dates and geos, and the panels the Rust engine
    is then handed (which the other design tests start from)."""
    from caliper.geo.data import GeoPanel, cell_spend_column
    from caliper.geo.engines import _prepare_design_frame
    from oracles.geo.data import design_frame

    meta, a = fixture(case)
    raw = design_frame(case).rename(columns={"location": "geo"})
    n_cells = len(meta["inputs"]["cells"])
    cols = ["spend"] if n_cells == 1 else [f"spend_cell_{i + 1}" for i in range(n_cells)]
    channels = [c if c in raw.columns else None for c in cols]
    request = _service_request(meta, channels)
    df, quality = _prepare_design_frame(raw, request)
    assert quality.excluded_geos == meta["inputs"]["excluded_geos"]
    assert [str(d) for d in quality.outlier_dates] == meta["inputs"]["outlier_dates"]
    assert quality.outlier_geos == meta["inputs"]["outlier_geos"]
    spend_cols = [cell_spend_column(c) for c in request.cells]
    panel = GeoPanel.from_frame(df, "conversions", [c for c in spend_cols if c])
    assert panel.geos == meta["inputs"]["geos"]
    check("geo_design", panel.kpi, a["conversions"])
    for col, key in zip(spend_cols, cols, strict=True):
        if col is not None:
            check("geo_design", panel.spend[col], a[key])


@pytest.mark.parametrize("case", cases_with("design_"))
def test_design_stages(case: str) -> None:
    meta, a = fixture(case)
    conv, spend, forced, cfg_json = _design_inputs(a, meta)
    cfg = meta["inputs"]["config"]
    d = cfg["experiment_duration"]
    cells = list(range(1, len(cfg["cells"]) + 1))
    cand = u32(a["candidates"])
    # R² screen on T0 -> T1.
    r2 = engine.geo_r2(conv[: -2 * d], conv[-2 * d : -d], cand, cells)
    check("geo_design", r2, a["r2"])
    # MDE of the reference's top candidates, T0 + T1 -> T2.
    z = meta["outputs"]["z_score_sum"]
    m = engine.geo_mde(conv[:-d], conv[-d:], u32(a["top_candidates"]), z, cells, cfg["test_type"])
    check("geo_design", m["mde_pct"], a["mde_pct"])
    check("geo_design", m["mde_abs"], a["mde_abs"])
    check("geo_design", m["p_value"], a["mde_p_value"])
    check("geo_design", m["observed"], a["mde_observed"].reshape(m["observed"].shape))
    check(
        "geo_design",
        m["counterfactual"],
        a["mde_counterfactual"].reshape(m["counterfactual"].shape),
    )


@pytest.mark.parametrize("case", cases_with("design_"))
def test_design_ranking(case: str) -> None:
    """Same candidate set -> same designs, same order, same MDE and budgets."""
    meta, a = fixture(case)
    conv, spend, forced, cfg_json = _design_inputs(a, meta)
    r = engine.geo_score_candidates(conv, spend, forced, cfg_json, u32(a["candidates"]))
    assert r["masks"].shape[0] == meta["outputs"]["n_designs"]
    np.testing.assert_array_equal(r["masks"], a["ranked__masks"])
    for k in ("mde", "mde_abs", "budget", "design_implied_cpic", "r2", "treatment_conversions_pct"):
        check("geo_design", r[k], a[f"ranked__{k}"])
    check("geo_design", r["p_value_aa"], a["ranked__p_value"])
    np.testing.assert_array_equal(r["treatment_geo_count"], a["ranked__treatment_geo_count"])


@pytest.mark.parametrize("case", [c for c in cases_with("design_") if "random" not in c])
def test_clustering(case: str) -> None:
    meta, a = fixture(case)
    d = meta["inputs"]["config"]["experiment_duration"]
    train = f64(a["conversions"])[: -2 * d]
    feats = engine.geo_cluster_features(train)
    check("geo_pieces", feats, a["features"])
    std = engine.geo_standardize(f64(a["features"]))
    check("geo_pieces", std, a["standardized"])
    means, labels = engine.geo_kmeans_optimize(
        f64(a["standardized"]),
        f64(a["kmeans_init"]),
        meta["inputs"]["config"]["k_means_iterations"],
    )
    check("geo_pieces", means, a["kmeans_means"])
    np.testing.assert_array_equal(labels, a["kmeans_labels"])
    np.testing.assert_array_equal(labels, a["geo_strata"])


# ---------------------------------------------------------------------------
# Readout: the reference's placebos through Caliper's TBR.


def _analysis_config(meta: dict[str, Any], **extra: Any) -> str:
    inp = meta["inputs"]
    cells = inp["cells"]
    cfg = {
        "experiment_duration": inp["n_val"],
        "cells": [c["experiment_type"] for c in cells],
        "assignment": "stratified_sampling",
        "alpha": cells[0]["alpha"],
        "test_type": cells[0]["test_type"],
        "seed": 42,
        "n_placebo_candidates": inp["n_placebo_candidates"],
        "n_top_placebos": inp["n_top_placebos"],
        "min_placebo_r2": inp["min_placebo_r2"],
        "min_placebo_count_warning": 100,
        "min_placebo_count_error": 10,
        "max_conversions_percent": 0.3,
        "max_candidate_generation_retries": 10,
        "slope_tolerance": 0.2,
    }
    cfg.update(extra)
    return json.dumps(cfg)


@pytest.mark.parametrize("case", cases_with("readout_"))
def test_readout(case: str) -> None:
    meta, a = fixture(case)
    cells = meta["inputs"]["cells"]
    spend = [
        (f64(a[f"{c['cell']}__pretest_spend"]), f64(a[f"{c['cell']}__test_spend"]))
        if c["has_spend"]
        else None
        for c in cells
    ]
    out = engine.geo_readout(
        f64(a["pretest"]),
        f64(a["test"]),
        spend,
        u32(a["treatment_mask"]),
        u32(a["placebos"]),
        _analysis_config(meta),
    )
    assert len(out) == len(cells)
    for c, r in zip(cells, out, strict=True):
        name = c["cell"]
        _check_analysis(
            "geo_readout", r, lambda k, n=name: a[f"{n}__{k}"], lambda k, n=name: f"{n}__{k}" in a
        )


@pytest.mark.parametrize("case", cases_with("readout_"))
def test_placebo_selection(case: str) -> None:
    """Same placebo candidates -> same R², same 500 kept, same order."""
    meta, a = fixture(case)
    cells = list(range(1, len(meta["inputs"]["cells"]) + 1))
    raw = u32(a["placebo_raw"])
    r2 = engine.geo_r2(
        f64(a["placebo_selection_train"]), f64(a["placebo_selection_eval"]), raw, cells
    )
    check("geo_placebos", r2, a["placebo_r2"])
    mask = u32(a["treatment_mask"])
    keep = [int(i) for i in np.flatnonzero(mask == 0)]
    sel = engine.geo_select_placebos(
        f64(a["placebo_selection_train"]),
        f64(a["placebo_selection_eval"]),
        raw,
        mask,
        keep,
        _analysis_config(meta),
    )
    np.testing.assert_array_equal(sel["masks"], a["placebos"])
    # The kept placebos' R² against the reference's R² of those candidates.
    first = {}
    for i, row in enumerate(np.asarray(a["placebo_raw"])):
        first.setdefault(row.tobytes(), i)
    raw_dtype = a["placebo_raw"].dtype
    # Raw candidates cover the non-treatment geos only.
    rows = [first[np.asarray(m[keep], dtype=raw_dtype).tobytes()] for m in a["placebos"]]
    ref = np.asarray(a["placebo_r2"])[rows]
    got = np.asarray(sel["r2"])
    check("geo_placebos", got, ref.min(axis=1) if got.ndim == 1 else ref)


# ---------------------------------------------------------------------------
# Pieces: Sobol, stratified masks, slope filter, outlier dates.


def test_norm_ppf_matches_scipy_bit_for_bit() -> None:
    """Cephes ndtri as scipy runs it (DECISIONS D93), on 18,100 points.

    Bit for bit on the fixture's platform (macOS arm64). The tail branch calls
    the platform's `log`, as scipy does, so on other platforms (glibc x86-64
    in CI) a handful of points differ by one unit in the last place.
    """
    import platform

    meta, a = fixture("norm_ppf")
    got = np.array([engine.geo_norm_ppf(float(p)) for p in a["p"]])
    ref = a["ppf"]
    same_platform = platform.system() == "Darwin" and (
        platform.machine() == meta["reference"]["machine"]
    )
    if same_platform:
        np.testing.assert_array_equal(got, ref)
        return
    finite = np.isfinite(ref)
    np.testing.assert_array_equal(got[~finite], ref[~finite])
    ulps = np.abs(got[finite] - ref[finite]) / np.spacing(np.abs(ref[finite]))
    assert ulps.max() <= 1.0, f"worst {ulps.max():.0f} ulp"
    assert (ulps > 0).mean() < 0.001, f"{(ulps > 0).sum()} points off by an ulp"


def test_sobol() -> None:
    meta, a = fixture("sobol")
    for s in meta["inputs"]["seeds"]:
        r = engine.geo_sobol(
            meta["inputs"]["n"],
            list(a[f"s{s}__shift_bits"].astype(int)),
            list(a[f"s{s}__ltm"].astype(int).ravel()),
        )
        np.testing.assert_array_equal(np.asarray(r["sv"], dtype=np.uint64), a[f"s{s}__sv"])
        assert int(r["shift"]) == int(a[f"s{s}__shift"][0])
        check("geo_pieces", r["points"], a[f"s{s}__points"])


def test_stratified_masks() -> None:
    _, a = fixture("pieces")
    counts = [int(c) for c in a["counts"]]
    strata = u32(a["strata"])
    conv = f64(a["train"]).sum(axis=0)
    n = len(strata)
    maxc = float(a["max_conversions"][0])
    for i, off in enumerate(a["offsets"]):
        seq = engine.geo_stratum_sequence(int(off), counts, f64(a["sobol"]), n)
        np.testing.assert_array_equal(seq, a["stratum_seqs"][i])
        perm = [int(g) for g in a["perms"][i]]
        r1 = engine.geo_stratified_mask(u32(seq), perm, strata, conv, maxc, 1)
        np.testing.assert_array_equal(r1["geos"], a["geo_sequences"][i])
        np.testing.assert_array_equal(r1["mask"], a["masks_1cell"][i])
        r2 = engine.geo_stratified_mask(u32(seq), perm, strata, conv, maxc / 2, 2)
        np.testing.assert_array_equal(r2["mask"], a["masks_2cell"][i])


def test_slope_filter() -> None:
    _, a = fixture("pieces")
    masks = u32(a["slope_masks"])
    conv = f64(a["slope_conversions"])
    for cell in ("cell_1", "cell_2"):
        for tol in (0.1, 0.2, 0.5):
            ok = engine.geo_slope_similarity(
                masks, conv, f64(a[f"slope_spend_{cell}"]), tol, int(cell[-1])
            )
            np.testing.assert_array_equal(ok.astype(int), a[f"slope_ok_{cell}_{tol}"])


def test_outlier_dates() -> None:
    _, a = fixture("pieces")
    for prefix, t in (("outlier", f64(a["outlier_t"])), ("outlier_smooth", None)):
        y = f64(a[f"{prefix}_y"])
        t = np.arange(len(y), dtype=float) if t is None else t
        gaps, cutoff = engine.geo_outlier_gaps(y, t)
        check("geo_pieces", gaps, a[f"{prefix}_gaps"])
        check("geo_pieces", cutoff, a[f"{prefix}_cutoff"][0])


# ---------------------------------------------------------------------------
# Classic TBR vs matched_markets.


def test_classic_tbr() -> None:
    meta, a = fixture("classic_tbr_salesandcost")
    for c in meta["inputs"]["cases"]:
        n = c["name"]
        r = engine.geo_classic_tbr(
            f64(a[f"{n}__pre_treatment"]),
            f64(a[f"{n}__pre_control"]),
            f64(a[f"{n}__test_treatment"]),
            f64(a[f"{n}__test_control"]),
            c["level"],
            c["tails"],
            c["threshold"],
        )
        check("geo_classic_tbr", [r["intercept"], r["slope"]], a[f"{n}__params"])
        # Every case is non-degenerate (scale > 0), so nothing compares
        # NaN with NaN. The zero-scale divergence (D94) has a Rust unit test.
        assert np.all(a[f"{n}__scale"] > 0), n
        for col in ("estimate", "precision", "lower", "upper", "scale", "probability"):
            assert not np.any(np.isnan(a[f"{n}__{col}"])), (n, col)  # inf: one-sided
            check("geo_classic_tbr", r[col], a[f"{n}__{col}"])
    names = {c["name"] for c in meta["inputs"]["cases"]}
    # The constant-control cases exercise statsmodels' pseudo-inverse branch.
    assert {n for n in names if n.startswith("snc_constctrl")}
    for n in (n for n in names if n.startswith("snc_constctrl")):
        c = a[f"{n}__pre_control"][0]
        my = a[f"{n}__pre_treatment"].mean()
        check("geo_classic_tbr", a[f"{n}__params"], [my / (1 + c * c), c * my / (1 + c * c)])


# ---------------------------------------------------------------------------
# Caliper's own candidate generation: same distribution as the reference's.

Z_MAX = 4.0
DIST_SEEDS = list(range(1000, 1008))


def _our_runs(case: str) -> list[dict[str, float]]:
    meta, a = fixture(case)
    conv, spend, forced, _ = _design_inputs(a, meta)
    cfg = dict(meta["inputs"]["config"])
    d = cfg["experiment_duration"]
    cells = list(range(1, len(cfg["cells"]) + 1))
    train = conv[: -2 * d]
    runs = []
    for seed in DIST_SEEDS:
        cfg["seed"] = seed
        cj = json.dumps(cfg)
        masks, _ = engine.geo_generate_candidates(conv, spend, forced, cj)
        r2 = np.min(engine.geo_r2(train, conv[-2 * d : -d], masks, cells), axis=1)
        st = candidate_stats(np.asarray(masks), r2, train, len(cells))
        st["best_max_mde"] = float(engine.geo_run_design(conv, spend, forced, cj)["max_mde"][0])
        runs.append(st)
    return runs


DIST_REF = load_reference("geo", "candidate_distribution")


@pytest.mark.parametrize("case", sorted(DIST_REF["outputs"]))
def test_generated_candidates_distribution(case: str) -> None:
    """Caliper's RNG differs from JAX's, so compare what the candidates look
    like over 8 seeds each: treated-geo counts and conversion share per cell,
    the upper R² quantiles that drive the screen, and the best design's MDE.
    Seed means must agree within the oracle's rtol AND a two-sample z-test on
    the seed means must give |z| <= 4 (as for siMMMulator)."""
    ref_runs = DIST_REF["outputs"][case]
    ours = _our_runs(case)
    failures = []
    for key in ref_runs[0]:
        r = np.array([x[key] for x in ref_runs])
        o = np.array([x[key] for x in ours])
        se = np.sqrt(o.var(ddof=1) / len(o) + r.var(ddof=1) / len(r))
        if se == 0:
            # Constant on both sides (e.g. a fixed treated-geo count): no
            # spread to test against, so the values must be equal.
            z = 0.0 if o.mean() == r.mean() else math.inf
        else:
            z = abs(o.mean() - r.mean()) / se
        if z > Z_MAX:
            failures.append(f"{key}: ours {o.mean():.6g} ref {r.mean():.6g} z={z:.2f}")
        _DIST_LOG.setdefault(case, {})[key] = {"ours": o.mean(), "ref": r.mean(), "z": z}
    # The best design's MDE is the noisiest statistic (a minimum over
    # candidates); the shape of the candidate set is held tighter.
    for oracle, keys in (
        ("geo_candidates_distribution", ["best_max_mde"]),
        ("geo_candidates_shape", [k for k in ref_runs[0] if k != "best_max_mde"]),
    ):
        check(
            oracle,
            [np.mean([x[k] for x in ours]) for k in keys],
            [np.mean([x[k] for x in ref_runs]) for k in keys],
        )
    assert not failures, failures


_DIST_LOG: dict[str, dict[str, dict[str, float]]] = {}


# ---------------------------------------------------------------------------
# Trimmed match (port 7) vs google/trimmed_match 0be8552.

TM_META, TM = fixture("trimmed_match")


@pytest.mark.parametrize("case", TM_META["inputs"]["cases"], ids=lambda c: c["name"])
def test_trimmed_match_estimator(case: dict) -> None:
    n = case["name"]
    r = engine.geo_trimmed_match(
        list(TM[f"{n}__dr"]),
        list(TM[f"{n}__ds"]),
        case["max_trim_rate"],
        case["confidence"],
        case["trim_rate"],
    )
    check(
        "geo_trimmed_match",
        [
            r["estimate"],
            r["std_error"],
            r["trim_rate"],
            r["conf_interval_low"],
            r["conf_interval_up"],
        ],
        TM[f"{n}__scalars"],
    )
    check("geo_trimmed_match", r["epsilons"], TM[f"{n}__epsilons"])
    assert sorted(r["trimmed_pairs"]) == TM[f"{n}__trimmed"].tolist()
    cands = np.column_stack(
        [r["candidate_trim_rate"], r["candidate_iroas"], r["candidate_std_error"]]
    )
    check("geo_trimmed_match", cands, TM[f"{n}__candidates"])


@pytest.mark.parametrize("key", ["post", "post_cooldown"])
def test_trimmed_match_post_analysis(key: str) -> None:
    """The package's example experiment, read out as its post-analysis does."""
    t, c = TM[f"{key}__treatment_response"], TM[f"{key}__control_response"]
    tc, cc = TM[f"{key}__treatment_cost"], TM[f"{key}__control_cost"]
    r = engine.geo_trimmed_match(list(t - c), list(tc - cc))
    inc_cost = float(tc.sum() - cc.sum())
    est, lo, hi = engine.geo_trimmed_match_incremental_response(
        r["estimate"], r["conf_interval_low"], r["conf_interval_up"], inc_cost
    )
    check(
        "geo_trimmed_match",
        [
            r["estimate"],
            r["conf_interval_low"],
            r["conf_interval_up"],
            r["trim_rate"],
            inc_cost,
            est,
            lo,
            hi,
        ],
        TM[f"{key}__results"],
    )
    pairs = TM[f"{key}__pair"]
    assert sorted(int(pairs[i]) for i in r["trimmed_pairs"]) == TM[f"{key}__trimmed_pairs"].tolist()


@pytest.mark.parametrize("key", ["pairs", "pairs_odd"])
def test_trimmed_match_pairs(key: str) -> None:
    """Even and odd geo counts (odd: the largest-response geo is left out)."""
    geos = TM[f"{key}__geos"].astype(int)
    out = engine.geo_pair_geos(
        np.vstack([TM[f"{key}__train_response"], TM[f"{key}__train_cost"]]),
        [1.0, 0.01],
        list(TM[f"{key}__total_response"]),
        list(range(len(geos))),
    )
    np.testing.assert_array_equal(out["pair"], TM[f"{key}__pair"])
    np.testing.assert_array_equal(geos[out["geo1"]], TM[f"{key}__geo1"])
    np.testing.assert_array_equal(geos[out["geo2"]], TM[f"{key}__geo2"])
    check("geo_trimmed_match", out["distance"], TM[f"{key}__distance"])
    if key == "pairs_odd":
        assert len(geos) % 2 == 1 and 2 * len(out["pair"]) == len(geos) - 1


@pytest.mark.parametrize("case", TM_META["inputs"]["errors"], ids=lambda c: c["name"])
def test_trimmed_match_refuses_what_the_reference_refuses(case: dict) -> None:
    with pytest.raises(ValueError) as e:
        engine.geo_trimmed_match(
            case["dr"], case["ds"], case["max_trim_rate"], case["confidence"], case["trim_rate"]
        )
    # Same message as the reference (its CHECK prefix aside).
    assert str(e.value).split(": ", 1)[-1] in case["error"], (str(e.value), case["error"])


def test_trimmed_match_balance_tests() -> None:
    inp = TM_META["inputs"]
    for i in range(5):
        got = [
            engine.geo_binomial_sign_test(list(TM[f"sign_{i}__x"]), c)
            for c in inp["sign_confidences"]
        ]
        assert got == [bool(v) for v in TM[f"sign_{i}__out"]]
    got = np.array(
        [
            [engine.geo_binom_ppf_half(q, int(n)) for q in TM["binom_ppf__q"]]
            for n in TM["binom_ppf__n"]
        ]
    )
    np.testing.assert_array_equal(got, TM["binom_ppf__out"])
    for i in range(6):
        v, a = list(TM[f"repr_{i}__values"]), [bool(x) for x in TM[f"repr_{i}__assignment"]]
        got = [
            engine.geo_representativeness_test(v, a, mr, int(mg), mf)
            for mr, mg, mf in inp["repr_params"]
        ]
        assert got == [bool(x) for x in TM[f"repr_{i}__out"]]
        got = [
            engine.geo_trimmed_match_aa_test(list(TM[f"aa_{i}__dr"]), list(TM[f"aa_{i}__ds"]), c)
            for c in inp["aa_confidences"]
        ]
        assert got == [bool(x) for x in TM[f"aa_{i}__out"]]
        # The statistics behind the booleans.
        cis = [
            engine.geo_trimmed_match(list(TM[f"aa_{i}__dr"]), list(TM[f"aa_{i}__ds"]), 0.25, c)
            for c in inp["aa_confidences"]
        ]
        check(
            "geo_trimmed_match",
            [[r["conf_interval_low"], r["conf_interval_up"]] for r in cis],
            TM[f"aa_{i}__ci"],
        )
    for i in range(5):
        x = TM[f"sign_{i}__x"]
        got = [
            [
                float(np.sum(x > 0)),
                float(np.sum(x < 0)),
                engine.geo_binom_ppf_half(0.5 + 0.5 * c, len(x)),
            ]
            for c in inp["sign_confidences"]
        ]
        np.testing.assert_array_equal(got, TM[f"sign_{i}__stats"])
