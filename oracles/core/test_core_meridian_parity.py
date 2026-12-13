"""Oracle (c): Caliper's core model against Google Meridian 2.1 reference fits.

The references were fitted on Modal (never locally) by
`oracles/core/modal_meridian_reference.py` and cached under
`oracles/fixtures/core/meridian_<dataset>.{json,npz}`. Three levels:

1. Preprocessing: Caliper's scaled KPI, media, controls, knot weights, baseline
   geo and KPI statistics equal Meridian's tensors (`core_meridian_preprocessing`).
2. Pointwise, at Meridian's own posterior draws: Caliper's joint log density
   equals Meridian's `log_prob` and Caliper's ROI, mROI and incremental outcome
   equal Meridian's `Analyzer` values draw by draw (`core_meridian_logp`,
   `core_meridian_quantities`).
3. Posterior: a Caliper fit (4 chains x 1000 warmup x 1000 draws) agrees with
   Meridian's (4 x (1000 adapt + 500 burn-in) x 1000) for ROI, mROI,
   incremental outcome and adstock decay per channel: the mean and sd differ
   by at most z = 4 combined Monte Carlo standard errors
   (`core_parity_mcse_z`), and a two-sample Kolmogorov-Smirnov test with
   ESS-based sample sizes doesn't reject at `core_parity_ks` (alpha).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from oracles.core.datasets import FIXTURES, calibration_datasets, parity_datasets
from oracles.harness import tolerance

engine = pytest.importorskip("_caliper_engine")

DATASETS = [
    d
    for d in parity_datasets() + calibration_datasets()
    if (FIXTURES / f"meridian_{d.name}.npz").exists()
]
QUANTITIES = ("roi", "mroi", "incremental_outcome", "alpha_m")
#: With experiment ROI priors and calibration periods (D201), roi_m is the ROI of the
#: calibration period's media, not the reported ROI, so it is compared too.
CALIBRATED_QUANTITIES = (*QUANTITIES, "roi_m")
FIT_SEED = 20261016

pytestmark = pytest.mark.skipif(not DATASETS, reason="no Meridian reference fixtures")


def _reference(name: str) -> tuple[dict, dict[str, np.ndarray]]:
    meta = json.loads((FIXTURES / f"meridian_{name}.json").read_text())["outputs"]
    with np.load(FIXTURES / f"meridian_{name}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b) / (1.0 + np.abs(b)))) if a.size else 0.0


def _caliper_x(prep: dict, ref: dict[str, np.ndarray]) -> np.ndarray:
    """Meridian's thinned draws as Caliper constrained vectors (layout order), (N, dim)."""
    g, m, c = prep["n_geos"], prep["n_channels"], prep["n_controls"]
    n = ref["draw_alpha_m"].shape[0] * ref["draw_alpha_m"].shape[1]

    def flat(key: str, width: int) -> np.ndarray:
        if width == 0:
            return np.zeros((n, 0))
        return ref[f"draw_{key}"].reshape(n, width)

    blocks = [
        flat("knot_values", prep["n_knots"]),
        flat("sigma", 1),
        flat("tau_g_excl_baseline", g - 1),
        flat("alpha_m", m),
        flat("ec_m", m),
        flat("eta_m", m),
        flat("beta_gm_dev", g * m),
        flat("roi_m", m),
    ]
    if c:
        blocks += [flat("gamma_c", c), flat("xi_c", c), flat("gamma_gc_dev", g * c)]
    x = np.concatenate(blocks, axis=1)
    assert x.shape[1] == prep["dim"]
    return x


def _setup(d):
    cfg = json.dumps(d.model)
    arrays = d.arrays()
    return cfg, arrays, engine.prepare(cfg, **arrays)


@pytest.mark.parametrize("d", DATASETS, ids=lambda d: d.name)
def test_preprocessing_matches_meridian(d) -> None:
    meta, ref = _reference(d.name)
    _, _, prep = _setup(d)
    assert meta["dtype"] == "float64" and meta["jax_x64"]
    assert prep["baseline_geo"] == meta["baseline_geo_idx"]
    errs = {
        "kpi_scaled": _rel(prep["kpi_scaled"], ref["kpi_scaled"]),
        "media_scaled": _rel(np.transpose(prep["media_scaled"], (0, 2, 1)), ref["media_scaled"]),
        "knot_weights": _rel(prep["knot_weights"], ref["knot_weights"]),
        "media_median": _rel(prep["media_median"], ref["media_population_scaled_median"]),
        "kpi_mean": _rel(prep["kpi_pop_mean"], meta["kpi_population_scaled_mean"]),
        "kpi_std": _rel(prep["kpi_pop_std"], meta["kpi_population_scaled_stdev"]),
        "total_outcome": _rel(prep["total_outcome"], ref["total_outcome"]),
    }
    if "prior_denominator" in ref:
        errs["roi_denominator"] = _rel(prep["roi_denominator"], ref["prior_denominator"])
    if prep["n_controls"]:
        errs["controls_scaled"] = _rel(
            np.transpose(prep["controls_scaled"], (0, 2, 1)), ref["controls_scaled"]
        )
    assert list(prep["knot_locations"]) == [int(k) for k in ref["knot_locations"]]
    print(f"{d.name}: " + ", ".join(f"{k}={v:.1e}" for k, v in errs.items()))
    tol = tolerance("core_meridian_preprocessing").rtol
    assert max(errs.values()) <= tol, errs


@pytest.mark.parametrize("d", DATASETS, ids=lambda d: d.name)
def test_logp_and_quantities_match_meridian_at_its_draws(d) -> None:
    meta, ref = _reference(d.name)
    assert "log_prob" in ref, meta.get("log_prob_error")
    cfg, arrays, prep = _setup(d)
    x = _caliper_x(prep, ref)
    thin = meta["sampler"]["n_keep"] // ref["draw_alpha_m"].shape[1]

    lp = engine.logp_constrained(cfg, x, **arrays)
    lp_err = _rel(lp, ref["log_prob"].reshape(-1))

    q = engine.quantities(cfg, x, **arrays)
    errs = {}
    for k in ("roi", "mroi", "incremental_outcome"):
        theirs = ref[k][:, ::thin].reshape(len(x), -1)
        errs[k] = _rel(q[k], theirs)
    errs["beta_gm"] = _rel(q["beta_gm"], ref["draw_beta_gm"].reshape(q["beta_gm"].shape))
    print(
        f"{d.name}: draws={len(x)} logp max rel err={lp_err:.1e}, "
        + ", ".join(f"{k}={v:.1e}" for k, v in errs.items())
    )
    assert lp_err <= tolerance("core_meridian_logp").rtol
    assert max(errs.values()) <= tolerance("core_meridian_quantities").rtol, errs


def _ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def _ks_critical(alpha: float, n1: float, n2: float) -> float:
    """Asymptotic two-sample KS critical value, c(alpha) * sqrt((n1 + n2) / (n1 n2))."""
    return math.sqrt(-math.log(alpha / 2) / 2) * math.sqrt((n1 + n2) / (n1 * n2))


_FITS: dict[tuple[str, str], dict] = {}

#: Sampling coordinates (D205): Meridian's own, and the volume-preserving linear
#: reparametrisation `caliper fit` samples in. The target distribution is the same,
#: so both must match Meridian's posterior.
COORDS = {
    "meridian_coords": {},
    "contrasts": {"geo_contrasts": True, "knot_contrasts": True},
}


def _caliper_fit(d, coords: str = "meridian_coords") -> dict:
    if (d.name, coords) not in _FITS:
        spec = {
            "model": {**d.model, **COORDS[coords]},
            "sampler": {"chains": 4, "warmup": 1000, "draws": 1000, "seed": FIT_SEED},
        }
        fit = engine.fit_mmm(json.dumps(spec), **d.arrays())
        names = list(fit["param_names"])
        idx = [names.index(f"alpha_m.{i + 1}") for i in range(d.shape[2])]
        fit["alpha_m"] = fit["params"][:, :, idx]
        idx = [names.index(f"roi_m.{i + 1}") for i in range(d.shape[2])]
        fit["roi_m"] = fit["params"][:, :, idx]
        _FITS[d.name, coords] = fit
    return _FITS[d.name, coords]


@pytest.mark.parametrize("coords", list(COORDS))
@pytest.mark.parametrize("d", DATASETS, ids=lambda d: d.name)
def test_posterior_matches_meridian(d, coords: str) -> None:
    _, ref = _reference(d.name)
    fit = _caliper_fit(d, coords)
    z_max = tolerance("core_parity_mcse_z").atol
    alpha = tolerance("core_parity_ks").atol
    rows, failures = [], []
    for k in CALIBRATED_QUANTITIES if d.roi_calibration_period is not None else QUANTITIES:
        ours, theirs = np.asarray(fit[k]), np.asarray(ref[k])
        for m in range(ours.shape[2]):
            a, b = ours[:, :, m], theirs[:, :, m]
            se_mean = math.hypot(engine.mcse_mean(a), engine.mcse_mean(b))
            se_sd = math.hypot(engine.mcse_sd(a), engine.mcse_sd(b))
            z_mean = abs(a.mean() - b.mean()) / se_mean
            z_sd = abs(a.std(ddof=1) - b.std(ddof=1)) / se_sd
            n1, n2 = engine.ess_bulk(a), engine.ess_bulk(b)
            ks = _ks_statistic(a.reshape(-1), b.reshape(-1))
            crit = _ks_critical(alpha, n1, n2)
            rows.append(
                f"  {k}[{m}] caliper {a.mean():.4g}±{a.std():.3g} meridian {b.mean():.4g}±"
                f"{b.std():.3g} z_mean={z_mean:.2f} z_sd={z_sd:.2f} KS={ks:.3f}/{crit:.3f}"
            )
            if z_mean > z_max or z_sd > z_max or ks > crit:
                failures.append(rows[-1])
    div = int(np.asarray(fit["diverging"]).sum())
    print(f"{d.name} ({coords}): caliper divergences={div}\n" + "\n".join(rows))
    assert not failures, "\n".join(failures)
