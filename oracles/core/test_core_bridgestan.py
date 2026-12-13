"""Oracle (b): Caliper's log density and gradient equal the Stan twin's (BridgeStan).

10,000 random unconstrained points per configuration, several data shapes and
model options. Both sides include every constant and the log-Jacobian
(`log_density(propto=False, jacobian=True)`), so values are compared directly,
not up to a constant. Tolerances: `core_bridgestan_logp`, `core_bridgestan_grad`.

Needs the `oracle` dependency group (bridgestan) and a C++ toolchain; the twin
is compiled once into oracles/core/.build/. Skipped when unavailable.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from oracles.core import stan_twin
from oracles.core.datasets import counts, synthetic
from oracles.harness import tolerance

pytestmark = pytest.mark.skipif(not stan_twin.available(), reason="bridgestan not installed")

engine = pytest.importorskip("_caliper_engine")

N_POINTS = 10_000


def _period(t: int, spans: list) -> list[list[bool]]:
    """(T, M) calibration mask: per channel a (start, end) span, a list of spans, or
    None for every period."""
    out = np.zeros((t, len(spans)), dtype=bool)
    for m, sp in enumerate(spans):
        if sp is None:
            out[:, m] = True
            continue
        for a, b in sp if isinstance(sp, list) else [sp]:
            out[a:b, m] = True
    return out.reshape(-1).tolist()


CASES = {
    "default_5x52x3": (
        synthetic("bs_default", geos=5, times=52, channels=3, controls=2, seed=1),
        {},
    ),
    "normal_effects_unique_sigma_knots_slopes": (
        synthetic("bs_normal", geos=4, times=40, channels=2, controls=0, seed=2),
        {
            "media_effects_dist": "normal",
            "unique_sigma_for_each_geo": True,
            "knots": 10,
            "max_lag": 2,
            "priors": {"slope_m": [1.6, 0.7]},
        },
    ),
    "rpk_holdout_long_lag_custom_priors": (
        synthetic("bs_rpk", geos=6, times=16, channels=4, controls=1, seed=3, rpk=True),
        {
            "max_lag": 20,
            "baseline_geo": 3,
            "knots": [0, 5, 15],
            "priors": {
                "roi_m": [
                    {"dist": "log_normal", "mu": 0.5, "sigma": 0.2},
                    {"dist": "log_normal", "mu": 0.0, "sigma": 0.5},
                    {"dist": "log_normal", "mu": 0.2, "sigma": 0.9},
                    {"dist": "log_normal", "mu": -0.4, "sigma": 0.3},
                ],
                "alpha_m": [{"dist": "uniform", "low": 0.0, "high": 0.6}],
                "ec_m": [
                    {"dist": "truncated_normal", "loc": 1.0, "scale": 0.5, "low": 0.2, "high": 5.0}
                ],
            },
        },
    ),
    # ROI calibration periods (Meridian's roi_calibration_period, (T, M)): channel 0
    # over weeks 10-17, channel 1 over two windows, channel 2 every week.
    "calibration_lognormal_6x52x3": (
        synthetic("bs_cal", geos=6, times=52, channels=3, controls=1, seed=6),
        {"knots": 13, "roi_calibration_period": _period(52, [(10, 18), [(3, 7), (30, 40)], None])},
    ),
    "calibration_normal_slopes_rpk": (
        synthetic("bs_cal_n", geos=4, times=30, channels=2, controls=0, seed=7, rpk=True),
        {
            "media_effects_dist": "normal",
            "max_lag": 3,
            "priors": {"slope_m": [1.5, 0.8]},
            "roi_calibration_period": _period(30, [(5, 12), (20, 26)]),
        },
    ),
    # Count KPIs (D204): Poisson, and negative binomial with a dispersion per geo,
    # identity link (mean = population * (KPI mean + std * predictor)). The NB data
    # are overdispersed: on Poisson data the dispersion's posterior sits near 0
    # (phi ~ 1e7), where Stan's neg_binomial_2 gradient loses ~1e-8 relative
    # while Caliper's matches the 40-digit reference (engine/core special.rs tests
    # that regime).
    "poisson_5x52x3": (
        counts(synthetic("bs_pois", geos=5, times=52, channels=3, controls=1, seed=8), 2e5),
        {"likelihood": "poisson", "knots": 13},
    ),
    "negative_binomial_unique_4x40x2": (
        counts(
            synthetic("bs_nb", geos=4, times=40, channels=2, controls=0, seed=9),
            1e5,
            dispersion=0.05,
        ),
        {
            "likelihood": "negative_binomial",
            "unique_sigma_for_each_geo": True,
            "media_effects_dist": "normal",
            "max_lag": 3,
            "priors": {"dispersion": {"dist": "half_normal", "scale": 0.5}},
        },
    ),
    "typical_10x104x8": (
        synthetic("bs_typical", geos=10, times=104, channels=8, controls=3, seed=4),
        {},
    ),
}


def _holdout(name: str, kpi: np.ndarray) -> np.ndarray | None:
    if not name.startswith("rpk_holdout"):
        return None
    h = np.zeros_like(kpi)
    h[:, -3:] = 1.0
    h[0, 2] = 1.0
    return h


def _check_same_layout(model, names: list[str]) -> None:
    """Both vectors put the same parameter at the same position.

    BridgeStan lists `param_unc_names` in Stan's output (column-major) order,
    but its unconstrained vector is read row-major, like Caliper's. So check
    positions through `param_constrain`: real blocks map to themselves and
    positive blocks to exp.
    """
    names = [n + ".1" if n in ("sigma", "dispersion") else n for n in names]
    probe = 0.001 * (1 + np.arange(len(names)))
    constrained = dict(zip(model.param_names(), model.param_constrain(probe), strict=True))
    assert set(constrained) == set(names)
    real = ("knot_values", "tau_g_excl_baseline", "beta_gm_dev", "gamma_c.", "gamma_gc_dev")
    positive = ("sigma", "dispersion", "eta_m", "roi_m", "xi_c")
    for i, n in enumerate(names):
        if n.startswith(real):
            assert constrained[n] == pytest.approx(probe[i], abs=1e-15), n
        elif n.startswith(positive):
            assert constrained[n] == pytest.approx(np.exp(probe[i]), rel=1e-14), n


def _setup(case: str):
    data, config = CASES[case]
    cfg = json.dumps(config)
    arrays = data.arrays()
    hold = _holdout(case, data.kpi)
    prep = engine.prepare(cfg, **arrays, holdout=hold)
    model = stan_twin.stan_model(prep, config)
    assert model.param_unc_num() == prep["dim"]
    _check_same_layout(model, list(prep["param_names"]))
    return cfg, arrays, hold, prep, model


def _in_support(cfg, arrays, hold, theta, rng) -> np.ndarray:
    """Count likelihoods with the identity link have a bounded support (every
    expected count positive), and the density and its gradient are only defined
    inside it: replace each point outside by a fresh draw from the same box until
    all are inside (rejection, so still uniform on the support within the box)."""
    theta = theta.copy()
    width = np.where(np.arange(len(theta)) % 10 == 0, 4.0, 2.0)
    for _ in range(10_000):
        lp, _ = engine.logp_grad(cfg, theta, **arrays, holdout=hold)
        bad = ~np.isfinite(lp)
        if not bad.any():
            return theta
        theta[bad] = rng.uniform(-1.0, 1.0, (bad.sum(), theta.shape[1])) * width[bad, None]
    raise AssertionError("could not draw points inside the support")


def _stan(model, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lp = np.empty(len(theta))
    grad = np.empty_like(theta)
    for i, t in enumerate(theta):
        lp[i], grad[i] = model.log_density_gradient(t, propto=False, jacobian=True)
    return lp, grad


@pytest.mark.parametrize("case", list(CASES))
def test_logp_and_gradient_match_bridgestan_at_random_points(case: str) -> None:
    """10k uniform points on the unconstrained scale (10% of them in [-4, 4]).

    Far from the posterior, log densities reach -1e8 and gradient components
    are sums of huge, cancelling terms, so the gradient is compared relative
    to its own scale (max-norm): max_j |a_j - b_j| / (1 + max_j |b_j|).
    """
    cfg, arrays, hold, prep, model = _setup(case)
    dim = prep["dim"]
    rng = np.random.default_rng(sum(map(ord, case)))
    theta = rng.uniform(-2.0, 2.0, (N_POINTS, dim))
    theta[::10] = rng.uniform(-4.0, 4.0, (N_POINTS // 10, dim))
    if json.loads(cfg).get("likelihood", "normal") != "normal":
        theta = _in_support(cfg, arrays, hold, theta, rng)
    lp, grad = engine.logp_grad(cfg, theta, **arrays, holdout=hold)
    lp_s, grad_s = _stan(model, theta)

    finite = np.isfinite(lp_s)
    assert finite.mean() > 0.99
    assert np.array_equal(np.isfinite(lp), finite)
    lp_err = np.abs(lp - lp_s)[finite] / (1.0 + np.abs(lp_s[finite]))
    g_err = np.abs(grad - grad_s)[finite].max(1) / (1.0 + np.abs(grad_s[finite]).max(1))
    comp = (np.abs(grad - grad_s) / (1.0 + np.abs(grad_s)))[finite].max()
    print(
        f"{case}: dim={dim} points={finite.sum()} logp max rel err={lp_err.max():.2e} "
        f"grad max norm-rel err={g_err.max():.2e} (max per-component {comp:.2e})"
    )
    assert lp_err.max() <= tolerance("core_bridgestan_logp").rtol
    assert g_err.max() <= tolerance("core_bridgestan_grad").rtol


MAX_ADJUDICATED = 25


@pytest.mark.parametrize("case", list(CASES))
def test_gradient_matches_bridgestan_componentwise_at_posterior_draws(case: str) -> None:
    """Per-component agreement where the sampler actually goes: 4,000 draws
    from a short Caliper fit, |a_j - b_j| / (1 + |b_j|) for every component.

    A component can be a small sum of large cancelling terms, so float64
    rounding in either implementation can exceed the tolerance relative to
    the component. Any component outside it is settled by a 40-digit mpmath
    implementation of the same density (oracles/core/mp_reference.py):
    Caliper must then be within the tolerance of that exact value. At most
    MAX_ADJUDICATED components may need this. Every component of the last
    draw is also checked against the 40-digit reference.
    """
    from oracles.core.mp_reference import MPDensity

    cfg, arrays, hold, prep, model = _setup(case)
    spec = json.dumps(
        {
            "model": json.loads(cfg),
            "sampler": {
                "chains": 4,
                "warmup": 300,
                "draws": 1000,
                "seed": 5,
                "keep_unconstrained": True,
            },
        }
    )
    fit = engine.fit_mmm(spec, **arrays, holdout=hold)
    theta = fit["unconstrained"].reshape(-1, prep["dim"])
    lp, grad = engine.logp_grad(cfg, theta, **arrays, holdout=hold)
    lp_s, grad_s = _stan(model, theta)
    tol = tolerance("core_bridgestan_grad").rtol
    lp_err = np.abs(lp - lp_s) / (1.0 + np.abs(lp_s))
    comp = np.abs(grad - grad_s) / (1.0 + np.abs(grad_s))
    flagged = np.argwhere(comp > tol)
    print(
        f"{case}: posterior draws={len(theta)} logp max rel err={lp_err.max():.2e} "
        f"grad max per-component rel err={comp.max():.2e}; {len(flagged)} component(s) "
        f"above {tol:g}"
    )
    assert lp_err.max() <= tolerance("core_bridgestan_logp").rtol
    assert len(flagged) <= MAX_ADJUDICATED
    exact = MPDensity(stan_twin.stan_data(prep, json.loads(cfg)))
    names = list(prep["param_names"])
    # Every component of the last draw against the 40-digit reference too.
    last = theta[-1]
    full = np.array([exact.partial(last, j) for j in range(len(names))])
    full_err = np.abs(grad[-1] - full) / (1.0 + np.abs(full))
    print(f"  last draw, all {len(names)} components vs 40-digit: max {full_err.max():.1e}")
    assert full_err.max() <= tol
    if len(flagged):
        for i, j in flagged:
            ref = exact.partial(theta[i], j)
            ours = abs(grad[i, j] - ref) / (1.0 + abs(ref))
            stan = abs(grad_s[i, j] - ref) / (1.0 + abs(ref))
            print(f"  draw {i} {names[j]}: vs 40-digit caliper {ours:.1e}, stan {stan:.1e}")
            assert ours <= tol
