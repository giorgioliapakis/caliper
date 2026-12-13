"""Oracle: Rust PSIS-LOO, comparison and weights (`_caliper_engine`) against
arviz-stats 1.3.3 and R loo 2.10.1.

Fixtures come from `python -m oracles.loo.generate_fixtures`; log-likelihoods
are regenerated from each fixture's recipe and checked by SHA-256.

- `tail="arviz"` must reproduce arviz-stats; `tail="paper"` (the default) must
  reproduce R loo. The two differ only in rounding the tail length (D141).
- Where arviz can't fit a tail it raises or returns NaN; Caliper (and R) keep
  the raw weights and report k-hat = inf. Those observations are checked
  against R only, and each one's reason is asserted below.
- Stacking: the optimum is certified by its KKT conditions. The references'
  optimisers stop early, so their weights are matched to a tolerance set by
  their own accuracy, and Caliper's log score must be at least theirs (D143).
"""

from __future__ import annotations

import numpy as np
import pytest

import _caliper_engine as engine
from oracles.harness import FIXTURES, assert_matches, compare, load_reference, tolerance
from oracles.loo.recipes import digest, make_log_lik, make_lpd

LOO = sorted(p.stem for p in (FIXTURES / "loo").glob("loo_*.json"))
CMP = sorted(p.stem for p in (FIXTURES / "loo").glob("compare_*.json"))
WTS = sorted(p.stem for p in (FIXTURES / "loo").glob("weights_*.json"))


def _ll(ref: dict) -> np.ndarray:
    ll = make_log_lik(ref["inputs"]["recipe"])
    assert digest(ll) == ref["inputs"]["sha256"], "log-lik generator changed; regenerate fixtures"
    return ll


def test_fixture_set_is_complete():
    assert len(LOO) >= 18 and len(CMP) >= 2 and len(WTS) >= 6
    total = sum(p.stat().st_size for p in (FIXTURES / "loo").glob("*.json"))
    assert total < 600_000, "keep loo fixtures small"


# --- PSIS-LOO ---------------------------------------------------------------


@pytest.fixture(scope="module", params=LOO)
def loo_case(request):
    ref = load_reference("loo", request.param)
    ll = _ll(ref)
    r_eff = np.asarray(ref["inputs"]["r_eff"])
    return (
        ref,
        ll,
        engine.loo(ll, r_eff=r_eff, tail="arviz"),
        engine.loo(ll, r_eff=r_eff, tail="paper"),
    )


def _arviz_skip_reason(ref: dict, i: int, rust_arviz: dict) -> str | None:
    """Why observation i isn't compared with arviz, or None. Asserts Caliper's
    behaviour there: raw weights (k = inf)."""
    a = ref["outputs"]["arviz"]
    err = a["errors"].get(str(i))
    if err is not None:
        assert rust_arviz["k_hat"][i] == np.inf
        assert err in ("All tail values are the same", "n_draws_tail must be at least 5"), err
        return f"arviz raises: {err}"
    if np.isnan(a["elpd_loo_i"][i]):
        assert rust_arviz["k_hat"][i] == np.inf and np.isfinite(rust_arviz["elpd_loo_i"][i])
        return "arviz smooths with a NaN Pareto scale and returns NaN weights"
    return None


def test_loo_matches_arviz(loo_case):
    ref, ll, rust, _ = loo_case
    a = ref["outputs"]["arviz"]
    m = ll.shape[2]
    keep = [i for i in range(m) if _arviz_skip_reason(ref, i, rust) is None]
    if not keep:
        pytest.skip("arviz can't compute any observation in this case (checked against R)")
    k_ref = np.asarray(a["k_hat"])[keep]
    k_rust = np.asarray(rust["k_hat"])[keep]
    # arviz's k = NaN (first quartile at the minimum) is Caliper's inf: both keep raw weights
    assert np.all(k_rust[np.isnan(k_ref)] == np.inf)
    fit = ~np.isnan(k_ref)
    if fit.any():
        assert_matches("loo_khat", k_rust[fit], k_ref[fit])
    assert_matches(
        "loo_elpd", np.asarray(rust["elpd_loo_i"])[keep], np.asarray(a["elpd_loo_i"])[keep]
    )
    assert_matches("loo_elpd", np.asarray(rust["p_loo_i"])[keep], np.asarray(a["p_loo_i"])[keep])
    if "elpd_loo" in a and len(keep) == m:
        assert_matches(
            "loo_elpd",
            [rust["elpd_loo"], rust["p_loo"], rust["lppd"]],
            [a["elpd_loo"], a["p_loo"], a["lppd"]],
        )
        assert_matches("loo_se", rust["se_elpd_loo"], a["se_elpd_loo"])


def test_loo_matches_arviz_public_function(loo_case):
    ref, _, rust, _ = loo_case
    pub = ref["outputs"].get("arviz_public")
    if pub is None:
        pytest.skip("arviz_stats.loo raises on this case, or r_eff is per observation")
    keep = ~np.isnan(np.asarray(pub["elpd_i"]))
    assert_matches(
        "loo_elpd", np.asarray(rust["elpd_loo_i"])[keep], np.asarray(pub["elpd_i"])[keep]
    )
    k = np.asarray(pub["pareto_k"])
    fit = keep & ~np.isnan(k)
    if fit.any():
        assert_matches("loo_khat", np.asarray(rust["k_hat"])[fit], k[fit])
    assert rust["khat_threshold"] == pytest.approx(pub["good_k"], rel=1e-15)
    if keep.all():
        assert_matches("loo_elpd", [rust["elpd_loo"], rust["p_loo"]], [pub["elpd"], pub["p"]])
        assert_matches("loo_se", rust["se_elpd_loo"], pub["se"])
        # arviz's warning ignores NaN k (NaN > threshold is False); Caliper's inf counts
        n_bad = int(np.sum(np.asarray(rust["k_hat"])[~np.isnan(k)] > rust["khat_threshold"]))
        assert (n_bad > 0) == pub["warning"]


def test_loo_matches_r_loo(loo_case):
    ref, _, _, rust = loo_case
    r = ref["outputs"]["loo"]
    k_r, k = np.asarray(r["k_hat"]), np.asarray(rust["k_hat"])
    np.testing.assert_array_equal(np.isinf(k), np.isinf(k_r))
    fin = np.isfinite(k_r)
    if fin.any():
        assert_matches("loo_khat", k[fin], k_r[fin])
    np.testing.assert_array_equal(rust["tail_len"], r["tail_len"])
    assert_matches("loo_elpd", rust["elpd_loo_i"], r["elpd_loo_i"])
    assert_matches("loo_elpd", rust["p_loo_i"], r["p_loo_i"])
    assert_matches(
        "loo_elpd",
        [rust["elpd_loo"], rust["p_loo"], rust["looic"]],
        [r["elpd_loo"], r["p_loo"], r["looic"]],
    )
    if len(rust["elpd_loo_i"]) > 1:  # R loo's SE is NA for one observation; Caliper's is 0
        assert_matches(
            "loo_se",
            [rust["se_elpd_loo"], rust["se_p_loo"], rust["se_looic"]],
            [r["se_elpd_loo"], r["se_p_loo"], r["se_looic"]],
        )
    else:
        assert np.isnan(r["se_elpd_loo"]) and rust["se_elpd_loo"] == 0.0
    assert_matches("loo_n_eff", rust["n_eff"], r["n_eff"])


def test_tail_rules_differ_only_where_rounding_does(loo_case):
    ref, ll, rust_a, rust_p = loo_case
    s = ll.shape[0] * ll.shape[1]
    r_eff = np.asarray(ref["inputs"]["r_eff"])
    m = np.minimum(0.2 * s, 3 * np.sqrt(s / r_eff))
    same = np.ceil(m) == np.floor(m)
    np.testing.assert_array_equal(
        np.asarray(rust_a["k_hat"])[same], np.asarray(rust_p["k_hat"])[same]
    )


def test_relative_eff_close_to_r_loo():
    """Caliper's r_eff uses the split-chain ESS of caliper-diag (arviz's
    `ess(method="mean")`), R loo its own ESS; they estimate the same thing."""
    ref = load_reference("loo", "loo_autocorrelated_draws_relative_eff")
    ll = _ll(ref)
    ours = engine.relative_eff(ll)
    theirs = np.asarray(ref["outputs"]["loo"]["relative_eff"])
    assert np.all(theirs < 0.9)  # the case really is autocorrelated
    assert np.max(np.abs(ours - theirs) / theirs) < 0.1


# --- comparison and weights -------------------------------------------------


def _loo_diff_checks(lpd_rust: np.ndarray, elpd_diff, se_diff, ddof0: bool, p_worse=None) -> None:
    from caliper.ensemble import _p_worse

    n = lpd_rust.shape[0]
    rows = {r["model"]: r for r in engine.loo_compare(lpd_rust)}
    diff = np.array([rows[k]["elpd_diff"] for k in range(lpd_rust.shape[1])])
    se = np.array([rows[k]["se_diff"] for k in range(lpd_rust.shape[1])])
    if ddof0:  # arviz's dse uses ddof = 0 (D142)
        se = se * np.sqrt((n - 1) / n)
    assert_matches("loo_compare", diff, elpd_diff)
    assert_matches("loo_compare", se, se_diff)
    if p_worse is not None:
        # caliper.ensemble's normal approximation, on the reference's own SE
        # convention; the best model has none (NaN or NA in the references)
        ref = np.asarray(p_worse, dtype=float)
        best = np.array([rows[k]["rank"] == 0 for k in range(lpd_rust.shape[1])])
        assert np.all(~np.isfinite(ref[best]) | (ref[best] == 0))
        # arviz gives NaN for an exact tie (diff 0); Caliper gives 0.5 there
        tie = ~best & ~np.isfinite(ref)
        assert np.all(diff[tie] == 0)
        k = ~best & np.isfinite(ref)
        if k.any():
            mine = np.array([_p_worse(d, s) for d, s in zip(diff[k], se[k], strict=True)])
            assert_matches("loo_compare", mine, ref[k])


def _stacking_checks(lpd: np.ndarray, ref_w, oracle: str) -> str:
    """Caliper's stacking optimum is certified by KKT; the reference must not
    beat its log score; weights must agree wherever the reference's optimiser
    got within `loo_stacking_score` of the optimum. Returns what was checked."""
    st = engine.stacking_weights(lpd)
    assert st["converged"]
    assert_matches("loo_stacking_kkt", [st["kkt_residual"]], [0.0])
    ref_score = engine.stacking_log_score(lpd, list(ref_w))
    gap = (st["log_score"] - ref_score) / abs(ref_score)
    assert gap >= -1e-12, "a reference optimiser beat Caliper's certified optimum"
    if gap <= tolerance("loo_stacking_score").rtol:
        assert_matches(oracle, st["weights"], ref_w)
        return "weights"
    # The reference stopped early. Show it is not at an optimum: its weights
    # break the KKT conditions by far more than the tolerance.
    e = np.exp(lpd - lpd.max(1, keepdims=True))
    g = (e / (e @ np.asarray(ref_w))[:, None]).sum(0) / lpd.shape[0]
    assert np.max(g) - 1.0 > 1e-4, (gap, g)
    return f"reference short of the optimum by {gap:.1e} (relative log score)"


def _arviz_bb_draws(n: int) -> np.ndarray:
    from scipy.stats import dirichlet

    return dirichlet.rvs(alpha=[1] * n, size=1000, random_state=124)


def _weight_checks(lpd_a: np.ndarray, arv: dict, lpd_r: np.ndarray, rr: dict) -> None:
    np.testing.assert_allclose(
        engine.stacking_log_score(lpd_a, list(arv["weight_stacking"])),
        arv["stacking_log_score"],
        rtol=1e-12,
    )
    assert _stacking_checks(lpd_a, arv["weight_stacking"], "loo_stacking_arviz") == "weights"
    _stacking_checks(lpd_r, rr["stacking"], "loo_stacking_r")
    assert_matches(
        "loo_weights", engine.pseudo_bma_weights(list(lpd_a.sum(0))), arv["weight_pseudo_bma"]
    )
    assert_matches("loo_weights", engine.pseudo_bma_weights(list(lpd_r.sum(0))), rr["pseudo_bma"])
    pytest.importorskip("scipy")
    bb = engine.bb_pseudo_bma_weights(lpd_a, bootstrap=_arviz_bb_draws(lpd_a.shape[0]))
    assert_matches("loo_weights", bb["weights"], arv["weight_bb_pseudo_bma"])
    assert_matches("loo_weights", bb["se"], arv["se_bb_pseudo_bma"])
    # R's bootstrap uses R's RNG: compare Caliper's own draws in distribution.
    n_boot = rr["bb_n"]
    draws = engine.dirichlet_weights(n_boot, lpd_r.shape[0], 1)
    z = lpd_r.shape[0] * draws @ lpd_r
    w = np.exp(z - z.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    ours = w.mean(0)
    # Monte Carlo comparison: the weights' bootstrap distribution is heavy
    # tailed for small weights, so the sd-based MCSE is given an absolute
    # floor (D143). The exact check of the formula is the arviz one above.
    mcse = np.sqrt(2.0) * w.std(0) / np.sqrt(n_boot)
    tol = tolerance("loo_bb_r")
    ok = np.abs(ours - np.asarray(rr["pseudo_bma_plus"])) <= 4 * mcse + tol.atol
    assert ok.all(), (ours, rr["pseudo_bma_plus"], mcse)
    own = engine.bb_pseudo_bma_weights(lpd_r, n_boot=n_boot, seed=1)
    np.testing.assert_allclose(own["weights"], ours, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("name", CMP)
def test_compare_and_weights_match_references(name):
    ref = load_reference("loo", name)
    lls = [make_log_lik(r) for r in ref["inputs"]["models"]]
    assert [digest(x) for x in lls] == ref["inputs"]["sha256"]
    arv, rr = ref["outputs"]["arviz"], ref["outputs"]["loo"]
    lpd_rust_a = np.stack([engine.loo(x, tail="arviz")["elpd_loo_i"] for x in lls], axis=1)
    lpd_rust_r = np.stack([engine.loo(x)["elpd_loo_i"] for x in lls], axis=1)
    lpd_a = np.stack([np.asarray(v) for v in arv["elpd_i"]], axis=1)
    lpd_r = np.stack([np.asarray(v) for v in rr["elpd_i"]], axis=1)
    assert_matches("loo_elpd", lpd_rust_a, lpd_a)
    assert_matches("loo_elpd", lpd_rust_r, lpd_r)
    _loo_diff_checks(lpd_rust_a, arv["elpd_diff"], arv["dse"], ddof0=True, p_worse=arv["p_worse"])
    _loo_diff_checks(lpd_rust_r, rr["elpd_diff"], rr["se_diff"], ddof0=False, p_worse=rr["p_worse"])
    # loo_model_weights(method="stacking") is the same optimiser as stacking_weights
    np.testing.assert_allclose(rr["stacking_loo_model_weights"], rr["stacking"], atol=1e-6)
    _weight_checks(lpd_rust_a, arv, lpd_rust_r, rr)


@pytest.mark.parametrize("name", WTS)
def test_weights_match_references(name):
    ref = load_reference("loo", name)
    lpd = make_lpd(ref["inputs"]["case"])
    assert digest(lpd) == ref["inputs"]["sha256"]
    arv, rr = ref["outputs"]["arviz"], ref["outputs"]["loo"]
    _loo_diff_checks(lpd, arv["elpd_diff"], arv["dse"], ddof0=True, p_worse=arv["p_worse"])
    _weight_checks(lpd, arv, lpd, rr)


def test_reference_optimisers_are_looser_than_caliper():
    """The measured gaps that set the stacking tolerances (D143)."""
    gaps_a, gaps_r, short = [], [], []
    for name in WTS + CMP:
        ref = load_reference("loo", name)
        if name.startswith("weights_"):
            lpd_a = lpd_r = make_lpd(ref["inputs"]["case"])
        else:
            lpd_a = np.stack([np.asarray(v) for v in ref["outputs"]["arviz"]["elpd_i"]], 1)
            lpd_r = np.stack([np.asarray(v) for v in ref["outputs"]["loo"]["elpd_i"]], 1)
        wa = engine.stacking_weights(lpd_a)["weights"]
        wr = engine.stacking_weights(lpd_r)
        gaps_a.append(np.max(np.abs(wa - ref["outputs"]["arviz"]["weight_stacking"])))
        rs = engine.stacking_log_score(lpd_r, list(ref["outputs"]["loo"]["stacking"]))
        if (wr["log_score"] - rs) / abs(rs) <= tolerance("loo_stacking_score").rtol:
            gaps_r.append(np.max(np.abs(wr["weights"] - ref["outputs"]["loo"]["stacking"])))
        else:
            short.append(name)
    print(
        f"max |w - arviz| {max(gaps_a):.2e}; max |w - R loo| {max(gaps_r):.2e} where R converged;"
        f" R short of the optimum on {short}"
    )
    assert max(gaps_a) <= tolerance("loo_stacking_arviz").atol
    assert max(gaps_r) <= tolerance("loo_stacking_r").atol
    assert len(gaps_r) >= len(short)  # R converges on most cases


def test_worst_errors_report():
    """Print the worst relative errors per quantity (for PROGRESS)."""
    worst: dict[str, float] = {}
    for name in LOO:
        ref = load_reference("loo", name)
        ll = _ll(ref)
        r_eff = np.asarray(ref["inputs"]["r_eff"])
        ra, rp = engine.loo(ll, r_eff=r_eff, tail="arviz"), engine.loo(ll, r_eff=r_eff)
        a, r = ref["outputs"]["arviz"], ref["outputs"]["loo"]
        keep = [i for i in range(ll.shape[2]) if _arviz_skip_reason(ref, i, ra) is None]
        ka = np.asarray(a["k_hat"])[keep]
        fit = ~np.isnan(ka)
        pairs = {
            "khat_arviz": (np.asarray(ra["k_hat"])[keep][fit], ka[fit]),
            "elpd_arviz": (np.asarray(ra["elpd_loo_i"])[keep], np.asarray(a["elpd_loo_i"])[keep]),
            "khat_r": (
                np.asarray(rp["k_hat"])[np.isfinite(r["k_hat"])],
                np.asarray(r["k_hat"])[np.isfinite(r["k_hat"])],
            ),
            "elpd_r": (rp["elpd_loo_i"], r["elpd_loo_i"]),
            "se_r": ([rp["se_elpd_loo"]], [r["se_elpd_loo"]]),
            "n_eff_r": (rp["n_eff"], r["n_eff"]),
        }
        for key, (x, y) in pairs.items():
            if len(x):
                c = compare(x, y, tolerance("loo_elpd"))
                worst[key] = max(worst.get(key, 0.0), c.max_rel_err)
                d = np.max(np.abs(np.asarray(x, dtype=float) - np.asarray(y, dtype=float)))
                worst[f"{key}_abs"] = max(worst.get(f"{key}_abs", 0.0), float(d))
    print({k: f"{v:.1e}" for k, v in worst.items()})
