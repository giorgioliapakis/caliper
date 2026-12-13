"""caliper.ensemble: PSIS-LOO, compare and stacking over Rust-core fits.

The numerics are checked against arviz-stats and R loo in oracles/test_loo.py;
these tests cover the Python surface: grouping cells into observations, the
mask, the contract and the stacked estimates.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("_caliper_engine")

from test_caliper_engine import _dataset, _spec  # noqa: E402

from caliper import ensemble  # noqa: E402
from caliper.contracts import EnsembleResult  # noqa: E402
from caliper.contracts.spec import Holdout  # noqa: E402
from caliper.engines import caliper_rust  # noqa: E402


@pytest.fixture(scope="module")
def fits():
    data = _dataset(geos=4, weeks=40)
    known = np.ones(data.kpi.shape, dtype=bool)
    known[1, 5:8] = False
    data.kpi = data.kpi.copy()
    data.kpi[~known] = np.nan
    data.kpi_observed = known
    base = _spec()
    no_lag = base.model_copy(
        update={
            "channels": [
                c.model_copy(update={"adstock": c.adstock.model_copy(update={"max_lag": 0})})
                for c in base.channels
            ]
        }
    )
    no_controls = base.model_copy(update={"controls": []})
    return data, {
        "base": caliper_rust.ENGINE.fit(base, data, log_lik=True),
        "no_lag": caliper_rust.ENGINE.fit(no_lag, data, log_lik=True),
        "no_controls": caliper_rust.ENGINE.fit(no_controls, data, log_lik=True),
    }


def test_log_lik_shape_and_mask(fits) -> None:
    data, f = fits
    ll = f["base"].draws["log_lik"]
    assert ll.shape == (2, 200, 4, 40)
    obs = f["base"].extra["log_lik_observed"]
    assert obs.shape == (4, 40) and not obs[1, 5:8].any() and obs.sum() == 160 - 3
    assert np.isnan(ll[:, :, 1, 5:8]).all() and np.isfinite(ll[:, :, obs]).all()
    # without log_lik the fit carries none
    plain = caliper_rust.ENGINE.fit(_spec(draws=20, warmup=20), data)
    assert "log_lik" not in plain.draws


def test_observation_groupings_sum_to_the_same_total(fits) -> None:
    _, f = fits
    cell, lc = ensemble.pointwise_log_lik(f["base"], "cell")
    period, lp = ensemble.pointwise_log_lik(f["base"], "period")
    block, lb = ensemble.pointwise_log_lik(f["base"], "period", block_length=4)
    geo, lg = ensemble.pointwise_log_lik(f["base"], "geo")
    assert cell.shape[2] == 157 and period.shape[2] == 40 and block.shape[2] == 10
    assert geo.shape[2] == 4 and lg == [0, 1, 2, 3] and lb[0] == (0, 3) and lc[0] == (0, 0)
    tot = cell.sum(axis=2)
    for x in (period, block, geo):
        np.testing.assert_allclose(x.sum(axis=2), tot, rtol=1e-12)
    with pytest.raises(ValueError):
        ensemble.pointwise_log_lik(f["base"], "week")  # type: ignore[arg-type]


def test_loo_matches_the_engine_directly(fits) -> None:
    import _caliper_engine as eng

    _, f = fits
    r = ensemble.loo(f["base"])
    ll, _ = ensemble.pointwise_log_lik(f["base"])
    direct = eng.loo(ll, r_eff=eng.relative_eff(ll))
    assert r.elpd == direct["elpd_loo"] and r.n_obs == 157 and r.n_samples == 400
    assert r.khat_threshold == pytest.approx(1 - 1 / np.log10(400))
    assert sum(r.khat_counts.values()) == 157
    assert r.lppd >= r.elpd  # p_loo >= 0 up to noise
    # period LOO leaves whole weeks out: 40 observations, each the sum of its geos
    per = ensemble.loo(f["base"], observation="period")
    assert per.n_obs == 40 and per.observation == "period"
    with pytest.raises(ValueError, match="different observations"):
        ensemble.compare({"cell": r, "period": per})


def test_held_out_cells_are_scored_but_left_out_of_loo() -> None:
    data = _dataset(geos=3, weeks=30)
    spec = _spec(draws=50, warmup=100).model_copy(update={"holdout": Holdout(last_n_periods=5)})
    fit = caliper_rust.ENGINE.fit(spec, data, log_lik=True)
    obs = fit.extra["log_lik_observed"]
    assert obs[:, :25].all() and not obs[:, 25:].any()
    assert np.isfinite(fit.draws["log_lik"]).all()  # held-out cells are scored predictively
    for kind, n in (("cell", 75), ("period", 25), ("geo", 3)):
        ll, _ = ensemble.pointwise_log_lik(fit, kind)
        assert ll.shape[2] == n
    geo, _ = ensemble.pointwise_log_lik(fit, "geo")
    np.testing.assert_allclose(geo, fit.draws["log_lik"][:, :, :, :25].sum(axis=3), rtol=1e-12)
    # without the mask the cells it conditioned on are unknown: refuse rather than guess
    fit.extra.pop("log_lik_observed")
    with pytest.raises(ValueError, match="conditioned on"):
        ensemble.pointwise_log_lik(fit)


def test_compare_ranks_and_rejects_mismatched_observations(fits) -> None:
    _, f = fits
    rows = ensemble.compare(f)
    assert [r.rank for r in rows] == [0, 1, 2] and rows[0].elpd_diff == 0
    assert rows[0].p_worse is None and all(0 <= r.p_worse <= 1 for r in rows[1:])
    assert all(r.elpd_diff <= 0 and r.se_diff >= 0 for r in rows)
    with pytest.raises(ValueError, match="different observations"):
        ensemble.compare(
            {"a": ensemble.loo(f["base"]), "b": ensemble.loo(f["no_lag"], observation="period")}
        )


@pytest.mark.parametrize("method", ["stacking", "pseudo_bma", "pseudo_bma_plus"])
def test_stack_gives_a_valid_ensemble_result(fits, method) -> None:
    _, f = fits
    res = ensemble.stack(f, method=method)
    EnsembleResult.model_validate_json(res.model_dump_json())  # round-trips
    json.loads(res.model_dump_json())
    w = {m.name: m.weight for m in res.members}
    assert sum(w.values()) == pytest.approx(1, abs=1e-12)
    assert res.n_observations == 157 and res.observation == "cell"
    codes = {x.code for x in res.warnings}
    assert "W_TIME_SERIES_OPTIMISTIC" in codes
    assert ("W_PSEUDO_BMA" in codes) == (method != "stacking")
    assert (res.stacking is not None) == (method == "stacking")
    if res.stacking is not None:
        assert res.stacking.converged and res.stacking.kkt_residual <= 1e-12
    # every member has the spec and its hash
    for m in res.members:
        assert m.spec is not None and m.spec_hash == m.spec.spec_hash()
    # stacked roi is the weighted mean of the members' roi means
    roi = {(e.channel): e for e in res.estimates if e.metric == "roi"}
    assert set(roi) == {"meta", "google"}
    for j, ch in enumerate(["meta", "google"]):
        want = sum(w[n] * float(f[n].draws["roi"][:, :, j].mean()) for n in f)
        assert roi[ch].estimate == pytest.approx(want, rel=1e-12)
        assert roi[ch].ci_low <= roi[ch].estimate <= roi[ch].ci_high


def test_stacking_one_member_is_that_member(fits) -> None:
    _, f = fits
    res = ensemble.stack({"base": f["base"]})
    assert res.members[0].weight == 1.0
    want = {(e.channel, e.metric): e.estimate for e in f["base"].estimates}
    for e in res.estimates:
        assert e.estimate == pytest.approx(want[(e.channel, e.metric)], rel=1e-12)


def test_stacking_puts_no_weight_on_a_duplicate_worse_copy() -> None:
    rng = np.random.default_rng(0)
    good = rng.normal(-1.0, 0.1, (4, 250, 120))
    bad = good - 0.5 + rng.normal(0, 0.01, good.shape)
    res = ensemble.stack({"good": ensemble.loo(good), "bad": ensemble.loo(bad)})
    w = {m.name: m.weight for m in res.members}
    assert w["good"] > 0.999 and res.estimates == []
    assert res.members[0].name == "good" and res.members[0].engine is None


def test_high_khat_is_warned_about_per_member() -> None:
    rng = np.random.default_rng(1)
    ll = rng.normal(-1.0, 0.1, (2, 100, 60))
    ll[:, :, 0] = rng.standard_t(1, (2, 100)) * 5 - 10  # one wild observation
    r = ensemble.loo(ll, name="wild")
    assert r.khat_counts["bad"] + r.khat_counts["very_bad"] >= 1
    res = ensemble.stack({"wild": r, "calm": ensemble.loo(rng.normal(-1.0, 0.1, (2, 100, 60)))})
    assert any(x.code == "W_KHAT_HIGH" and x.member == "wild" for x in res.warnings)
    assert any(x.code == "W_SMALL_N" for x in res.warnings)


class _Recorder:
    """Wraps the engine and keeps every fit lfo() makes."""

    def __init__(self) -> None:
        self.calls: list = []

    def fit(self, spec, data, seed=None, *, log_lik=False):
        out = caliper_rust.ENGINE.fit(spec, data, seed=seed, log_lik=log_lik)
        self.calls.append((spec, data, out))
        return out


def _logmeanexp_block(ll: np.ndarray, o: int, end: int) -> float:
    s = ll[:, :, :, o:end].sum(axis=(2, 3)).reshape(-1)
    m = s.max()
    return float(m + np.log(np.mean(np.exp(s - m))))


def test_lfo_refits_on_the_past_and_scores_the_next_block() -> None:
    data = _dataset(geos=3, weeks=30)
    spec = _spec(draws=100, warmup=150).model_copy(update={"seasonality": "none"})
    rec = _Recorder()
    res = ensemble.lfo(spec, data, horizon=4, n_origins=2, engine=rec)
    assert res.origins == [22, 26] and res.n_obs == 2 and res.labels == [(22, 25), (26, 29)]
    assert res.criterion == "exact_lfo" and len(rec.calls) == 3
    full_spec, full_data, full = rec.calls[0]
    assert full_spec.holdout.last_n_periods == 0 and full_data.kpi.shape == (3, 30)
    lpd_full = []
    for (o, end), (sub, d, fit), e in zip(
        [(22, 26), (26, 30)], rec.calls[1:], res.elpd_i, strict=True
    ):
        # nothing after the block is passed in, and the block itself is held out
        assert d.kpi.shape == (3, end) and sub.holdout.last_n_periods == 4
        obs = fit.extra["log_lik_observed"]
        assert obs[:, :o].all() and not obs[:, o:].any()
        assert e == pytest.approx(_logmeanexp_block(fit.draws["log_lik"], o, end), rel=1e-12)
        lpd_full.append(_logmeanexp_block(full.draws["log_lik"], o, end))
    assert res.elpd == pytest.approx(sum(res.elpd_i), rel=1e-12)
    assert res.p_loo == pytest.approx(sum(lpd_full) - res.elpd, rel=1e-10, abs=1e-10)
    st = ensemble.stack({"a": res, "b": res})
    assert st.criterion == "exact_lfo" and st.members[0].khat_threshold is None


def test_lfo_never_touches_the_specs_own_holdout() -> None:
    data = _dataset(geos=3, weeks=30)
    spec = _spec(draws=30, warmup=60).model_copy(
        update={"seasonality": "none", "holdout": Holdout(last_n_periods=6)}
    )
    rec = _Recorder()
    res = ensemble.lfo(spec, data, horizon=4, n_origins=1, engine=rec)
    assert res.origins == [20]
    assert all(d.kpi.shape[1] <= 24 for _, d, _ in rec.calls)
    with pytest.raises(ValueError, match="holdout"):
        ensemble.lfo(spec, data, origins=[22], horizon=4, engine=rec)
