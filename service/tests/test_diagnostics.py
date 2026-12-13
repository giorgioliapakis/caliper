import json

import numpy as np
import pytest

import _caliper_engine as engine
from caliper.contracts import Diagnostics
from caliper.diagnostics import (
    DEFAULT_THRESHOLDS,
    Thresholds,
    bfmi,
    count_divergences,
    diagnose,
    summarize,
)


def iid(chains=4, draws=1000, *shape, seed=0):
    return np.random.default_rng(seed).standard_normal((chains, draws, *shape))


def test_thresholds_follow_vehtari_2021():
    assert DEFAULT_THRESHOLDS.rhat_max == 1.01
    assert DEFAULT_THRESHOLDS.ess_bulk_min == DEFAULT_THRESHOLDS.ess_tail_min == 400
    assert DEFAULT_THRESHOLDS.divergences_max == 0


def test_summarize_columns_and_labels():
    rows = summarize({"beta": iid(4, 200, 2, 3), "sigma": iid(4, 200, seed=1)})
    assert [r["param"] for r in rows[:2]] == ["beta[0, 0]", "beta[0, 1]"]
    assert rows[-1]["param"] == "sigma"
    assert len(rows) == 7
    assert list(rows[0]) == [
        "param",
        "mean",
        "sd",
        "eti90_lb",
        "eti90_ub",
        "ess_bulk",
        "ess_tail",
        "r_hat",
        "mcse_mean",
        "mcse_sd",
    ]
    assert "hdi80_lb" in summarize(iid(4, 100), ci_prob=0.8, ci_kind="hdi")[0]
    with pytest.raises(ValueError):
        summarize(iid(), ci_kind="median")


def test_summarize_matches_engine_functions():
    x = iid(4, 500, 3, seed=2)
    rows = summarize(x)
    np.testing.assert_array_equal([r["r_hat"] for r in rows], engine.rhat(x))
    np.testing.assert_array_equal([r["ess_bulk"] for r in rows], engine.ess_bulk(x))
    np.testing.assert_array_equal([r["ess_tail"] for r in rows], engine.ess_tail(x))
    np.testing.assert_allclose([r["mean"] for r in rows], x.mean(axis=(0, 1)), rtol=1e-12)
    np.testing.assert_allclose(
        [r["eti90_ub"] for r in rows], np.quantile(x, 0.95, axis=(0, 1)), rtol=1e-12
    )


def test_summarize_rejects_1d():
    with pytest.raises(ValueError):
        summarize(np.zeros(10))


def test_well_mixed_chains_converge():
    d = diagnose({"a": iid(seed=3), "b": iid(4, 1000, 5, seed=4)}, divergences=0)
    assert isinstance(d, Diagnostics)
    assert d.converged
    assert d.rhat_max < 1.01
    assert d.ess_bulk_min >= 400 and d.ess_tail_min >= 400
    assert d.divergences == 0
    json.loads(d.model_dump_json())


def test_shifted_chain_fails_rhat():
    x = iid(seed=5)
    x[3] += 1.0
    d = diagnose(x)
    assert d.rhat_max > 1.01
    assert not d.converged


def test_short_run_fails_ess():
    x = np.zeros((4, 150))
    x[:, 0] = np.random.default_rng(6).standard_normal(4)
    e = np.random.default_rng(7).standard_normal((4, 150))
    for t in range(1, 150):  # AR(1), rho = 0.7: ESS well under 400
        x[:, t] = 0.7 * x[:, t - 1] + e[:, t]
    d = diagnose(x)
    assert d.ess_bulk_min < 400
    assert not d.converged


def test_divergences_block_convergence():
    flags = np.zeros((4, 1000), dtype=bool)
    flags[1, 10] = flags[2, 99] = True
    assert count_divergences(flags) == 2
    d = diagnose(iid(seed=8), divergences=flags)
    assert d.divergences == 2
    assert not d.converged
    assert diagnose(iid(seed=8), divergences=2, thresholds=Thresholds(divergences_max=5)).converged


def test_constant_parameters_are_skipped():
    d = diagnose({"a": iid(seed=9), "fixed": np.full((4, 1000), 3.0)})
    assert d.converged
    assert diagnose({"fixed": np.ones((4, 100))}).rhat_max is None


def test_uncomputable_values_mean_not_converged():
    x = iid(seed=10)
    x[0, 5] = np.nan
    d = diagnose(x)
    assert d.rhat_max is None and d.ess_bulk_min is None
    assert not d.converged
    one_chain = diagnose(iid(1, 4000, seed=11))
    assert one_chain.rhat_max is None and one_chain.ess_bulk_min is not None
    assert not one_chain.converged


def test_bfmi_per_chain():
    values = bfmi(iid(3, 2000, seed=12))
    assert len(values) == 3
    assert all(abs(v - 2.0) < 0.2 for v in values)  # white-noise energy: about 2
