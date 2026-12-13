"""Oracle: Rust diagnostics (`_caliper_engine`) against arviz-stats and R posterior.

Fixtures come from `python -m oracles.diag.generate_fixtures`. Draws are
regenerated from each fixture's recipe; the SHA-256 check guarantees they are
the draws the references saw.
"""

from __future__ import annotations

import numpy as np
import pytest

import _caliper_engine as engine
from oracles.diag.recipes import digest, make_draws
from oracles.harness import FIXTURES, assert_matches, load_reference

CASES = sorted(p.stem for p in (FIXTURES / "diag").glob("*.json"))
QUANTILES = {"q05": 0.05, "q50": 0.5, "q95": 0.95}
# arviz-stats summary: tail ESS at (1 - c, c) with c = rcParams["stats.ci_prob"] = 0.89
ARVIZ_SUMMARY_TAIL = (1 - 0.89, 0.89)
SUMMARY_COLUMNS = {
    "mean": "mean",
    "sd": "sd",
    "eti90_lb": "ci_lower",
    "eti90_ub": "ci_upper",
    "ess_bulk": "ess_bulk",
    "ess_tail": "ess_tail",
    "r_hat": "r_hat",
    "mcse_mean": "mcse_mean",
    "mcse_sd": "mcse_sd",
}
POSTERIOR_TO_ARVIZ = {
    "mean": "summary_mean",
    "sd": "summary_sd",
    "q05": "summary_eti90_lb",
    "q95": "summary_eti90_ub",
}


def oracle_for(quantity: str) -> str:
    if quantity.startswith("summary_"):
        return "diag_summary"
    for prefix in ("rhat", "ess", "mcse", "bfmi"):
        if quantity.startswith(prefix):
            return f"diag_{prefix}"
    raise KeyError(quantity)


def rust_outputs(x: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for method, key in [
        ("rank", "rhat"),
        ("bulk", "rhat_bulk"),
        ("tail", "rhat_tail"),
        ("split", "rhat_split"),
    ]:
        out[key] = engine.rhat(x, method)
    out["ess_bulk"] = engine.ess_bulk(x)
    out["ess_tail"] = engine.ess_tail(x, (0.05, 0.95))
    out["ess_mean"] = engine.ess_mean(x)
    for name, q in QUANTILES.items():
        out[f"ess_{name}"] = engine.ess_quantile(x, q)
        out[f"mcse_{name}"] = engine.mcse_quantile(x, q)
    out["mcse_mean"] = engine.mcse_mean(x)
    out["mcse_sd"] = engine.mcse_sd(x)
    out["bfmi"] = engine.bfmi(x[:, :, 0])
    eti = engine.summary(x, ci_prob=0.9, ci_kind="eti", tail_prob=ARVIZ_SUMMARY_TAIL)
    for col, key in SUMMARY_COLUMNS.items():
        out[f"summary_{col}"] = eti[key]
    hdi = engine.summary(x, ci_prob=0.9, ci_kind="hdi", tail_prob=ARVIZ_SUMMARY_TAIL)
    out["summary_hdi90_lb"] = hdi["ci_lower"]
    out["summary_hdi90_ub"] = hdi["ci_upper"]
    return {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in out.items()}


@pytest.fixture(scope="module", params=CASES)
def case(request):
    ref = load_reference("diag", request.param)
    x = make_draws(ref["inputs"]["recipe"])
    assert digest(x) == ref["inputs"]["sha256"], "draw generator changed; regenerate fixtures"
    assert list(x.shape) == ref["inputs"]["shape"]
    if "draws" in ref["inputs"]:
        np.testing.assert_array_equal(x.ravel(), np.asarray(ref["inputs"]["draws"]))
    return ref, x, rust_outputs(x)


def test_fixture_set_is_complete():
    assert len(CASES) >= 30
    total = sum(p.stat().st_size for p in (FIXTURES / "diag").glob("*.json"))
    assert total < 400_000, "keep diag fixtures small"


def test_matches_arviz_stats(case):
    ref, _, rust = case
    for quantity, expected in ref["outputs"]["arviz"].items():
        assert_matches(oracle_for(quantity), rust[quantity], expected)


def test_matches_posterior(case):
    ref, _, rust = case
    if "posterior" not in ref["outputs"]:
        pytest.skip("fixture recorded without R posterior")
    skips = ref["outputs"]["posterior_skip"]
    compared = 0
    for quantity, expected in ref["outputs"]["posterior"].items():
        actual = rust[POSTERIOR_TO_ARVIZ.get(quantity, quantity)]
        keep = [i for i in range(len(expected)) if str(i) not in skips.get(quantity, {})]
        if not keep:
            continue  # every value differs by design; reasons are checked below
        assert_matches("diag_posterior", actual[keep], np.asarray(expected)[keep])
        compared += 1
    if compared == 0:
        pytest.skip(
            "posterior differs from arviz by design for every quantity in this case (see posterior_skip)"
        )


def test_posterior_skips_are_explained():
    for name in CASES:
        ref = load_reference("diag", name)
        for quantity, by_param in ref["outputs"].get("posterior_skip", {}).items():
            for reason in by_param.values():
                assert len(reason) > 20, (name, quantity)


def test_shapes_and_scalars():
    x = make_draws(load_reference("diag", "multi_param")["inputs"]["recipe"])
    assert isinstance(engine.rhat(x[:, :, 0]), float)
    assert engine.ess_bulk(x).shape == (x.shape[2],)
    y = x.reshape(x.shape[0], x.shape[1], 2, -1)  # (chain, draw, 2, k)
    np.testing.assert_array_equal(engine.ess_bulk(y).ravel(), engine.ess_bulk(x))
    # non-contiguous input gives the same answer
    np.testing.assert_array_equal(
        engine.rhat(np.asfortranarray(x[:, :, 1])), engine.rhat(x[:, :, 1])
    )
    with pytest.raises(ValueError):
        engine.rhat(np.zeros(10))
    with pytest.raises(ValueError):
        engine.ess_quantile(x, 1.5)
