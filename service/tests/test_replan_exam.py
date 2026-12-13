"""The shipped re-plan against the final exam's decision (D612, D624): it asks the
registered question, on the exam's grid, and every plan it returns (ungated or gated)
stays within the budget the exam checks (`exam_decision.validate`, a 1% tolerance).

Before D624 the solver rounded each option's spend to the nearest step of the cap and
allowed `n_channels` steps of slack, so a plan of 10-13 channels could spend 2-3% over
the budget; the exam treats such a plan as invalid (the brand keeps its plan, F2)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
FE = ROOT / "bench" / "final-exam"


@pytest.fixture(scope="module")
def xdec():
    if str(FE) not in sys.path:
        sys.path.insert(0, str(FE))
    import exam_decision

    return exam_decision


def test_the_default_options_ask_the_registered_decision(xdec):
    import exam

    from caliper.voi.service import Options

    assert exam.decision_mismatch(Options()) == []
    assert exam.decision_mismatch(Options(gate=0.9)) == []
    assert exam.decision_mismatch(Options(max_multiplier=2.0)) != []


def test_the_product_grid_is_the_exam_grid(xdec):
    from caliper.voi.decision import Decision

    for hi, lo in ((1.5, 0.5), (1.5, 0.0), (4.0, 0.5), (12.6, 0.5)):
        assert np.allclose(Decision(max_multiplier=hi, min_multiplier=lo).grid(),
                           xdec.grid(hi, lo))  # fmt: skip


def _problem(xdec, rng, m: int, cap_factor: float = 1.0, plg: bool = False):
    """The exam's decision on a random plan of `m` channels, and the product's problem
    on it (the same costs and cap) with a random concave posterior revenue table."""
    from caliper.voi.decision import Decision, Problem

    plan = list(1e4 + 1e6 * rng.random(m))
    if plg:
        pb = xdec.problem([f"c{j}" for j in range(m)], plan,
                          cap_monthly=1.3 * sum(plan) / 26 / 7 * xdec.DAYS_PER_MONTH)  # fmt: skip
    else:
        pb = xdec.problem([f"c{j}" for j in range(m)], plan)
    grid = np.array(pb["grid"])
    cost = np.array(pb["cost"])
    n = 400
    roi = rng.lognormal(np.log(0.5 + 2.5 * rng.random(m)), 0.6, size=(n, m))
    sat = 0.3 + 2 * rng.random(m)
    rev = (
        roi[:, :, None]
        * (np.array(plan) / sat)[None, :, None]
        * (1 - np.exp(-sat[None, :, None] * grid[None, None, :]))
    )
    k = len(grid)
    allowed = [bool(a) for row in pb["allowed"] for a in row]
    dec = Decision(max_multiplier=grid[-1], min_multiplier=0.5)
    p = Problem(decision=dec, start=0, end=26, grid=grid, plan_spend=np.array(plan),
                cost=np.ascontiguousarray(cost), allowed=allowed, status_quo=list(pb["status_quo"]),
                cap=float(pb["cap"]) * cap_factor, table=np.ascontiguousarray(rev),
                adjustable=list(pb["adjustable"]))  # fmt: skip
    assert len(allowed) == m * k
    return pb, p


@pytest.mark.parametrize("m", [3, 8, 13, 20])
def test_every_replan_is_within_the_exam_budget(xdec, m):
    from caliper.voi import gate

    rng = np.random.default_rng(624 + m)
    chans = [f"c{j}" for j in range(m)]
    for trial in range(6):
        pb, p = _problem(xdec, rng, m, plg=trial % 3 == 2)
        ungated = [int(x) for x in p.decide()[0]]
        plans = {"ungated": {c: float(p.grid[i]) for c, i in zip(chans, ungated, strict=True)}}
        for q in (0.5, 0.9):
            plans[f"gated:{q}"] = gate.gated_plan(p, q, chans)["multipliers"]
        for name, mults in plans.items():
            choice, why = xdec.validate(pb, mults)
            assert choice is not None, (m, trial, name, why)
            # not just within the exam's tolerance: within the cap itself
            assert xdec.cost_of(pb, choice) <= pb["cap"] * (1 + 1e-9), (m, trial, name)


def _toy(width=(0.3, 0.3, 0.3)):
    """Three $100 channels on a 0.5x / 1x / 1.5x grid, a cap of today's total. Channel 0
    surely returns 2 per unit, channel 1 surely 0.5, channel 2 is a coin toss around 1."""
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    grid = np.array([0.5, 1.0, 1.5])
    cost = np.array([100.0, 100.0, 100.0])[:, None] * grid[None, :]
    n = 1000
    roi = np.stack([np.full(n, 2.0), np.full(n, 0.5), rng.normal(1.0, 1.0, n)], axis=1)
    return SimpleNamespace(table=roi[:, :, None] * cost[None], cost=cost, allowed=[True] * 9,
                           status_quo=[1, 1, 1], cap=300.0, grid=grid, plan_spend=cost[:, 1],
                           decision=SimpleNamespace(units=300),
                           roi_width=None if width is None else np.asarray(width, float))  # fmt: skip


def test_a_reallocation_funded_by_several_cuts_is_found():
    """Codex review repro: today [100, 50, 50], sure ROIs [3, 1.1, 1.1], cap $200. No
    single move or two-channel step pays (the cap blocks a raise alone; a cut alone
    loses), but growing the first channel half again, paid for by halving the other two,
    gains $95 in every draw."""
    from types import SimpleNamespace

    from caliper.voi import gate
    from caliper.voi.decision import Decision

    grid = Decision().grid()  # the exam's 0.5x-1.5x grid
    k, one = len(grid), int(np.flatnonzero(np.isclose(grid, 1.0))[0])
    cost = np.array([100.0, 50.0, 50.0])[:, None] * grid[None, :]
    roi = np.array([3.0, 1.1, 1.1])
    pb = SimpleNamespace(table=np.repeat((roi[:, None] * cost)[None], 200, axis=0), cost=cost,
                         allowed=[True] * (3 * k), status_quo=[one] * 3, cap=200.0, grid=grid,
                         plan_spend=cost[:, one], decision=SimpleNamespace(units=400),
                         roi_width=np.full(3, 0.3))  # fmt: skip
    g = gate.confident_plan(pb, 0.8, ["a", "b", "c"])
    assert g["multipliers"] == {"a": 1.5, "b": 0.5, "c": 0.5}
    assert g["gain_bad_case"] == pytest.approx(95.0) and sum(g["spend"].values()) <= 200.0
    # the funded raise alone finds it from today's plan, without the mean-optimal seed
    d = gate.gain_draws(pb.table, cost, pb.status_quo)
    x, (bad, _) = gate._ascent(d, cost, np.ones((3, k), bool), 200.0, [one] * 3, 0, 1e-6)
    assert x == [k - 1, 0, 0] and bad == pytest.approx(95.0)


def test_a_channel_whose_starting_prior_isnt_known_is_held_and_named():
    from caliper.voi import gate

    g = gate.confident_plan(_toy(width=[np.nan, 0.3, 0.3]), 0.8, ["win", "lose", "toss"])
    assert g["multipliers"]["win"] == 1.0 and g["width_unknown"] == ["win"]
    assert g["not_informed"] == [] and g["multipliers"]["lose"] == 0.5
    assert "starting assumption about them wasn't recorded" in gate.sentence(g)
    # no widths at all: nothing is known, nothing moves
    g = gate.confident_plan(_toy(width=None), 0.8, ["win", "lose", "toss"])
    assert not g["moves"] and g["width_unknown"] == ["win", "lose", "toss"]


def test_the_confident_replan_moves_what_pays_even_in_the_bad_case():
    from caliper.voi import gate

    g = gate.confident_plan(_toy(), 0.8, ["win", "lose", "toss"])
    # the sure winner grows, paid for by the sure loser; the coin toss isn't touched
    assert g["multipliers"] == {"win": 1.5, "lose": 0.5, "toss": 1.0}
    assert g["changed"] == ["win", "lose"] and g["chance_gain"] == 1.0
    assert g["gain_bad_case"] == pytest.approx(75.0)  # +100 from win, -25 from lose
    assert "earns at least 75 more" in gate.sentence(g)


def test_a_channel_the_data_hasnt_informed_isnt_moved():
    from caliper.voi import gate

    # the winner's posterior is as wide as its prior: the model is guessing about it
    g = gate.confident_plan(_toy(width=[1.0, 0.3, 0.3]), 0.8, ["win", "lose", "toss"])
    assert g["multipliers"]["win"] == 1.0 and g["not_informed"] == ["win"]
    # the loser can still be cut (it pays on its own: spend saved beats revenue lost)
    assert g["multipliers"]["lose"] == 0.5
    assert "hasn't told the model much" in gate.sentence(g)
    # nothing informed: today's plan
    g = gate.confident_plan(_toy(width=[0.9, 0.9, 0.9]), 0.8, ["win", "lose", "toss"])
    assert not g["moves"] and gate.sentence(g).startswith("Confident re-plan at 80%: keep")


def test_the_starting_prior_is_the_one_before_any_test():
    from caliper.contracts import ModelSpec
    from caliper.voi.model import starting_prior_sd

    period = {"start": "2024-01-01", "end": "2024-02-01"}
    src = {"experiment_id": "e", "period": period, "roi": 2.0, "roi_se": 0.5, "weight": 1.0}
    cal = {"periods": [period], "roi": 2.0, "roi_se": 0.5, "experiments": [src]}
    chans = [
        {"name": "a", "spend_column": "a_spend"},
        {"name": "b", "spend_column": "b_spend", "roi_prior": {"mu": 0.5, "sigma": 0.4}},
        {"name": "c", "spend_column": "c_spend", "roi_prior": {"mu": 0.7, "sigma": 0.2},
         "calibration": cal},
        {"name": "d", "spend_column": "d_spend", "roi_prior": {"mu": 0.1, "sigma": 0.7},
         "calibration": {**cal, "prior_rule": "product"}},
    ]  # fmt: skip
    spec = ModelSpec.model_validate({"kpi": "kpi", "channels": chans})
    got = starting_prior_sd(spec)
    # c's prior came from a test (Meridian's recipe) and the one before it isn't kept: unknown
    assert got[0] == 0.9 and got[1] == 0.4 and np.isnan(got[2]) and got[3] == 0.7


def test_a_binding_cap_names_only_the_cuts_and_never_raises_a_held_channel():
    from caliper.voi import gate

    pb = _toy()
    pb.cap = 280.0  # below today's 300: something must be cut
    g = gate.confident_plan(pb, 0.8, ["win", "lose", "toss"])
    assert sum(g["spend"].values()) <= 280.0
    assert g["multipliers"]["win"] == 1.5 and "win" in g["changed"] and "win" not in g["forced"]
    assert g["forced"] and all(g["multipliers"][c] < 1.0 for c in g["forced"])
    # the winner isn't informed and cutting the informed channels alone isn't enough
    pb = _toy(width=[1.0, 0.3, 0.3])
    pb.cap = 160.0
    g = gate.confident_plan(pb, 0.8, ["win", "lose", "toss"])
    assert sum(g["spend"].values()) <= 160.0 and g["multipliers"]["win"] < 1.0
    assert "win" in g["forced"] and "win" not in g["not_informed"]
