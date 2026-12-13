"""The loss guard on the confident re-plan (queue item 5c, D678)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest


def _problem(roi_draws: np.ndarray, spend: list[float], width: list[float]):
    """A linear toy: revenue = ROI x spend, per draw, on the product's 0.5x-1.5x grid."""
    from caliper.voi.decision import Decision

    grid = Decision().grid()
    k, one = len(grid), int(np.flatnonzero(np.isclose(grid, 1.0))[0])
    cost = np.asarray(spend, float)[:, None] * grid[None, :]
    table = roi_draws[:, :, None] * cost[None]
    m = len(spend)
    return SimpleNamespace(table=table, cost=cost, allowed=[True] * (m * k),
                           status_quo=[one] * m, cap=float(sum(spend)), grid=grid,
                           plan_spend=cost[:, one], decision=SimpleNamespace(units=400),
                           roi_width=np.asarray(width, float))  # fmt: skip


def test_the_guard_never_cuts_a_channel_the_mean_plan_raises():
    """Attempt 5's failure (D664), in miniature: the channel that funds the mean plan's
    raises isn't informed, so the confident plan funds a sure channel's raise by cutting
    an unsure one the mean plan raises; in 85% of draws that swap pays, so its bad case
    looks fine, and the loss percentile alone doesn't see it."""
    from caliper.voi import gate

    n = 200
    r = np.empty((n, 3))
    r[:, 0] = 0.5  # funds the mean plan's raise, but the data hasn't informed it
    r[:, 1] = 1.5  # sure
    r[:, 2] = np.where(np.arange(n) < 170, 0.5, 8.0)  # mean 1.625: the mean plan raises it
    pb = _problem(r, [100.0, 100.0, 100.0], [0.9, 0.3, 0.3])
    chans = ["unsure_funder", "sure", "long_shot"]
    ungated = [float(pb.grid[i]) for i in gate._decide(r.mean(0)[:, None] * pb.cost, pb.cost,
                                                        pb.allowed, pb.status_quo, pb.cap, 400)]  # fmt: skip
    assert ungated[2] > 1.0  # the mean plan raises the long shot
    plain = gate.confident_plan(pb, 0.8, chans)
    assert plain["multipliers"]["long_shot"] < 1.0 < plain["multipliers"]["sure"]
    guarded = gate.confident_plan(pb, 0.8, chans, guard=(10.0, 0.05))
    assert guarded["multipliers"]["long_shot"] >= 1.0
    assert sum(guarded["spend"].values()) <= pb.cap * (1 + 1e-9)
    assert guarded["guard"]["percentile"] == 10.0


def test_a_plan_whose_bad_case_loses_too_much_is_shrunk_or_held():
    from caliper.voi import gate

    n = 200
    r = np.empty((n, 2))
    r[:, 0] = np.where(np.arange(n) < 170, 3.0, 0.7)  # pays in 85% of draws
    r[:, 1] = 1.0  # break-even: cutting it costs nothing
    pb = _problem(r, [100.0, 100.0], [0.3, 0.3])
    plain = gate.confident_plan(pb, 0.8, ["a", "b"])
    assert plain["multipliers"]["a"] == 1.5
    # at 1.5x the 10th percentile loses 0.3 x 50 = 15, over 5% of 200 = 10
    g = gate.confident_plan(pb, 0.8, ["a", "b"], guard=(10.0, 0.05))
    assert g["guard"]["action"] == "shrunk" and g["guard"]["bad_case_before"] == pytest.approx(-15)
    assert 1.0 < g["multipliers"]["a"] < 1.5
    spend = np.array([g["spend"]["a"], g["spend"]["b"]])
    gain = (r * (spend - 100.0)).sum(axis=1) - (spend - 100.0).sum()
    assert np.percentile(gain, 10) >= -10.0 and spend.sum() <= 200.0 * (1 + 1e-9)
    assert "Scaled back" in gate.sentence(g) and "1 in 10" in gate.sentence(g)
    # a tighter limit no shrink meets: today's plan, said so
    h = gate.confident_plan(pb, 0.8, ["a", "b"], guard=(10.0, 0.001))
    assert h["guard"]["action"] == "held" and not h["moves"]
    assert "isn't suggested" in gate.sentence(h) and "No change pays" not in gate.sentence(h)
    # a plan within the limit is left alone
    k = gate.confident_plan(pb, 0.8, ["a", "b"], guard=(10.0, 0.5))
    assert k["guard"]["action"] == "none" and k["multipliers"] == plain["multipliers"]


def test_the_shrink_keeps_the_cuts_that_pay_for_the_raises():
    from caliper.voi.gate import _shrunk

    assert _shrunk([7, 0, 4], [4, 4, 4], 0.75) == [6, 1, 4]  # raise 2.25 -> 2, cut 3 -> 3
    assert _shrunk([7, 0, 4], [4, 4, 4], 0.25) == [4, 3, 4]
    assert _shrunk([4, 4], [4, 4], 0.5) == [4, 4]


def test_the_options_carry_the_guard_and_old_runs_replay_without_it():
    from caliper.voi.service import Options

    o = Options(gate=0.8, loss_guard=(10.0, 0.05))
    assert Options.from_params(json.loads(json.dumps(o.to_params()))) == o
    p = o.to_params()
    assert Options.from_params({k: v for k, v in p.items() if k != "loss_guard"}).loss_guard is None
    old = {k: v for k, v in p.items() if k not in ("gate", "loss_guard")}
    assert Options.from_params(old).gate is None and Options.from_params(old).loss_guard is None
    for bad in ((0.0, 0.05), (60.0, 0.05), (10.0, -0.1)):
        with pytest.raises(ValueError, match="loss guard"):
            Options(loss_guard=bad)


def test_with_a_binding_cap_the_guard_stands_aside_and_says_so():
    from caliper.voi import gate

    n = 200
    r = np.empty((n, 2))
    r[:, 0] = np.where(np.arange(n) < 170, 3.0, 0.7)
    r[:, 1] = 1.0
    pb = _problem(r, [100.0, 100.0], [0.3, 0.3])
    pb.cap = 150.0  # below today's 200: cuts are forced
    g = gate.confident_plan(pb, 0.8, ["a", "b"], guard=(10.0, 0.05))
    assert g["guard"]["action"] == "not_applied_cap_binds"
    assert sum(g["spend"].values()) <= 150.0 * (1 + 1e-9) and g["forced"]
    assert "loss guard doesn't apply" in gate.sentence(g)


def test_a_shrink_may_drop_a_raise_and_the_words_dont_claim_a_share():
    """Raises round down and cuts round up, so a quarter of a one-step raise is no raise:
    the sentence says the plan was scaled back, not that every change kept a share."""
    from caliper.voi import gate

    n = 200
    r = np.empty((n, 2))
    r[:, 0] = np.where(np.arange(n) < 170, 3.0, -2.0)  # a risky raise
    r[:, 1] = 0.5  # a sure loss-maker: cutting it pays in every draw
    pb = _problem(r, [100.0, 100.0], [0.3, 0.3])
    g = gate.confident_plan(pb, 0.8, ["a", "b"], guard=(10.0, 0.05))
    assert g["guard"]["action"] == "shrunk"
    assert g["multipliers"]["a"] == 1.0 and g["multipliers"]["b"] < 1.0  # the raise is gone
    assert "Scaled back" in gate.sentence(g) and "% of its size" not in gate.sentence(g)


def test_a_report_without_a_guard_renders_as_before():
    """Recorded report runs replay by hash: a bundle whose gated plan has no `guard` gives
    a re-plan section with no `guard` key (the guard paragraph needs one)."""
    from caliper.brand_report import render

    gated = {"threshold": 0.8, "rule": "confident", "multipliers": {"a": 1.19, "b": 0.84},
             "spend": {"a": 119.0, "b": 84.0}, "changed": ["a", "b"], "forced": [],
             "not_informed": [], "width_unknown": [], "gain_bad_case": 5.0, "gain_mean": 9.0,
             "chance_gain": 0.9, "moves": True, "sentence": "Confident re-plan at 80%: ..."}  # fmt: skip
    bundle = {"steps": [{"step": "advice", "ok": True, "data": {
        "gated": gated, "today": {"planned_spend": {"a": 100.0, "b": 100.0}},
        "decision": {"horizon_weeks": 26}}}]}  # fmt: skip
    rp = render._replan(bundle)
    assert rp is not None and "guard" not in rp
    guard = {"percentile": 10.0, "max_loss_share": 0.05, "action": "shrunk", "kept_share": 0.5,
             "bad_case_before": -20.0}  # fmt: skip
    bundle["steps"][0]["data"]["gated"] = {**gated, "guard": guard}
    assert render._replan(bundle)["guard"] == guard


def test_the_cli_reads_the_loss_guard():
    from caliper.cli.main import _loss_guard

    assert _loss_guard("none") is None and _loss_guard(" NONE ") is None
    assert _loss_guard("10, 0.05") == (10.0, 0.05)
    with pytest.raises(ValueError):
        _loss_guard("10")
    with pytest.raises(ValueError):
        _loss_guard("ten,0.05")


def test_the_guard_is_the_default_for_new_runs():
    from caliper.voi import gate
    from caliper.voi.service import Options

    assert Options().loss_guard == gate.LOSS_GUARD == (10.0, 0.05)
    assert Options().to_params()["loss_guard"] == [10.0, 0.05]
