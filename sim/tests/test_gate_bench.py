"""The gated re-plan study (bench/gate/gate.py, D470-D479): the rule on a toy posterior,
the bars and the dev choice, the study's spend cap, and every committed result is what
the committed records rescore to (each world's gated plans included, from its recorded
posterior summary)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[2] / "bench"
GATE = BENCH / "gate"


@pytest.fixture(scope="module")
def gate():
    spec = importlib.util.spec_from_file_location("gate_under_test", GATE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _toy():
    """Three channels on a 0.5x / 1x / 1.5x grid, a cap of today's total. Channel 0
    surely returns 2 per unit, channel 1 surely 0.5, channel 2 is a coin toss around 1."""
    rng = np.random.default_rng(0)
    grid = np.array([0.5, 1.0, 1.5])
    cost = np.array([100.0, 100.0, 100.0])[:, None] * grid[None, :]
    n = 1000
    roi = np.stack([np.full(n, 2.0), np.full(n, 0.5), rng.normal(1.0, 1.0, n)], axis=1)
    return roi[:, :, None] * cost[None, :, :], cost, [True] * 9, [1, 1, 1], 300.0, 300


def test_channel_gate_drops_the_unsure_move_first(gate):
    table, cost, allowed, sq, cap, units = _toy()
    path = gate.elimination_path(table, cost, allowed, sq, cap, units)
    # the re-plan: up the sure channel, cut the poor one, and cut the coin toss
    assert path[0]["choice"] == [2, 0, 0]
    assert path[0]["p"]["0"] == path[0]["p"]["1"] == 1.0
    assert 0.4 < path[0]["p"]["2"] < 0.6
    # the coin toss is held first; the path ends at today's plan
    assert path[1]["choice"] == [2, 0, 1]
    assert path[-1] == {"choice": sq, "p": {}, "without": {}}
    assert gate.channel_gate(path, 0.5) == [2, 0, 0]
    assert gate.channel_gate(path, 0.9) == [2, 0, 1]
    # the plan gate is all or nothing
    p_plan = gate.plan_gain_chance(table, cost, path[0]["choice"], sq)
    assert gate.plan_gate(path[0]["choice"], sq, p_plan, 0.5) == [2, 0, 0]
    assert gate.plan_gate(path[0]["choice"], sq, p_plan, 1.01) == sq


def test_bars_and_selection(gate):
    def m(mean, se, n=20):
        return {"n": n, "mean": mean, "se": se}

    def cell(rule_vals: dict) -> dict:
        out = {}
        for r in ["ungated", *gate.FAMILY]:
            v = rule_vals.get(r, m(0.0, 1.0))
            out[r] = {"minus_status_quo": v, "minus_ungated": m(-1.0, 1.0)}
        return out

    r = "channel:0.8"
    c = cell({r: m(-3.0, 1.0)})
    assert gate.verdict(c, {"a": cell({r: m(1.0, 1.0)})}, r)["verdict"] == "passes"
    v = gate.verdict(c, {"a": cell({r: m(3.0, 1.0)})}, r)
    assert not v["b2_no_model_worse"] and v["models_worse"] == ["a"]
    assert gate.verdict(cell({r: m(-1.0, 1.0)}), {"a": cell({})}, r)["verdict"].startswith(
        "fails: not worse"
    )
    # selection: the lowest eligible mean wins; a rule with a model worse beyond 2 SE isn't
    # eligible, however good overall
    res = {
        "all": cell({"plan:0.5": m(-9.0, 1.0), "channel:0.7": m(-2.0, 1.0)}),
        "by_business_model": {"a": cell({"plan:0.5": m(5.0, 1.0)})},
    }
    sel = gate.select(res)
    assert sel["rule"] == "channel:0.7"
    assert "plan:0.5" not in sel["eligible"]


def test_the_study_cap_fails_closed(gate):
    for bad in (math.nan, math.inf, -1.0):
        with pytest.raises(SystemExit):
            gate.check_gate_cap(bad)
    assert gate.check_gate_cap(100.0) == gate.GATE_CAP_USD == 8.0
    usd_s, factor = 6.1e-5, 1.4
    one = gate.PROJECTED_S * usd_s * factor
    assert gate.admit(0.0, 10, usd_s, factor, 8.0) == pytest.approx(10 * one)
    with pytest.raises(SystemExit, match="over"):
        gate.admit(8.0 - one / 2, 1, usd_s, factor, 8.0)
    with pytest.raises(SystemExit):
        gate.admit(0.0, 1, usd_s, factor, math.nan)


TAGS = sorted(p.name for p in (GATE / "records").glob("*") if p.is_dir())


@pytest.mark.parametrize("tag", TAGS)
def test_recorded_gated_plans_follow_from_the_recorded_posterior(gate, tag):
    for r in gate.load(tag).values():
        if r.get("status") != "ok":
            continue
        post = r["posterior"]
        assert post["path"][0]["choice"] == r["plans"]["ungated"]["choice"]
        got = gate.family_choices(post, r["plans"]["ungated"]["choice"])
        for name, choice in got.items():
            assert r["plans"][name]["choice"] == choice, (r["task"], name)


RESULTS = sorted(GATE.glob("results_gate_*.json"))


@pytest.mark.parametrize("path", RESULTS, ids=[p.stem for p in RESULTS])
def test_committed_results_rescore(gate, path):
    committed = json.loads(path.read_text())
    if "worlds" in committed and "all_same" in committed:
        res = gate.drift(committed["tag"])
        assert res["all_same"]
    else:
        res = gate.analyse(committed["tag"], (committed.get("verdict") or {}).get("rule"))
        if "selection" in committed:
            res["selection"] = gate.select(res)
    assert json.loads(json.dumps(res)) == committed


def test_fresh_set_seeds_are_disjoint(gate):
    if not gate.MANIFEST.exists():
        pytest.skip("v4 isn't frozen yet")
    v4 = json.loads(gate.MANIFEST.read_text())
    seeds = {w["seed"] for w in v4["worlds"]}
    assert len(seeds) == len(v4["worlds"]) == 180
    assert min(seeds) >= 2**31
    others = {
        s for s, where in gate.ev.used_seeds().items() if where != "gate/eval_manifest_v4.json"
    }
    assert not seeds & others
    assert v4["rule"] in gate.FAMILY


def test_released_reservations_elsewhere_dont_widen_the_study_share(gate):
    """D477: the study's limit is recomputed under the ledger lock at each reservation,
    so when another batch releases a reservation, gate batches still can't pass $8."""
    from caliper_sim.lab import budget

    budget.record_batch({"batch_id": "other", "measured_usd": 0.0, "reserved_usd": 50.0})
    budget.record_batch(
        {"batch_id": "gate_old", "gate": True, "measured_usd": 0.0, "reserved_usd": 3.0}
    )
    limit = gate.gate_limit(8.0)
    budget.reserve({"batch_id": "gate_new", "gate": True}, 1.0, cap=budget.CAP_USD, limit=limit)
    with pytest.raises(budget.BudgetError):
        budget.reserve({"batch_id": "gate_x", "gate": True}, 4.5, cap=budget.CAP_USD, limit=limit)
    # the other study's reservation is released: under a cap frozen at the start
    # (50 + 8 = 58) the next chunk could take 16 worlds at $1; the share allows 5
    budget.update_batch("other", reserved_usd=0.0)
    n, _ = budget.reserve_chunk(
        "gate_new", 0.0, 16, 1.0, lambda n: 0.0, cap=budget.CAP_USD, limit=limit
    )
    assert n == 5
    with budget.locked() as led:
        assert gate.gate_spent(led) == pytest.approx(8.0)
