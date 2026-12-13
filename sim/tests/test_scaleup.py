"""The scale-up scenario (D236-D239): the MMM as a predictor, the update by a test, and
one world end to end."""

from __future__ import annotations

import math

import numpy as np
import pytest

from caliper_sim.lab import scaleup
from caliper_sim.lab.settings import Sampler, Settings

TINY = Settings(sampler=Sampler(chains=2, warmup=150, draws=150))


def test_adstock_is_meridians_windowed_normalised_geometric() -> None:
    rng = np.random.default_rng(0)
    x = rng.gamma(2.0, 1.0, size=(3, 30))
    alpha = np.array([0.0, 0.4, 0.9])
    w = 5
    got = scaleup.adstock(x, alpha, w)
    for n, a in enumerate(alpha):
        z = sum(a**i for i in range(w))
        for g in range(3):
            for t in range(30):
                ref = sum(a**i * x[g, t - i] for i in range(min(w, t + 1))) / z
                assert got[n, g, t] == pytest.approx(ref, rel=1e-12)


def test_update_by_reweighting_and_by_the_gaussian_rule_agree_on_a_gaussian() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(20000)
    y = 2 * x + 0.5 * rng.standard_normal(20000)
    obs, se = np.array([0.5]), np.array([1.0])
    # exact: x | obs ~ N(0.25, 0.5), so E[y | obs] = 0.5, var = 4 * 0.5 + 0.25
    cov = np.diag(se**2)
    rw, how = scaleup.update(y, x[:, None], obs, cov, min_ess=10)
    assert how["method"] == "reweight"
    ga, how = scaleup.update(y, x[:, None], obs, cov, min_ess=1e9)
    assert how["method"] == "gaussian"
    for p in (rw, ga):
        assert p[0, 0] == pytest.approx(0.5, abs=0.04)
        assert (p[2, 0] - p[1, 0]) / (2 * scaleup.Z90) == pytest.approx(math.sqrt(2.25), rel=0.04)
    none, how = scaleup.update(y, np.zeros((len(y), 0)), np.zeros(0), np.zeros((0, 0)), 0)
    assert how["method"] == "none" and none[0, 0] == pytest.approx(y.mean())


@pytest.fixture(scope="module")
def record():
    return scaleup.run_world("plg", "small", 0, s=TINY)


def test_the_predictor_reproduces_the_fits_own_contributions(record) -> None:
    assert record["self_check"]["incremental_outcome_rel_err"] < 1e-9


def test_the_target_is_reached_every_week_and_levels_report_their_spend(record) -> None:
    r = record
    assert "skipped" not in r
    t = r["truth"]["target"]
    assert t["achieved_weekly_max_rel_error"] <= scaleup.TARGET_TOLERANCE
    assert t["achieved_paid_monthly"] == pytest.approx(r["spend"]["target_monthly"], rel=0.01)
    for lab, v in r["truth"].items():
        assert v["achieved_paid_monthly"] > r["spend"]["paid_monthly_now"]
        for rows in r["approaches"].values():
            assert rows[lab]["achieved_paid_monthly"] == v["achieved_paid_monthly"]


def test_extra_spend_is_all_extra_paid_spend_including_induced_brand_search(record) -> None:
    from caliper_sim.lab.grid import WorldTask
    from caliper_sim.worlds import simulate

    r, tl = record, record["timeline"]
    start, end = tl["scale_up_start_day"], tl["scale_up_end_day"]
    n_days = end + tl["tail_days"]
    cfg = WorldTask("dev", "plg", "small", "sampled", seed=0, index=0).config()
    full = cfg.model_copy(update={"n_days": n_days})
    geos = [g.geo_id for g in cfg.geos]
    paid = [
        c for c in r["world"]["channels"] if scaleup.channel_type(c) not in scaleup.UNPAID_TYPES
    ]
    mults = np.full((end - start) // 7, 1.5)
    base = simulate(full)
    w = simulate(full, scaleup._schedule(r["world"]["scaled"], geos, start, mults, "x"))
    total = scaleup._spend_by_day(w, paid, 0, n_days) - scaleup._spend_by_day(base, paid, 0, n_days)
    t = r["truth"]["1.5x"]
    assert t["extra_spend"] == pytest.approx(total, rel=1e-9)
    assert t["iroas"] == pytest.approx(t["extra_revenue"] / total, rel=1e-9)
    # brand search follows demand, so the scale-up induces some of it
    assert t["extra_spend"] > t["extra_scaled_spend"]


def test_scale_up_truth_saturates_and_every_approach_predicts(record) -> None:
    r = record
    labels = sorted(r["truth"], key=lambda k: r["truth"][k]["achieved_paid_monthly"])
    assert labels[-1] == "target"
    truth = [r["truth"][k] for k in labels]
    gains = [t["extra_revenue"] for t in truth]
    assert all(g > 0 for g in gains) and gains == sorted(gains)
    iroas = [t["iroas"] for t in truth]
    assert iroas == sorted(iroas, reverse=True)  # more spend, less per dollar
    # the loop's later signups arrive after the scale-up ends
    assert all(t["extra_revenue"] > t["extra_revenue_in_period"] for t in truth)
    ex = [r["extrapolation"][k] for k in labels]
    assert ex == sorted(ex)
    assert {"mmm", "staged_ramp", "mmm_refit"} <= set(r["approaches"])
    for rows in r["approaches"].values():
        for row in rows.values():
            assert row["lo"] <= row["predicted"] <= row["hi"]
            assert math.isfinite(row["ratio"])
    s = scaleup.summarise([r, {"world": r["world"], "skipped": "one geo"}])
    assert s["worlds"] == 1 and s["skipped"] == 1
    assert "target" in s["by_approach"]["mmm"]
    assert s["levels"]["target"]["achieved_paid_monthly"]["median"] == pytest.approx(
        r["spend"]["target_monthly"], rel=0.01
    )


def test_a_weekly_schedule_becomes_merged_interventions() -> None:
    ivs = scaleup._schedule(["a", "b"], ["g1"], 70, np.array([2.0, 2.0, 3.0]), "x")
    got = sorted((i.channel_id, i.start_day, i.end_day, i.spend_multiplier) for i in ivs)
    assert got == [("a", 70, 84, 2.0), ("a", 84, 91, 3.0), ("b", 70, 84, 2.0), ("b", 84, 91, 3.0)]
    sp = np.ones((2, 2, 6))
    out = scaleup._scheduled(sp, [1], [0], 2, np.array([2.0, 3.0]))
    assert out[0, 1].tolist() == [1, 1, 2, 3, 1, 1]
    assert out[1, 1].tolist() == [1] * 6 and out[0, 0].tolist() == [1] * 6


def test_a_one_geo_world_is_skipped() -> None:
    r = scaleup.run_world("plg", "small", 1, s=TINY)
    assert r["skipped"] == "one geo"


def test_the_command_checks_its_inputs() -> None:
    from caliper_sim.lab import commands

    for kw, code in (
        ({"world": "nope"}, "E_LAB_BAD_WORLD"),
        ({"profile": "nope"}, "E_LAB_BAD_WORLD"),
        ({"seeds": "a-b"}, "E_LAB_BAD_SEEDS"),
        ({"target": 0.0}, "E_LAB_BAD_TARGET"),
    ):
        args = {"world": "plg", "profile": "typical", "seeds": "0", "target": 8e5} | kw
        with pytest.raises(commands.LabError) as e:
            commands.scale_up(**args)
        assert e.value.code == code
