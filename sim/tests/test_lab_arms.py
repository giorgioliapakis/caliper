"""The atlas rerun's additions (D250-D255): the calibrated and count arms, the world's
time budget, the scenario plug-in, and extending or re-freezing the eval manifest."""

from __future__ import annotations

import json
import time
from datetime import date

import numpy as np
import pytest

from caliper_sim.lab import atlas, budget, commands, grid, loop, scenarios, score
from caliper_sim.lab.settings import DEFAULT, Calibrated, Sampler, Settings, Time

FAST = Settings(sampler=Sampler(warmup=60, draws=60), screen_iterations=200, screen_trials=2)
#: qsr/small seed 3 is a count-KPI world with geo tests that run
TASK = grid.WorldTask("dev", "qsr", "small", "sampled", seed=3, index=3)


@pytest.fixture(scope="module")
def record():
    rec = loop.run_world(TASK, FAST)
    rec["key"] = "k-arms"
    return rec


def test_count_arm_runs_on_count_worlds_and_is_scored_everywhere(record) -> None:
    r = record
    assert r["errors"] == [], r["errors"]
    assert r["world"]["kpi_type"] == "count"
    c = r["fits"]["count"]
    assert c["status"] == "ok" and c["likelihood"] == "negative_binomial"
    assert "count" in r["arms"]
    for p in r["programmes"].values():
        assert "count" in p["scores"]
    json.dumps(r)


def test_calibrated_arm_runs_on_the_listed_programmes_only(record) -> None:
    listed = set(FAST.calibrated.programmes)
    for pid, p in record["programmes"].items():
        if pid in listed:
            info = p["calibrated_info"]
            assert info["status"] == "ok", info
            assert info["calibrated_channels"]
            assert "calibrated" in p["scores"] and "calibrated" in p["arms"]
            assert set(p["scores"]["calibrated"]) == {"business", "estimand"}
        else:
            assert "calibrated" not in p["scores"]
    # 1x and 3x programmes test different channel sets: separate refits
    assert record["fits"]["calibrated_refits"] >= 2


def test_calibrated_priors_come_from_the_tests_through_calibrate(record) -> None:
    """Each calibrated channel's prior is `caliper.calibration`'s for its test's iROAS and
    the readout's 90% interval, over the whole history (D250): the default prior times
    the test's likelihood (D258), so the prior itself stays the default."""
    from caliper.calibration import DEFAULT_ROI_PRIOR, product_moments

    p = record["programmes"]["3x_big_clean_high"]
    by_ch = {}
    for tid in p["tests"]:
        t = record["tests"][tid]
        _, m = loop.experiments.primary(t)
        if t.get("ran") and m is not None:
            by_ch[t["channel"]] = m
    for c in p["calibrated_info"]["calibrated_channels"]:
        m = by_ch[c["channel"]]
        assert c["roi"] == pytest.approx(m["iroas"])
        se = (m["ci_high"] - m["ci_low"]) / (2 * 1.6448536269514722)
        assert c["roi_se"] == pytest.approx(se, rel=1e-9)
        assert (c["prior_mu"], c["prior_sigma"]) == (DEFAULT_ROI_PRIOR.mu, DEFAULT_ROI_PRIOR.sigma)
        mean, sd, _ = product_moments(DEFAULT_ROI_PRIOR, c["roi"], c["roi_se"])
        assert (c["prior_mean"], c["prior_sd"]) == pytest.approx((mean, sd))
    assert p["calibrated_info"]["prior_rule"] == "product"


def test_experiment_rows_span_the_fitted_history_so_the_mask_is_all_true() -> None:
    from caliper.calibration import calibrate, calibration_mask
    from caliper.contracts import ModelSpec
    from caliper.engines import MMMDataset

    dates = [date(2025, 1, 6), date(2025, 1, 13), date(2025, 1, 20)]
    wk = MMMDataset(
        dates=dates,
        geos=["a", "b"],
        channels=["x", "y"],
        kpi=np.ones((2, 3)),
        spend=np.ones((2, 3, 2)),
        population=np.ones(2),
    )
    test = {
        "channel": "x",
        "ran": True,
        "start_day": 400,
        "days": 56,
        "methods": {"tbr": {"iroas": 2.0, "ci_low": 1.0, "ci_high": 3.0, "se": 0.6}},
    }
    rows = loop.experiment_rows([("x|0|high|clean", test)], "kpi", wk)
    assert rows[0]["start_date"] == date(2025, 1, 6)
    assert rows[0]["end_date"] == date(2025, 1, 26)
    spec = ModelSpec.model_validate(
        {
            "kpi": "kpi",
            "channels": [{"name": "x", "spend_column": "x"}, {"name": "y", "spend_column": "y"}],
        }
    )
    out, rep = calibrate(spec, wk, rows, {"name": "kpi", "is_revenue": True})
    assert [c.channel for c in rep.channels] == ["x"] and not rep.skipped
    assert all(calibration_mask(out, dates))
    # no interval: no row
    bad = {**test, "methods": {"tbr": {"iroas": 2.0, "ci_low": None, "ci_high": None}}}
    assert loop.experiment_rows([("t", bad)], "kpi", wk) == []


def test_large_worlds_past_the_index_skip_the_extra_fits() -> None:
    big = grid.WorldTask("eval", "dtc", "large", "sampled", seed=1, index=7)
    first = grid.WorldTask("eval", "dtc", "large", "sampled", seed=1, index=4)
    small = grid.WorldTask("eval", "dtc", "small", "sampled", seed=1, index=19)
    five = DEFAULT.model_copy(update={"extra_fits_large_max_index": 5})
    assert not loop.extra_fits_allowed(big, five)
    assert loop.extra_fits_allowed(first, five)
    assert not loop.extra_fits_allowed(first, DEFAULT)  # default: no large world (D252)
    assert loop.extra_fits_allowed(small, DEFAULT)
    assert budget.fits_planned(big, five) == 1
    n_cal = len(DEFAULT.calibrated.programmes)
    assert budget.fits_planned(first, five) == 1 + n_cal  # dtc: revenue KPI, no count fit


def test_the_cost_model_counts_fits_and_ignores_other_samplers() -> None:
    from caliper_sim.lab import runner
    from caliper_sim.lab.store import Store

    class Mem(Store):
        def __init__(self, recs):
            self.recs = recs

        def all(self):
            yield from self.recs

    world = {"n_geos": 10, "history_weeks": 50, "n_channels": 5}
    one = {"world": world, "timing": {"total": 10.0}, "fits": {}, "sampler": {"x": 1}}
    recs = [
        {
            "world": {**world, "n_geos": g},
            "timing": {"total": g * k},
            "fits": {"calibrated_refits": k - 1},
            "sampler": DEFAULT.sampler.model_dump(),
        }
        for g in (5, 10, 20, 40)
        for k in (1, 2)
    ]
    m = runner.cost_model(DEFAULT, Mem([*recs, one]))
    assert m.n == len(recs) and m.b == pytest.approx(1.0, abs=1e-9)
    assert budget.fits_run(recs[1]) == 2


# --- the time budget ----------------------------------------------------------------


def test_a_fit_past_its_deadline_is_too_slow_not_lost() -> None:
    """In deadline mode the fit runs in a child process stopped at the deadline (D253)."""
    t = grid.WorldTask("dev", "qsr", "small", "sampled", seed=3, index=3)
    from caliper_sim.worlds import simulate

    world = simulate(t.config())
    ds, _, _ = loop._load(world)
    (spec, wk), _ = loop._prepare(ds, FAST, 1)
    t0 = time.perf_counter()
    out = loop._run_fit(spec, wk, 0.05)  # a child can't even import in 50 ms
    assert out["status"] == "too_slow" and time.perf_counter() - t0 < 30
    ok = loop._run_fit(spec, wk, 300.0)
    assert ok["status"] == "ok" and ok["_roi"].shape[1] == len(spec.channels)
    assert loop._run_fit(spec, wk, 0.0)["status"] == "too_slow"


def test_the_clock_only_binds_big_worlds_and_leaves_room_for_the_tests() -> None:
    s = Settings(time=Time(world_budget_s=100.0, experiments_reserve_s=20.0, deadline_min_size=10))

    class W:
        def __init__(self, g, t, c):
            self.geos, self.dates, self.channels = [0] * g, [0] * t, [0] * c

    start = time.perf_counter() - 50.0  # 50 s used
    small = loop.Clock(s, start, W(1, 2, 3))
    assert not small.on and small.deadline(20.0) is None and small.room_for(1e9)
    big = loop.Clock(s, start, W(2, 3, 4))
    assert big.on
    assert big.deadline(20.0) == pytest.approx(30.0, abs=1.0)
    assert big.room_for(30.0) and not big.room_for(30.0, reserve=20.0)  # 50 + 20 + 1.25 x 30


def test_a_too_slow_main_fit_keeps_the_record() -> None:
    s = FAST.model_copy(
        update={"time": Time(world_budget_s=0.0, experiments_reserve_s=0.0, deadline_min_size=1)}
    )
    r = loop.run_world(TASK, s)
    assert r["fit"]["status"] == "too_slow"
    assert "mmm" not in r["arms"] and "screen" in r["arms"]
    assert r["programmes"]["3x_big_clean_high"]["scores"]["screen"]
    assert r["tests"] and not r["fits"].get("count")
    w = atlas.build([{**r, "key": "slow"}])["worlds"]
    assert atlas.convergence(w)["too_slow"].iloc[0] == 1.0


# --- the scenario plug-in -----------------------------------------------------------


class _Double:
    """A toy scenario: every channel's ROI is twice the model's, against its own truth."""

    name = "toy"

    def applies(self, task) -> bool:
        return task.business_model == "qsr"

    def run(self, ctx):
        arm = {c: {**v, "roi": 2 * v["roi"]} for c, v in ctx.arms["mmm"].items()}
        truth = {
            k: {c: {"roi": 2 * v["roi"], "mroi": v.get("mroi")} for c, v in tr.items()}
            for k, tr in ctx.truth.items()
            if k in ("business", "estimand")
        }
        return scenarios.ScenarioResult(arms={"mmm_x2": arm}, truth=truth, info={"n": 1})


def test_a_scenario_is_scored_and_flattened_but_not_paired(record) -> None:
    ctx = scenarios.Context(
        task=TASK,
        settings=FAST,
        config=None,
        world=None,
        n_hist=0,
        dataset=None,
        kpi_def=None,
        truth=record["truth"],
        arms=record["arms"],
        fit=None,
        draws=None,
        extra_fits=False,
    )
    errs: list[str] = []
    out = scenarios.run_all(ctx, errs, which=[_Double()])
    assert not errs
    sc = out["toy"]
    assert sc["paired"] is False
    # doubling both the estimate and the truth leaves the relative error unchanged
    mmm = score.score(record["arms"]["mmm"], record["truth"]["business"], FAST.close)
    assert sc["scores"]["mmm_x2"]["business"]["roi_ape"] == pytest.approx(mmm["roi_ape"])
    assert ctx.refit(None)["status"] == "skipped"

    class Boom(_Double):
        def run(self, ctx):
            raise RuntimeError("nope")

    assert "error" in scenarios.run_all(ctx, errs, which=[Boom()])["toy"] and errs
    t = atlas.build([{**record, "scenarios": out}])
    s = t["scores"]
    assert set(s[s["programme"] == "scenario:toy"]["arm"]) == {"mmm_x2"}
    assert not t["value"]["programme"].str.startswith("scenario:").any()
    assert atlas.programme_label("scenario:toy") == "scenario toy"


def test_new_arms_flow_into_the_atlas_with_their_own_convergence(record) -> None:
    t = atlas.build([record])
    s = t["scores"]
    cal = s[(s["arm"] == "calibrated")]
    assert set(cal["programme"]) == set(FAST.calibrated.programmes)
    assert cal["arm_converged"].notna().all()
    assert set(s[s["arm"] == "count"]["programme"]) == set(grid.PROGRAMME_IDS)
    v = t["value"]
    assert ((v["arm"] == "calibrated") & (v["programme"] == "3x_big_clean_high")).any()
    assert t["worlds"]["count_status"].iloc[0] == "ok"


# --- the manifest: re-freeze and extend ---------------------------------------------


def test_refreeze_keeps_every_world_and_records_why(tmp_path) -> None:
    path = tmp_path / "m.json"
    v1 = commands.freeze(1, s=FAST, path=path)
    m1 = commands.load_manifest(path)
    with pytest.raises(commands.LabError) as e:
        commands.freeze(1, s=DEFAULT, path=path, force=True)
    assert e.value.code == "E_LAB_FREEZE_REASON"
    v2 = commands.freeze(1, s=DEFAULT, path=path, force=True, reason="D255: test")
    m2 = commands.load_manifest(path)
    assert v2["manifest_version"] == "2" and v1["manifest_version"] == "1"
    assert m2["worlds"] == m1["worlds"]
    assert m2["history"][-1]["manifest_hash"] == m1["manifest_hash"]
    assert m2["settings_hash"] == DEFAULT.settings_hash() != m1["settings_hash"]
    assert m2["scenarios"] == scenarios.names()
    assert len(commands.eval_tasks(m2)) == len(m2["worlds"])


def test_extend_adds_new_cells_and_scenarios_without_touching_frozen_ones(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "m.json"
    commands.freeze(2, s=DEFAULT, path=path)
    m1 = commands.load_manifest(path)
    with pytest.raises(commands.LabError) as e:
        commands.extend(path=path, reason="nothing new")
    assert e.value.code == "E_LAB_NOTHING_TO_EXTEND"
    # a new business-model cell (here: a second adversarial-built cell) and a scenario
    extra = grid.ExtraCell("plg_like", "typical", build="caliper_sim.lab.grid:_adversarial")
    monkeypatch.setattr(grid, "EXTRA_CELLS", (*grid.EXTRA_CELLS, extra))
    monkeypatch.setattr(scenarios, "SCENARIOS", (*scenarios.SCENARIOS, _Double()))
    m_now = commands.load_manifest(path)
    with pytest.raises(commands.LabError) as e:
        commands.eval_tasks(m_now)
    assert e.value.code == "E_LAB_SCENARIOS_CHANGED"
    with pytest.raises(commands.LabError) as e:
        commands.extend(path=path, s=FAST, reason="x")
    assert e.value.code == "E_LAB_SETTINGS_CHANGED"
    out = commands.extend(path=path, reason="D255: PLG cell and the toy scenario")
    assert out["added_cells"] == ["plg_like/typical/sampled"] and out["added_worlds"] == 2
    assert out["added_scenarios"] == ["toy"]
    m2 = commands.load_manifest(path)
    assert m2["worlds"][: len(m1["worlds"])] == m1["worlds"]
    assert m2["settings_hash"] == m1["settings_hash"] and m2["manifest_version"] == "2"
    tasks = commands.eval_tasks(m2)
    assert sum(t.business_model == "plg_like" for t in tasks) == 2
    # the new cell's seeds come from the same salt, disjoint from the dev seeds
    assert all(t.seed >= 2**31 for t in tasks)
    m2["scenarios"] = []
    with pytest.raises(commands.LabError) as e:
        commands.eval_tasks(m2)
    assert e.value.code == "E_LAB_MANIFEST"  # the scenario list is part of the hash


def test_settings_reject_programmes_without_tests() -> None:
    with pytest.raises(ValueError):
        Calibrated(programmes=("none",))
    with pytest.raises(ValueError):
        Calibrated(programmes=("5x_big_clean_high",))


def test_a_count_fit_with_no_starting_point_is_an_outcome(monkeypatch) -> None:
    def boom(main, s):
        raise RuntimeError("could not find a finite starting point in 100 tries")

    monkeypatch.setattr(loop, "count_arm", boom)
    s = FAST.model_copy(update={"calibrated": Calibrated(programmes=("1x_big_clean_high",))})
    r = loop.run_world(TASK, s)
    assert r["fits"]["count"]["status"] == "init_failed"
    assert r["errors"] == [] and "count" not in r["arms"]


def test_a_scenario_only_extend_appends_no_worlds(tmp_path, monkeypatch) -> None:
    """Codex review: an empty `new_cells` used to read as every cell (1,140 -> 2,280)."""
    assert grid.tasks("eval", 1, []) == []
    path = tmp_path / "m.json"
    commands.freeze(1, s=DEFAULT, path=path)
    m1 = commands.load_manifest(path)
    monkeypatch.setattr(scenarios, "SCENARIOS", (*scenarios.SCENARIOS, _Double()))
    out = commands.extend(path=path, reason="D255: scenario only")
    assert out["added_worlds"] == 0 and out["added_cells"] == []
    m2 = commands.load_manifest(path)
    assert m2["worlds"] == m1["worlds"] and m2["scenarios"] == [*m1["scenarios"], "toy"]


def _scores(rows: list[dict]):
    import pandas as pd

    base = {
        "business_model": "dtc",
        "profile": "small",
        "variant": "sampled",
        "truth": "business",
        "paired": True,
        "n_run": 3,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def test_subsets_filter_each_arm_on_its_own_fit_and_pairs_need_both() -> None:
    """Codex review: a count or calibrated row qualifies on its own refit's diagnostics,
    and a paired difference needs the arm's fit and the no-test MMM's to qualify."""
    m = {
        "roi_ape": 0.0,
        "roi_coverage": 1.0,
        "direction": 1.0,
        "move_correct": 1.0,
        "rank_spearman": 1.0,
        "move_regret": 0.0,
    }
    rows = []
    # w1: main fit mixed, calibrated refit not; w2: main not, calibrated refit mixed;
    # w3: both mixed
    for key, main_ok, cal_ok in (("w1", True, False), ("w2", False, True), ("w3", True, True)):
        rows.append(
            {
                **m,
                "key": key,
                "programme": "none",
                "arm": "mmm",
                "roi_ape": 0.5,
                "converged": main_ok,
                "mixed": main_ok,
            }
        )
        rows.append(
            {
                **m,
                "key": key,
                "programme": "3x_big_clean_high",
                "arm": "pooled",
                "roi_ape": 0.3,
                "converged": main_ok,
                "mixed": main_ok,
            }
        )
        rows.append(
            {
                **m,
                "key": key,
                "programme": "3x_big_clean_high",
                "arm": "calibrated",
                "roi_ape": 0.2,
                "converged": cal_ok,
                "mixed": cal_ok,
            }
        )
    v = atlas.value(_scores(rows))

    def n(arm, subset):
        r = v[(v["arm"] == arm) & (v["subset"] == subset)]
        return int(r["n_worlds"].iloc[0]) if len(r) else 0

    assert n("calibrated", "all") == 3 and n("pooled", "all") == 3
    # calibrated: w2's refit mixed but its no-test fit didn't, w1 the reverse: only w3
    assert n("calibrated", "mixed") == 1
    assert n("pooled", "mixed") == 2  # w1, w3


def test_calibrated_vs_pooled_is_paired_on_the_same_brands() -> None:
    """Codex review: the report compared different cohorts (16 vs 19 brands)."""
    from caliper_sim.lab import report

    rows = []
    for i in range(5):
        key = f"w{i}"
        rows.append({"key": key, "programme": "none", "arm": "mmm", "roi_ape": 0.5})
        rows.append(
            {
                "key": key,
                "programme": "3x_big_clean_high",
                "arm": "pooled",
                "roi_ape": 0.4 - 0.01 * i,
            }
        )
        if i < 3:  # calibrated refit only on three brands
            rows.append(
                {
                    "key": key,
                    "programme": "3x_big_clean_high",
                    "arm": "calibrated",
                    "roi_ape": 0.3 - 0.02 * i,
                }
            )
    d, se, n, d_cal, d_pool = report.paired_arms(
        _scores(rows), "3x_big_clean_high", "calibrated", "pooled"
    )
    assert n == 3
    diffs = np.array([(0.3 - 0.02 * i) - (0.4 - 0.01 * i) for i in range(3)])
    assert d == pytest.approx(diffs.mean())
    assert se == pytest.approx(diffs.std(ddof=1) / np.sqrt(3))
    assert d_pool == pytest.approx(np.mean([0.4 - 0.01 * i - 0.5 for i in range(3)]))
    assert d_cal - d_pool == pytest.approx(d)


def test_refused_and_too_slow_are_separate_shares() -> None:
    import pandas as pd

    from caliper_sim.lab import report

    w = pd.DataFrame({"fit_status": ["ok", "ok", "too_slow", "refused", "error", "ok", "ok", "ok"]})
    refused, slow = report.fit_shares(w)
    assert refused == pytest.approx(2 / 8) and slow == pytest.approx(1 / 8)
    assert report.fit_shares(w.iloc[0:0]) == (None, None)


def test_a_fresh_set_draws_new_seeds_disjoint_from_retired_ones(tmp_path, monkeypatch) -> None:
    """D259: a fresh eval set comes from a new salt; its seeds are disjoint from the
    retired set's and dev's, the retired salt is recorded, and reusing it is refused."""
    path = tmp_path / "m.json"
    monkeypatch.setattr(grid, "EVAL_SALT", "caliper-atlas-eval/v1")
    commands.freeze(2, s=DEFAULT, path=path)
    m1 = commands.load_manifest(path)
    with pytest.raises(commands.LabError) as e:  # same salt: not a fresh set
        commands.freeze(2, s=DEFAULT, path=path, force=True, reason="D259", fresh=True)
    assert e.value.code == "E_LAB_SALT_REUSED"
    monkeypatch.setattr(grid, "EVAL_SALT", "caliper-atlas-eval/v2")
    # a plain re-freeze keeps the frozen salt and worlds
    commands.freeze(2, s=DEFAULT, path=path, force=True, reason="D255: settings")
    m2 = commands.load_manifest(path)
    assert m2["salt"] == "caliper-atlas-eval/v1" and m2["worlds"] == m1["worlds"]
    commands.freeze(2, s=DEFAULT, path=path, force=True, reason="D259: fresh", fresh=True)
    m3 = commands.load_manifest(path)
    assert m3["manifest_version"] == "3" and m3["salt"] == "caliper-atlas-eval/v2"
    assert m3["retired_salts"] == ["caliper-atlas-eval/v1"]
    assert m3["history"][-1]["fresh"] and m3["history"][-1]["salt"] == "caliper-atlas-eval/v1"
    cells = lambda m: [(w["business_model"], w["profile"], w["variant"]) for w in m["worlds"]]  # noqa: E731
    assert cells(m3) == cells(m1)  # same cells and counts
    old, new = {w["seed"] for w in m1["worlds"]}, {w["seed"] for w in m3["worlds"]}
    assert not old & new and min(new) >= 2**31 and len(new) == len(m3["worlds"])
    assert len(commands.eval_tasks(m3)) == len(m3["worlds"])
    # extending a fresh set draws the new cell from its own salt
    extra = grid.ExtraCell("plg_like", "typical", build="caliper_sim.lab.grid:_adversarial")
    monkeypatch.setattr(grid, "EXTRA_CELLS", (*grid.EXTRA_CELLS, extra))
    commands.extend(path=path, reason="D259: new cell")
    m4 = commands.load_manifest(path)
    plg = [w for w in m4["worlds"] if w["business_model"] == "plg_like"]
    cell = ("plg_like", "typical", "sampled")
    assert [w["seed"] for w in plg] == [
        grid.seed_for("eval", cell, i, "caliper-atlas-eval/v2") for i in range(2)
    ]
    # and the retired salt can't come back
    monkeypatch.setattr(grid, "EVAL_SALT", "caliper-atlas-eval/v1")
    with pytest.raises(commands.LabError) as e:
        commands.freeze(2, s=DEFAULT, path=path, force=True, reason="x", fresh=True)
    assert e.value.code == "E_LAB_SALT_REUSED"


def test_scale_up_runs_on_plg_worlds_and_is_summarised() -> None:
    """D262: the scale-up scenario is wired as a plug-in on growth-loop worlds, its fits
    are counted for the cost model, and the atlas summarises it."""
    assert scenarios.names() == ["scale_up"]
    plg = grid.WorldTask("dev", "plg", "small", "sampled", seed=0, index=0)
    dtc = grid.WorldTask("dev", "dtc", "small", "sampled", seed=0, index=0)
    su = scenarios.SCENARIOS[0]
    assert su.applies(plg) and not su.applies(dtc)
    assert budget.fits_planned(plg, FAST) == budget.fits_planned(dtc, FAST) + 1 + su.n_fits
    r = loop.run_world(plg, FAST)
    info = r["scenarios"]["scale_up"]["info"]
    assert info["status"] == "ok" and info["record"]["approaches"]["mmm"]["target"]["true"]
    assert budget.fits_run(r) == budget.fits_planned(plg, FAST)
    assert "pooled_lr" in r["programmes"]["3x_big_clean_high"]["scores"]
    t = atlas.build([{**r, "key": "k"}])
    assert t["scale_up"]["status"] == {"ok": 1} and "mmm" in t["scale_up"]["by_approach"]
    assert "scale_up" not in {p.split(":")[-1] for p in t["scores"]["programme"]}


def test_a_job_past_its_deadline_is_stopped() -> None:
    with pytest.raises(loop.TooSlowError):
        loop.run_with_deadline(time.sleep, (30,), 1.0)
    with pytest.raises(loop.TooSlowError):
        loop.run_with_deadline(time.sleep, (0,), 0.0)
    assert loop.run_with_deadline(abs, (-2,), None) == 2


def test_scale_up_fits_keep_the_world_deadline_and_what_finished() -> None:
    """Codex review (D263): the scale-up's fits get what is left of the world's budget;
    past it the approaches that needed the fit are too slow and the rest is kept."""
    from caliper_sim.lab import scaleup

    task = grid.WorldTask("dev", "plg", "small", "sampled", seed=0, index=0)
    calls = []

    def first_only():  # time for the first fit, none after it
        calls.append(1)
        return None if len(calls) == 1 else 0.0

    rec = scaleup.run_task(task, FAST, deadline=first_only)
    st = rec["approach_status"]
    assert st["mmm"] == "ok" and "target" in rec["approaches"]["mmm"]
    assert st["staged_ramp"] == st["mmm_refit"] == "too_slow"
    assert set(rec["too_slow"]) == {"staged_ramp", "mmm_refit"}
    assert len(calls) == 3
    none_left = scaleup.run_task(task, FAST, deadline=lambda: 0.0)
    assert none_left["approaches"] == {}
    assert set(none_left["approach_status"].values()) == {"too_slow"}
    assert "truth" in none_left  # the simulated truth is kept


def test_a_failed_scenario_is_counted_and_reported() -> None:
    """Codex review (D263): a scenario that raises gets a record with a status, so the
    atlas counts it and the report says so."""

    from caliper_sim.lab import report

    class Boom:
        name = "scale_up"

        def applies(self, task):
            return True

        def run(self, ctx):
            raise RuntimeError("boom")

    errs: list[str] = []
    out = scenarios.run_all(
        scenarios.Context(
            task=None,
            settings=DEFAULT,
            config=None,
            world=None,
            n_hist=0,
            dataset=None,
            kpi_def=None,
            truth={},
            arms={},
            fit=None,
            draws=None,
            extra_fits=False,
        ),
        errs,
        which=[Boom()],
    )
    assert out["scale_up"]["info"]["status"] == "error" and errs
    ok = {"info": {"status": "too_slow", "approach_status": {"mmm": "too_slow"}}}
    su = atlas.scale_up(
        [{"key": "a", "scenarios": out}, {"key": "b", "scenarios": {"scale_up": ok}}]
    )
    assert su["status"] == {"error": 1, "too_slow": 1}
    assert su["errors"][0]["key"] == "a" and "boom" in su["errors"][0]["error"]
    assert su["approach_status"] == {"mmm": {"too_slow": 1}}
    lines = report.scale_up_lines(su)
    assert len(lines) == 1 and "1 error" in lines[0] and "1 too slow" in lines[0]
    assert "`mmm` 1" in lines[0]
