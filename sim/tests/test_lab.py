"""The scenario lab (D210-D221): grid and seeds, scoring and pooling, the budget guard,
content-addressed storage, the frozen eval set, one real world unit end to end, and the
atlas built from it."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from caliper_sim.lab import arms, atlas, budget, commands, grid, report, score
from caliper_sim.lab.settings import DEFAULT, Sampler, Settings
from caliper_sim.lab.store import Store, task_key

# --- grid and seeds -----------------------------------------------------------------


def test_grid_covers_the_brief() -> None:
    cells = grid.world_cells()
    assert len({c[0] for c in cells if c[0] not in ("adversarial", "plg")}) == 7
    # the growth-loop business joins on the sizes it is cheap to run (D262)
    assert {c for c in cells if c[0] == "plg"} == {
        ("plg", "small", "sampled"),
        ("plg", "typical", "sampled"),
    }
    assert {c[1] for c in cells if c[0] != "adversarial"} == set(grid.PROFILES)
    assert grid.ADVERSARIAL in cells
    ids = grid.PROGRAMME_IDS
    assert len(ids) == len(set(ids)) == 25
    assert "none" in ids and "3x_big_contaminated_low" in ids


def test_dev_and_eval_seeds_never_overlap_and_are_stable() -> None:
    dev = {t.seed for t in grid.tasks("dev", 50)}
    ev = [t.seed for t in grid.tasks("eval", 50)]
    assert not dev & set(ev)
    assert all(s >= 2**31 for s in ev)
    assert ev == [t.seed for t in grid.tasks("eval", 50)]
    assert len(set(ev)) == len(ev)


def test_off_model_variant_changes_every_channel() -> None:
    t = grid.WorldTask("dev", "dtc", "typical", "off_model", seed=1, index=1)
    base = grid.WorldTask("dev", "dtc", "typical", "sampled", seed=1, index=1).config()
    cfg = t.config()
    assert cfg.world_hash() != base.world_hash()
    kind = t.off_model_kind
    if "tanh" in kind:
        assert all(c.saturation.family == "tanh" for c in cfg.channels)
    if kind == "weibull":
        assert all(c.adstock.family == "weibull_pdf" for c in cfg.channels)


# --- scoring ------------------------------------------------------------------------


def _arm(vals: dict[str, tuple[float, float, float]]) -> dict:
    return {
        c: {
            "roi": r,
            "roi_lo": lo,
            "roi_hi": hi,
            "mroi": r * 0.8,
            "mroi_lo": lo * 0.8,
            "mroi_hi": hi * 0.8,
        }
        for c, (r, lo, hi) in vals.items()
    }


def test_score_by_hand() -> None:
    truth = {
        "a": {"roi": 2.0, "mroi": 1.6},
        "b": {"roi": 0.5, "mroi": 0.4},
        "c": {"roi": 1.0, "mroi": 0.9},
    }
    arm = _arm({"a": (2.2, 1.5, 3.0), "b": (1.5, 1.2, 1.8), "c": (1.0, 0.5, 1.5)})
    s = score.score(arm, truth)
    assert s["roi_ape"] == pytest.approx(0.1)  # 0.1, 2.0, 0.0 -> median 0.1
    assert s["roi_close"] == pytest.approx(2 / 3)
    assert s["roi_coverage"] == pytest.approx(2 / 3)  # b's interval misses 0.5
    assert s["ready"] == 2 and s["ready_wrong"] == 1  # a right, b sure and wrong
    # mroi estimates 1.76, 1.2, 0.8 vs truth 1.6, 0.4, 0.9: b on the wrong side
    assert s["direction"] == pytest.approx(2 / 3)
    assert s["move_correct"] == 1.0  # from c (0.8) to a (1.76): 0.9 -> 1.6 gains
    assert s["move_regret"] == pytest.approx((1.6 - 0.4) - (1.6 - 0.9))
    assert s["top_correct"] == 1.0
    assert s["rank_spearman"] == pytest.approx(0.5)


def test_pooled_moves_a_tested_channel_towards_a_sharp_test() -> None:
    rng = np.random.default_rng(0)
    roi = np.column_stack([rng.normal(2.0, 0.5, 4000), rng.normal(1.0, 0.3, 4000)])
    mroi = roi * 0.7
    arm, info = score.pooled(["a", "b"], roi, mroi, [("a", 1.0, 0.2)], min_ess=200)
    assert info["tests_used"] == 1
    # Gaussian product: (2/0.25 + 1/0.04) / (1/0.25 + 1/0.04) = 1.138
    assert arm["a"]["roi"] == pytest.approx(1.138, abs=0.06)
    assert arm["b"]["roi"] == pytest.approx(1.0, abs=0.05)
    sharp, info = score.pooled(["a", "b"], roi, mroi, [("a", 1.0, 0.001)], min_ess=200)
    assert info["method"] == "gaussian"
    assert sharp["a"]["roi"] == pytest.approx(1.0, abs=0.01)
    none, info = score.pooled(["a", "b"], roi, mroi, [], min_ess=200)
    assert info["tests_used"] == 0 and none["a"]["roi"] == pytest.approx(2.0, abs=0.05)


def test_override_replaces_and_scales_mroi() -> None:
    base = _arm({"a": (2.0, 1.0, 3.0)})
    out = score.override(base, [("a", 1.0, 0.8, 1.2)])
    assert out["a"]["roi"] == 1.0 and out["a"]["roi_lo"] == 0.8
    assert out["a"]["mroi"] == pytest.approx(0.8)
    assert base["a"]["roi"] == 2.0  # not mutated


# --- budget -------------------------------------------------------------------------


def test_guard_refuses_past_the_cap(tmp_path) -> None:
    led = {"cap_usd": 50, "batches": [{"batch_id": "x", "measured_usd": 10.0, "actual_usd": 30.0}]}
    assert budget.spent(led) == 30.0
    left = budget.CAP_USD - 30.0
    budget.guard(left - 1.0, led)
    with pytest.raises(budget.BudgetError, match="exceed"):
        budget.guard(left + 1.0, led)


def test_unbilled_batches_count_with_the_measured_overhead() -> None:
    led = {
        "batches": [
            {"batch_id": "a", "measured_usd": 1.0, "actual_usd": 2.0, "billing_final": True},
            {"batch_id": "b", "measured_usd": 3.0, "actual_usd": None},
        ]
    }
    assert budget.overhead(led) == pytest.approx(2.0)
    assert budget.spent(led) == pytest.approx(2.0 + 6.0)


def test_cost_model_fits_measured_records() -> None:
    recs = [
        {
            "timing": {"total": 2.0 * (g * 50 * 5 * 2) ** 0.9 / 100},
            "world": {"n_geos": g, "history_weeks": 50, "n_channels": 5},
        }
        for g in (5, 10, 20, 40, 80, 160)
    ]
    m = budget.CostModel.fit(recs, 2000)
    assert m.n == 6 and m.b == pytest.approx(0.9, abs=1e-6)


def test_run_refuses_a_batch_over_the_cap(tmp_path, monkeypatch) -> None:
    from caliper_sim.lab import runner

    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path / "spend.json"))
    # spent sits a cent under whatever the cap is, so any projection is refused before an
    # app starts (a fixed $49.99 dispatched for real once the cap rose to $100, D280)
    spent = budget.CAP_USD - 0.01
    budget.save_ledger(
        {
            "cap_usd": budget.CAP_USD,
            "batches": [{"batch_id": "x", "measured_usd": 0, "actual_usd": spent}],
        }
    )
    started = []

    def no_modal():  # the guard must refuse before any app is built
        started.append(True)
        raise AssertionError("the guard let a batch past the cap through to Modal")

    monkeypatch.setattr(runner, "ModalBackend", no_modal)
    tasks = grid.tasks("dev", 1, [("dtc", "large", "sampled")])
    with pytest.raises(budget.BudgetError):
        runner.run(tasks, DEFAULT, target="modal", store=Store(tmp_path), log=lambda m: None)
    assert not started


# --- storage and the frozen set -----------------------------------------------------


def test_keys_depend_on_everything_that_determines_a_record(tmp_path) -> None:
    t = grid.tasks("dev", 1, [("qsr", "small", "sampled")])[0]
    v = {"lab": "1", "core": "x", "geo": "y", "worlds": "z", "source": "s"}
    k = task_key(t, DEFAULT, v, "Linux-x86_64")
    assert k == task_key(t, DEFAULT, v, "Linux-x86_64")
    other = Settings(sampler=Sampler(draws=10))
    assert k != task_key(t, other, v, "Linux-x86_64")
    assert k != task_key(t, DEFAULT, {**v, "core": "x2"}, "Linux-x86_64")
    assert k != task_key(t, DEFAULT, {**v, "source": "s2"}, "Linux-x86_64")
    assert k != task_key(t, DEFAULT, v, "Darwin-arm64")
    st = Store(tmp_path)
    assert not st.has(k)
    st.put(k, {"a": 1})
    assert st.has(k) and st.get(k)["key"] == k


def test_freeze_refuses_to_refreeze_and_detects_tampering(tmp_path) -> None:
    path = tmp_path / "m.json"
    out = commands.freeze(1, path=path)
    assert out["worlds"] == len(grid.world_cells())
    with pytest.raises(commands.LabError) as e:
        commands.freeze(1, path=path)
    assert e.value.code == "E_LAB_FROZEN"
    m = commands.load_manifest(path)
    assert len(commands.eval_tasks(m)) == out["worlds"]
    assert commands.eval_settings(m).settings_hash() == DEFAULT.settings_hash()
    with pytest.raises(commands.LabError) as e:
        commands.eval_settings(m, Settings(screen_trials=1))
    assert e.value.code == "E_LAB_SETTINGS_CHANGED"
    m["worlds"][0]["seed"] += 1
    with pytest.raises(commands.LabError) as e:
        commands.eval_tasks(m)
    assert e.value.code == "E_LAB_MANIFEST"


def test_calibrated_and_count_arms_run_and_none_is_pending() -> None:
    assert {"calibrated", "count"} <= set(arms.RUN)
    assert arms.pending() == {}
    assert all(arms.available().values())


# --- one world unit end to end, and an atlas from it ----------------------------------

FAST = Settings(sampler=Sampler(warmup=60, draws=60), screen_iterations=200, screen_trials=2)


@pytest.fixture(scope="module")
def record():
    from caliper_sim.lab.loop import run_world

    t = grid.WorldTask("dev", "qsr", "small", "sampled", seed=3, index=3)
    rec = run_world(t, FAST)
    rec["key"] = "k-test"
    return rec


def test_world_unit_runs_every_step(record) -> None:
    r = record
    assert r["errors"] == [], r["errors"]
    assert r["fit"]["status"] in ("ok", "refused")
    assert set(r["programmes"]) == set(grid.PROGRAMME_IDS)
    assert "screen" in r["arms"]
    assert r["arms_pending"] == {}
    assert r["truth"]["business"] and r["truth"]["estimand"]
    # every programme scores its arms against both truths
    for p in r["programmes"].values():
        for by in p["scores"].values():
            assert set(by) == {"business", "estimand"}
    json.dumps(r)  # JSON-safe


def test_tests_are_scored_against_exact_truth(record) -> None:
    ran = [x for x in record["tests"].values() if x.get("ran")]
    assert ran, "no test ran on this world"
    for x in ran:
        assert x["true_iroas"] is not None and x["true_iroas"] > 0
        assert x["methods"], x
        for m in x["methods"].values():
            assert math.isfinite(m["iroas"])


def test_estimand_truth_matches_the_generator_over_the_history() -> None:
    """The history-window ROI from the tables equals the generator's own truth when the
    world is simulated for the history alone."""
    from caliper_sim.lab.loop import _history, _truth
    from caliper_sim.worlds import simulate

    cfg = grid.WorldTask("dev", "dtc", "small", "sampled", seed=2, index=2).config()
    w = simulate(cfg)
    tr = _truth(_history(w, cfg.n_days), w, None)
    for ch in w.truth.channels:
        if ch.spend > 0:
            assert tr["estimand"][ch.channel_id]["roi"] == pytest.approx(ch.roi, rel=1e-9)


def test_atlas_and_expect_from_records(record, tmp_path) -> None:
    from caliper import expect

    recs = []
    for i, bm in enumerate(("qsr", "dtc")):
        r = json.loads(json.dumps(record))
        r["key"] = f"k{i}"
        r["task"]["business_model"] = bm
        recs.append(r)
    t = atlas.build(recs)
    assert not t["cells"].empty and not t["value"].empty
    meta = {
        "eval_manifest_hash": "0" * 64,
        "settings_hash": FAST.settings_hash(),
        "settings": json.loads(FAST.canonical_json()),
        "spend_usd": 1.23,
    }
    out = report.write(recs, tmp_path, meta)
    assert {"atlas.json", "README.md", "cells.parquet", "tests.parquet"} <= set(out["files"])
    readme = (tmp_path / "README.md").read_text()
    assert "## In plain words" in readme and "`calibrated`" in readme
    doc = json.loads((tmp_path / "atlas.json").read_text())
    got = expect.expect(
        history_days=300,
        n_geos=5,
        n_channels=4,
        kpi_type="count",
        business_model="a burger restaurant chain",
        atlas=doc,
    )
    assert got["matched"]["business_model"] == "qsr"
    assert got["matched"]["profile"] == "small"
    assert got["expectations"]["now"]["n_worlds"] == 1
    assert any("off by a median" in s for s in got["summary"])


def test_kpi_days_missing_everywhere_are_sent_as_unobserved() -> None:
    """dev marketplace/hard/off_model 1 has tracking outages in every geo. The validator
    refuses whole missing days and tells the brand to send them as observed: false; the
    lab does that (and records it) rather than dropping the world."""
    from caliper_sim.lab.loop import run_world

    t = grid.WorldTask("dev", "marketplace", "hard", "off_model", seed=1, index=1)
    rec = run_world(t, FAST)
    assert "data_refused" not in rec
    assert rec["data_fixes"] and "observed: false" in rec["data_fixes"][0]
    assert rec["world"]["kpi_unobserved_share"] > 0
    assert rec["fit"]["status"] == "ok"


def test_a_refused_world_is_recorded_not_scored() -> None:
    rec = {"task": {}, "data_refused": {"codes": ["E_X"], "message": "x"}, "key": "r"}
    assert atlas.build([rec])["scores"].empty


def test_a_calendar_running_past_today_is_moved_back_by_whole_weeks() -> None:
    """dev mobile_app/typical 28 ends after CALENDAR_END; its export is moved back by
    whole weeks so the validator accepts it whatever the day the lab runs."""
    from datetime import timedelta

    from caliper_sim.lab.loop import CALENDAR_END, _history, _load
    from caliper_sim.worlds import simulate

    cfg = grid.WorldTask("dev", "mobile_app", "typical", "sampled", seed=28, index=28).config()
    assert cfg.start_date + timedelta(days=cfg.n_days - 1) > CALENDAR_END
    w = simulate(cfg)
    ds, _, fixes = _load(_history(w, cfg.n_days))
    assert any("calendar moved back" in f for f in fixes)
    assert (ds.dates[0] - cfg.start_date).days % 7 == 0


def _same(a, b, path="") -> None:
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, float) and isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) or (
            math.isnan(a) and math.isnan(b)
        ), path
    else:
        assert a == b, path


def test_rescoring_a_record_reproduces_what_the_run_scored(record) -> None:
    """D225: `rescore.upgrade` rebuilds the screen, model, override and Gaussian-pooled
    arms from the stored estimates, regenerates the truth (no fit) and scores them as
    the run did; pooled mROI metrics are dropped."""
    from caliper_sim.lab import experiments, rescore

    old = json.loads(json.dumps(record))
    old.pop("truth_window")
    new = rescore.upgrade(old, FAST)
    assert new["truth_window"] == "history"
    _same(new["truth"], record["truth"])
    mmm = record["arms"].get("mmm")
    n_gauss = 0
    for pid, p in record["programmes"].items():
        q = new["programmes"][pid]
        for name in [*record["arms"], *(["override"] if mmm and p.get("n_planned") else [])]:
            _same(q["scores"][name], p["scores"][name], f"{pid}/{name}")
        for name in ("pooled", "pooled_sig"):
            if (p.get(f"{name}_info") or {}).get("method") not in ("gaussian", "none"):
                continue
            want = {
                by: {**m, **dict.fromkeys(rescore.MROI_METRICS)}
                for by, m in p["scores"][name].items()
            }
            _same(q["scores"][name], want, f"{pid}/{name}")
            if p[f"{name}_info"]["method"] == "gaussian":
                used = []
                for tid in p["tests"]:
                    x = record["tests"][tid]
                    m = experiments.primary(x)[1] if x.get("ran") else None
                    if m is not None and (name == "pooled" or m["significant"]):
                        used.append((x["channel"], m["iroas"], m["se"]))
                _same(rescore.gaussian_pooled(mmm, used), p["arms"][name], f"{pid}/{name}")
                n_gauss += 1
    # an already-upgraded record is left alone
    assert rescore.upgrade(new, FAST) is new
    print(f"gaussian pooled rows checked: {n_gauss}")


def test_atlas_json_records_its_set_and_expect_refuses_a_dev_atlas(record, tmp_path) -> None:
    from caliper import expect
    from caliper_sim.lab import report

    r = json.loads(json.dumps(record))
    meta = {
        "eval_manifest_hash": "dev-set",
        "settings_hash": FAST.settings_hash(),
        "settings": json.loads(FAST.canonical_json()),
        "spend_usd": 0.0,
        "set": "dev",
    }
    report.write([r], tmp_path, meta)
    doc = json.loads((tmp_path / "atlas.json").read_text())
    assert doc["set"] == "dev"
    with pytest.raises(expect.AtlasProvenanceError):
        expect.check_provenance(doc)
    assert expect.for_dataset(None, atlas=doc) is None  # never quoted to a brand


def test_tests_read_classic_methods_on_a_recent_pretest(record) -> None:
    """D234: classic TBR and trimmed match learn from the last few test-lengths only."""
    from caliper_sim.lab import experiments

    ran = [x for x in record["tests"].values() if x.get("ran")]
    assert ran
    for x in ran:
        assert x["classic_pretest_days"] == experiments.PRETEST_MULTIPLE * x["days"]


def test_tests_read_the_ratio_readout_with_a_placebo_interval(record) -> None:
    """D276: every test that ran is also read by the ratio readout, learning its ratio
    from the same recent pre-test, with a placebo interval from the history before it."""
    ran = [x for x in record["tests"].values() if x.get("ran")]
    assert ran
    with_ratio = [x for x in ran if "ratio" in x["methods"]]
    assert len(with_ratio) == len(ran)
    for x in with_ratio:
        r = x["methods"]["ratio"]
        assert r["se"] is not None and r["ci_low"] < r["iroas"] < r["ci_high"]


# --- the long-run multiplier (D235) ---------------------------------------------------


def _plg_cfg(viral_k: float = 0.4):
    from caliper_sim.worlds.business import sample

    return sample("plg", "small", 0, viral_k=viral_k).config


def test_loop_gain_is_the_generators_k_and_none_without_a_loop() -> None:
    from caliper_sim.lab import longrun
    from caliper_sim.worlds import simulate

    cfg = _plg_cfg(0.4)
    k = longrun.loop_gain(cfg)
    assert k == pytest.approx(0.4, rel=1e-9)
    loop = simulate(cfg.model_copy(update={"n_days": 120})).truth.long_run.growth_loop
    assert loop is not None and loop.gain == pytest.approx(k, rel=1e-9)
    no_loop = grid.WorldTask("dev", "dtc", "small", "sampled", seed=0, index=0).config()
    assert longrun.loop_gain(no_loop) is None
    assert longrun.loop_multiplier(no_loop, 0) is None


def test_loop_multiplier_is_seeded_unbiased_in_k_and_capped() -> None:
    from caliper_sim.lab import longrun

    cfg = _plg_cfg(0.4)
    a, b = longrun.loop_multiplier(cfg, 7), longrun.loop_multiplier(cfg, 7)
    assert a == b
    assert a["multiplier"] == pytest.approx(1 / (1 - a["k_hat"]))
    assert a["sd_log"] == pytest.approx(longrun.LOOP_K_CV * a["k_hat"] / (1 - a["k_hat"]))
    ks = np.array([longrun.loop_multiplier(cfg, s)["k_hat"] for s in range(4000)])
    assert ks.mean() == pytest.approx(0.4, rel=0.02)  # mean-unbiased in k
    assert np.log(ks / 0.4).std() == pytest.approx(longrun.LOOP_K_CV, rel=0.05)
    hi = _plg_cfg(0.7)
    assert max(longrun.loop_multiplier(hi, s)["k_hat"] for s in range(500)) <= longrun.K_HAT_MAX


def test_a_loop_world_scores_the_long_run_arm() -> None:
    from caliper_sim.lab.loop import run_world

    t = grid.WorldTask("dev", "plg", "small", "sampled", seed=0, index=0)
    rec = run_world(t, FAST)
    assert rec["errors"] == [], rec["errors"]
    lm = rec["loop_multiplier"]
    assert lm is not None and lm["long_run_multiplier"] > 1
    # a test window already sees some of the loop: its factor is below 1 / (1 - k)
    assert all(1 < m < lm["long_run_multiplier"] for m in lm["window_multiplier"].values())
    with_tests = [p for p in rec["programmes"].values() if "arms" in p]
    assert with_tests
    for p in with_tests:
        assert "pooled_lr" in p["arms"] and "pooled_lr" in p["scores"]
    assert "pooled_lr" not in rec["arms"]
