"""The channel-bias study (bench/channel-bias, D520-D529): the committed results rescore
from the committed records, the worlds differ between levels only in how capture spend
follows demand, the decision rule and verdicts are D520's, the $12 study cap holds in the
shared ledger, and every engine gets the same failure policy. Nothing here reaches Modal."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from caliper_sim.lab import budget

BENCH = Path(__file__).resolve().parents[2] / "bench" / "channel-bias"


def _load(name: str):
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cb():
    return _load("chanbias")


@pytest.fixture(scope="module")
def rp(cb):  # noqa: ARG001 - chanbias first: report imports it
    return _load("report")


@pytest.fixture(scope="module")
def W(cb):  # noqa: ARG001, N802
    return _load("worlds")


def _close(a, b, path="") -> None:
    """Equal, with floats to 1e-9 relative (JSON round trips)."""
    if isinstance(a, dict):
        assert set(a) == set(b), f"{path}: keys {set(a) ^ set(b)}"
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            _close(u, v, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None, f"{path}: {a} != {b}"
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a} != {b}"


# --- the committed results ------------------------------------------------------------------


@pytest.mark.parametrize("set_", ["eval", "eval2", "dev"])
def test_committed_results_rescore_from_committed_records(cb, rp, set_):
    from caliper_sim.lab import loop

    committed = json.loads(rp.results_path(set_).read_text())
    committed.pop("generated")
    fresh = json.loads(json.dumps(loop._clean(rp.build_results(cb.RECORDS / set_))))
    _close(fresh, committed)


def test_the_committed_verdicts_follow_the_rule(rp):
    r = json.loads(rp.results_path("eval").read_text())
    p = r["pooled"]["business"]
    for e, v in r["verdicts"].items():
        if "1" in p[e]["levels"]:
            assert v["H1_premium_at_L1"]["side"] == rp.side(p[e]["levels"]["1"]["premium"])
            assert v["H3_wrong_shift_at_L1"]["side"] == rp.side(p[e]["levels"]["1"]["wrong_shift"])
        if "L2-L0" in p[e]["dose"]:
            assert v["H2_dose_L2_minus_L0"]["side"] == rp.side(p[e]["dose"]["L2-L0"]["premium"])
    # every business model and both profiles are in the compared set
    models = {w["business_model"] for w in r["worlds"]}
    assert models == {
        "b2b",
        "dtc",
        "marketplace",
        "mobile_app",
        "omnichannel",
        "plg",
        "qsr",
        "saas",
    }
    assert {w["profile"] for w in r["worlds"]} == {"small", "typical"}


def test_the_eval_manifest_is_frozen_disjoint_and_unchanged(cb):
    m = json.loads(cb.MANIFEST.read_text())
    h = m.pop("manifest_hash")
    assert cb._hash(m) == h
    seeds = [w["seed"] for w in m["worlds"]]
    assert len(set(seeds)) == len(seeds) == 48
    assert all(s >= 2**31 for s in seeds)
    others = {s: p for s, p in cb.used_seeds().items() if not p.startswith("bench/channel-bias/")}
    assert not set(seeds) & set(others)
    # each world still builds to the frozen config at every level (two spot checks)
    for w in m["worlds"][:2]:
        for lv, wh in w["world_hashes"].items():
            cfg = cb.level_inputs(
                w["business_model"], w["profile"], w["seed"], int(lv), cb.COMMITTED_RESPONSE
            )[0]
            assert cfg.world_hash() == wh


def test_the_replication_manifest_is_frozen_fresh_and_frozen_curved(cb):
    """D528: the Caliper-only replication's worlds are fixed, disjoint from every other
    committed manifest (the first chanbias eval included), and built with frozen curves."""
    m = json.loads(cb.MANIFEST_V2.read_text())
    h = m.pop("manifest_hash")
    assert cb._hash(m) == h
    assert m["response"] == "frozen" and m["salt"] == cb.EVAL_SETS["eval2"][0]
    seeds = [w["seed"] for w in m["worlds"]]
    assert len(set(seeds)) == len(seeds) == 48
    assert all(s >= 2**31 for s in seeds)
    others = {
        s: p for s, p in cb.used_seeds().items() if p != "bench/channel-bias/eval2_manifest.json"
    }
    assert not set(seeds) & set(others)
    w = m["worlds"][0]
    for lv, wh in w["world_hashes"].items():
        cfg = cb.level_inputs(w["business_model"], w["profile"], w["seed"], int(lv), "frozen")[0]
        assert cfg.world_hash() == wh


# --- the worlds -------------------------------------------------------------------------------


def test_levels_differ_only_in_how_capture_spend_follows_demand(W):
    a, types = W.build("dtc", "typical", 300, 0)
    b, _ = W.build("dtc", "typical", 300, 2)
    cap = {c for c, t in types.items() if t in W.CAPTURE}
    cre = {c for c, t in types.items() if t in W.CREATION}
    assert cap and cre
    assert a.halos == []
    assert {(h.source, h.target) for h in b.halos} == {(s, t) for s in cre for t in cap}
    assert math.isclose(
        sum(h.strength for h in b.halos if h.target in cap), W.LEVELS[2][1] * len(cap)
    )
    da, db = a.model_dump(), b.model_dump()
    for ca, cb_ in zip(da["channels"], db["channels"], strict=True):
        assert ca["response_policy"] is None
        if ca["channel_id"] in cap:
            # the response is resolved on the level-0 plan (D527)
            assert cb_.pop("response_policy") == ca["spend_policy"]
            assert ca["spend_policy"]["params"]["elasticity"] == 0.0
            assert cb_["spend_policy"]["params"]["elasticity"] == 2.0
            ca["spend_policy"]["params"].pop("elasticity")
            cb_["spend_policy"]["params"].pop("elasticity")
        else:
            assert cb_.pop("response_policy") is None
        ca.pop("response_policy")
        assert ca == cb_
    for k in ("halos", "world_id", "channels"):
        da.pop(k)
        db.pop(k)
    assert da == db


def _contributions(cfg) -> dict[str, float]:
    from caliper_sim.worlds import simulate

    c = simulate(cfg).contributions.to_pandas()
    return c.groupby("channel_id")["value"].sum().to_dict()


def _at_level0_spend(cfg, types, W):  # noqa: N803
    """`cfg` with its capture channels planned as at level 0 (no demand-following, no
    halos), whatever their response is resolved on."""
    d = cfg.model_dump()
    d["halos"] = []
    for c in d["channels"]:
        if types[c["channel_id"]] in W.CAPTURE:
            c["spend_policy"]["params"]["elasticity"] = 0.0
    return type(cfg).model_validate(d)


def test_frozen_levels_keep_the_response_curves(W):
    """D527: with the same spend, every channel contributes the same at every level once
    the response is frozen; resolved on the level's own plan it doesn't."""
    a, types = W.build("dtc", "small", 300, 0)
    base = _contributions(a)
    for lv in (1, 2):
        frozen, _ = W.build("dtc", "small", 300, lv, "frozen")
        got = _contributions(_at_level0_spend(frozen, types, W))
        assert set(got) == set(base)
        for c, v in base.items():
            assert math.isclose(got[c], v, rel_tol=1e-12, abs_tol=1e-9), (lv, c)
    # the drift D527 measured: the response resolved on the level-2 plan
    drifting, _ = W.build("dtc", "small", 300, 2, "drifting")
    d = drifting.model_dump()
    d["halos"] = []
    for c in d["channels"]:
        if types[c["channel_id"]] in W.CAPTURE:
            c["response_policy"] = {
                **c["spend_policy"],
                "params": dict(c["spend_policy"]["params"]),
            }
            c["spend_policy"]["params"]["elasticity"] = 0.0
    moved = _contributions(type(drifting).model_validate(d))
    cap = [c for c, t in types.items() if t in W.CAPTURE and base.get(c, 0) > 0]
    assert any(abs(moved[c] / base[c] - 1) > 1e-3 for c in cap)


def test_frozen_capture_spend_still_follows_demand(W):
    """Freezing the curves doesn't undo the manipulation: the level-2 plan differs."""
    from caliper_sim.worlds import simulate

    a, types = W.build("dtc", "small", 300, 0)
    b, _ = W.build("dtc", "small", 300, 2)
    cap = [c for c, t in types.items() if t in W.CAPTURE]
    ma, mb = simulate(a).media.to_pandas(), simulate(b).media.to_pandas()
    sa = ma[ma.channel_id.isin(cap)].groupby("date")["spend"].sum()
    sb = mb[mb.channel_id.isin(cap)].groupby("date")["spend"].sum()
    assert not np.allclose(sa.values, sb.values)


def test_no_channel_chases_demand_by_chance(W):
    for bm in W.BUSINESS_MODELS:
        cfg, types = W.build(bm, "typical", 301, 0)
        for c in cfg.channels:
            if c.spend_policy.kind == "demand_following":
                assert types[c.channel_id] in W.CAPTURE


def test_every_channel_type_has_one_class(W):
    from caliper_sim.worlds.business import CHANNEL_TYPES

    for t in CHANNEL_TYPES:
        assert W.channel_class(t) in ("capture", "creation", "other")
    assert not set(W.CAPTURE) & set(W.CREATION)


# --- the decision and the verdict rule ----------------------------------------------------------


def test_the_replan_is_budget_neutral_and_follows_mroi(rp):
    spend = {"a": 100.0, "b": 100.0, "c": 200.0}
    x = rp.replan({"a": 3.0, "b": 0.5, "c": 1.0}, spend)
    assert math.isclose(sum(x.values()), sum(spend.values()))
    assert x == {"a": 150.0, "b": 50.0, "c": 200.0}
    for c in spend:
        assert 0.5 * spend[c] <= x[c] <= 1.5 * spend[c]


def test_world_metrics_on_a_toy_world(rp):
    lvrec = {
        "truth": {
            "business": {"s": {"roi": 1.0, "mroi": 0.5}, "t": {"roi": 2.0, "mroi": 2.0}},
            "estimand": {
                "s": {"roi": 1.0, "mroi": 0.5, "spend": 100.0},
                "t": {"roi": 2.0, "mroi": 2.0, "spend": 100.0},
            },
        },
        "truth_frozen": {
            "business": {"s": {"roi": 0.5, "mroi": 0.5}, "t": {"roi": 2.0, "mroi": 2.0}}
        },
        # the KPI-over-history ratio is kept but no longer used; the business one is (D527)
        "halo_ratio": {"t": 9.0},
        "halo_ratio_business": {"t": 1.5},
    }
    arm = {
        "s": {"roi": 2.0, "mroi": 3.0, "roi_lo": 1.0, "roi_hi": 3.0},
        "t": {"roi": 2.0, "mroi": 1.0, "roi_lo": 1.0, "roi_hi": 3.0},
    }
    m = rp.world_metrics(arm, lvrec, {"s": "capture", "t": "creation"}, "business")
    assert math.isclose(m["premium"], math.log(2.0))
    assert math.isclose(m["share_gap"], 0.5 - 1 / 3)
    # the arm moves 50 into search; the truth moves 50 out of it
    assert math.isclose(m["shift"], 0.25) and math.isclose(m["shift_true"], -0.25)
    assert math.isclose(m["wrong_shift"], 0.5)
    assert math.isclose(m["regret"], (100 * 2.0 - 100 * 0.5) / 200)
    h = rp.world_metrics(arm, lvrec, {"s": "capture", "t": "creation"}, "halo_inclusive")
    assert math.isclose(h["cre"], math.log(2.0 / 3.0))
    f = rp.world_metrics(arm, lvrec, {"s": "capture", "t": "creation"}, "business_frozen")
    assert math.isclose(f["cap"], math.log(2.0 / 0.5))


def test_h4_groups_weigh_every_world_the_same(rp, cb):
    """D527: the H4 subgroups are each world's mean over its channels, then over worlds."""

    def world(i, n_cre):
        r = {"tested": 0.0, **{f"c{k}": float(i) for k in range(n_cre)}}
        classes = {"tested": "capture", **{f"c{k}": "creation" for k in range(n_cre)}}
        m = {
            a: {
                "business": {
                    "r": r,
                    **{x: 0.0 for x in rp.BIAS},
                    "wrong_shift": 0.0,
                    "regret": 0.0,
                    "roi_ape": 0.0,
                }
            }
            for a in (cb.TEST_ARM, "caliper_converge")
        }
        m[cb.TEST_ARM]["business"]["r"] = {c: v + 1.0 for c, v in r.items()}
        return {
            "fits": {"1": {cb.TEST_ARM: {}, "caliper_converge": {}}},
            "levels": {"1": {"test": {"channel": "tested"}}},
            "classes": classes,
            "m": {"1": m},
        }

    out = rp.test_arm([world(0, 1), world(10, 9)], "business")["1"]
    cre = out["log_ratio_creation"]
    assert cre["test"]["n"] == 2 and math.isclose(cre["converge"]["mean"], 5.0)


@pytest.mark.parametrize(
    ("mean", "se", "want"),
    [(0.5, 0.2, "above"), (-0.5, 0.2, "below"), (0.39, 0.2, "none"), (0.1, None, "n/a")],
)
def test_the_two_se_rule(rp, mean, se, want):
    assert rp.side({"mean": mean, "se": se}) == want


# --- spend --------------------------------------------------------------------------------------


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), -1.0, "x", 12.01, 100.0])
def test_a_bad_or_raised_study_cap_is_refused(cb, cap):
    with pytest.raises(budget.BudgetError):
        cb.check_study_cap(cap)


def _ledger(batches):
    budget.save_ledger({"cap_usd": budget.CAP_USD, "batches": batches})


def test_the_study_cap_is_twelve_dollars_and_holds(cb):
    assert cb.CHANBIAS_CAP_USD == 12.0
    _ledger(
        [
            {"batch_id": "other", "measured_usd": 0, "actual_usd": 50.0, "billing_final": True},
            {
                "batch_id": "mine",
                "measured_usd": 0,
                "actual_usd": 10.0,
                "billing_final": True,
                cb.STUDY_TAG: True,
            },
        ]
    )
    with pytest.raises(budget.BudgetError):
        cb.reserve_batch({"batch_id": "new", "n_tasks": 1}, 2.01, cb.CHANBIAS_CAP_USD)
    g = cb.reserve_batch({"batch_id": "ok", "n_tasks": 1}, 1.99, cb.CHANBIAS_CAP_USD)
    assert g["total_usd"] == pytest.approx(61.99)
    assert cb.study_spent(budget.load_ledger()) == pytest.approx(11.99)
    with pytest.raises(budget.BudgetError):
        cb.reserve_batch({"batch_id": "nan", "n_tasks": 1}, 0.5, float("nan"))
    assert {b["batch_id"] for b in budget.load_ledger()["batches"]} == {"other", "mine", "ok"}


def test_the_lab_cap_still_applies(cb):
    _ledger(
        [
            {
                "batch_id": "o",
                "measured_usd": 0,
                "actual_usd": budget.CAP_USD - 1.0,
                "billing_final": True,
            }
        ]
    )
    with pytest.raises(budget.BudgetError):
        cb.reserve_batch({"batch_id": "new", "n_tasks": 1}, 1.5, cb.CHANBIAS_CAP_USD)


def test_released_reservations_elsewhere_dont_widen_the_study_share(cb):
    """D477: the limit is recomputed under the lock at every chunk, so another batch
    releasing its reservation can't hand this study more than its $12."""
    _ledger(
        [
            {"batch_id": "other", "measured_usd": 0, "reserved_usd": 30.0},
            {
                "batch_id": "mine",
                "measured_usd": 0,
                "actual_usd": 6.0,
                "billing_final": True,
                cb.STUDY_TAG: True,
            },
        ]
    )
    cb.reserve_batch({"batch_id": "b", "n_tasks": 20}, 1.0, cb.CHANBIAS_CAP_USD)
    limit = cb.study_limit(cb.CHANBIAS_CAP_USD)
    n1, _ = budget.reserve_chunk("b", 0.0, 20, 1.0, lambda n: 0.0, cap=budget.CAP_USD, limit=limit)
    assert n1 == 6
    budget.update_batch("other", reserved_usd=0.0)  # released elsewhere
    n2, _ = budget.reserve_chunk("b", 0.0, 20, 1.0, lambda n: 0.0, cap=budget.CAP_USD, limit=limit)
    assert n2 == 6  # still $6 of room in the study's share, not $36


# --- failures, the same for every engine --------------------------------------------------------


def test_every_remote_result_is_charged_and_recorded(cb, tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(
        cb, "_save_pymc", lambda records, s, w, lv, secs, r: saved.append((w, lv, secs))
    )
    rec = tmp_path / "records"
    args = argparse.Namespace(engine="pymc", set="eval")
    assert cb.record_remote(rec, args, "w", 1, TimeoutError("timeout")) == ("failed", 3600.0)
    f = json.loads((rec / "w" / "L1" / "pymc_failed.json").read_text())
    assert f["charged_seconds"] == 3600.0 and f["attempts"] == 1
    assert cb.record_remote(
        rec, args, "w", 2, {"status": "error", "seconds": 7.0, "reason": "x"}
    ) == (
        "failed",
        7.0,
    )
    assert cb.record_remote(rec, args, "w", 1, {"status": "ok", "seconds": 12.0, "result": {}}) == (
        "ok",
        12.0,
    )
    assert saved == [("w", 1, 12.0)]


def test_a_failure_is_retried_once_and_replaces_an_earlier_success(cb, tmp_path):
    rec = tmp_path / "records"
    d = rec / "w" / "L0"
    d.mkdir(parents=True)
    (d / "caliper.json").write_text(json.dumps({"status": "ok"}))
    assert not cb.to_run(rec, "w", 0, "caliper", False)
    cb.record_failure(rec, "w", 0, "caliper", "timeout: stopped", 3600.0)
    assert not (d / "caliper.json").exists()
    assert cb.to_run(rec, "w", 0, "caliper", False)  # one retry
    cb.record_failure(rec, "w", 0, "caliper", "timeout: stopped", 3600.0)
    assert json.loads((d / "caliper_failed.json").read_text())["attempts"] == 2
    assert not cb.to_run(rec, "w", 0, "caliper", False)  # no third attempt


def test_a_caliper_failure_is_recorded_and_the_rest_still_run(cb, tmp_path, monkeypatch):
    import numpy as np

    from caliper_sim.lab import loop

    rec = tmp_path / "records"
    for w in ("w1", "w2", "w3"):
        (rec / w).mkdir(parents=True)
        (rec / w / "world.json").write_text("{}")
    monkeypatch.setattr(cb, "dirs", lambda s: (tmp_path / "work", rec))

    class Spec:
        channels = [type("C", (), {"name": "tv"})()]
        controls = []
        geo_scale = None
        knots = 3
        sampler = type("S", (), {"chains": 2, "warmup": 5, "draws": 5, "seed": 1})()

    monkeypatch.setattr(cb, "load_unit", lambda s, wid, lv, arm: (Spec, b"", {}, wid))
    monkeypatch.setattr(
        cb, "_pymc_h2h", lambda: type("H", (), {"_diag": staticmethod(lambda d, v: {})})
    )
    calls = []

    def fake_run(spec, wid):
        calls.append(wid)
        if wid == "w2":
            raise RuntimeError("the sampler blew up")
        roi = np.full((2, 5, 1), 2.0)
        own = {
            "converged": False,
            "rhat_max": 1.0,
            "ess_bulk_min": 1.0,
            "ess_tail_min": 1.0,
            "problems": [],
        }
        return {"seconds": 1.0, "divergences": 0, "own": own, "roi": roi, "mroi": roi}

    monkeypatch.setattr(cb, "run_caliper", fake_run)
    monkeypatch.setattr(loop, "TooSlowError", loop.TooSlowError)
    cb.cmd_caliper(argparse.Namespace(set="eval", arm="default", levels="1", worlds="", force=False))
    assert calls == ["w1", "w2", "w3"]
    assert (rec / "w1" / "L1" / "caliper.json").exists() and (
        rec / "w3" / "L1" / "caliper.json"
    ).exists()
    assert "blew up" in json.loads((rec / "w2" / "L1" / "caliper_failed.json").read_text())["reason"]


def test_every_engine_has_the_same_deadline(cb):
    import chanbias_modal

    assert cb.TIMEOUT_S == chanbias_modal.TIMEOUT_S == 3600


def test_the_committed_frozen_truth_and_business_halos_reproduce(cb):
    """D527: `truth_frozen` and `halo_ratio_business` in the committed records rebuild
    from the frozen seeds (one world, every level, as a spot check)."""
    rec = json.loads((cb.RECORDS / "eval" / "dtc.small.0" / "world.json").read_text())
    w = {k: rec[k] for k in ("world_id", "business_model", "profile", "seed")}
    for lv, lvrec in rec["levels"].items():
        own = cb.level_truths(w, int(lv), cb.COMMITTED_RESPONSE, lvrec["revenue_per_kpi"])
        frz = own if lv == "0" else cb.level_truths(w, int(lv), "frozen", lvrec["revenue_per_kpi"])
        for c, v in lvrec["truth_frozen"]["business"].items():
            assert math.isclose(frz["truth"]["business"][c]["roi"], v["roi"], rel_tol=1e-9)
        for c, v in lvrec["halo_ratio_business"].items():
            got = own["halo_ratio_business"][c]
            assert (got is None and v is None) or math.isclose(got, v, rel_tol=1e-9)


def _confound_records(cb):
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    cf = _load("confound")
    legacy = json.loads((cb.RECORDS / "eval" / "dtc.small.0" / "world.json").read_text())
    for lvrec in legacy["levels"].values():
        for k in ("truth_frozen", "halo_ratio_business", "halo_ratio_business_frozen"):
            lvrec.pop(k, None)
    return cf, legacy


def test_confound_rebuilds_a_frozen_record_frozen(cb):
    """D527 review: a record prepared with frozen curves is rebuilt frozen (its hash
    checks out at L1 and L2) and gets `truth_frozen` equal to its own truth. The hash is
    stamped on this machine, so this runs everywhere."""
    cf, legacy = _confound_records(cb)
    w = {k: legacy[k] for k in ("world_id", "business_model", "profile", "seed")}
    frozen = json.loads(json.dumps(legacy))
    for lv, lvrec in frozen["levels"].items():
        built = cb.level_truths(w, int(lv), "frozen", lvrec["revenue_per_kpi"])
        lvrec.update(response="frozen", world_hash=built["hash"], truth=built["truth"],
                     world_hash_portable=built["portable_hash"])  # fmt: skip
    row = cf.rescore_world(frozen)
    for lv, lvrec in frozen["levels"].items():
        assert lvrec["truth_frozen"] == lvrec["truth"]
        assert lvrec["halo_ratio_business"] is not None
        for ch in row["levels"][lv].values():
            assert ch["log_roi_own_over_frozen"] in (None, 0.0)


def test_confound_rebuilds_a_legacy_record_drifting(cb):
    """D527 review: a legacy record with no `response` is rebuilt drifting, as committed.
    Its identity check is the portable hash (D653), so this runs on every machine."""
    cf, legacy = _confound_records(cb)
    row = cf.rescore_world(legacy)
    drift = [c["log_roi_own_over_frozen"] for c in row["levels"]["2"].values()]
    assert max(d for d in drift if d is not None) > 1e-3
    assert "truth_frozen" in legacy["levels"]["2"]


def test_confound_refuses_a_record_whose_portable_hash_is_another_worlds(cb):
    """D653: the portable hash is checked, not skipped: another level's hash is refused,
    and so is a record with neither its own portable hash nor this machine's raw one."""
    cf, legacy = _confound_records(cb)
    bad = json.loads(json.dumps(legacy))
    lv = bad["levels"]
    lv["1"]["world_hash_portable"] = lv["2"]["world_hash_portable"]
    with pytest.raises(SystemExit, match="doesn't rebuild"):
        cf.rescore_world(bad)
    bad = json.loads(json.dumps(legacy))
    for x in bad["levels"].values():
        del x["world_hash_portable"]
        x["world_hash"] = "0" * 64
    with pytest.raises(SystemExit, match="doesn't rebuild"):
        cf.rescore_world(bad)
