"""The final exam's dev rehearsal (bench/exam-dev, D620): it scores records through the
sealed exam's real bars without Modal, simulation or a fit, draws dev seeds only, and its
committed results are what its committed records rescore to."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from caliper_sim.lab.same import assert_same

ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / "bench" / "exam-dev"


@pytest.fixture(scope="module")
def xd():
    spec = importlib.util.spec_from_file_location("exam_dev", DEV / "exam_dev.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exam_dev"] = mod
    spec.loader.exec_module(mod)
    return mod


def _entry(ew, part, fam, bm, prof, var, case, i):
    w = ew.ExamWorld(part, fam, bm, prof, var, case, i, seed=1000 + i)
    shape = {"n_geos": 4, "n_weeks": 104, "n_channels": 3}
    return {**w.to_dict(), "key": w.key, "shape": shape, "roles": ew.roles(w, shape),
            "lockstep_pair": None, "sampler_seed": 7}  # fmt: skip


def _ident(e, stage):
    return {k: e[k] for k in ("key", "part", "family", "business_model", "profile", "variant",
                              "case")} | {"stage": stage}  # fmt: skip


TRUTH = {"a": 2.0, "b": 1.0, "c": 0.0}


def _claims(trust: bool):
    out = []
    for c, t in TRUTH.items():
        x = {"channel": c, "median": t + 0.01, "mean": t + 0.01, "cal_low": t * 0.8 if t else 0.0,
             "cal_high": t * 1.25 + 0.05}  # fmt: skip
        if trust:
            x["grade"] = "A"
        out.append(x)
    return out


def _fixture(xd, tmp: Path):
    """A tiny run: two core worlds, one off-simulator (with a zero-effect channel), one
    answerable stress world and one impossible one, with hand-made records."""
    ew = xd.ew
    es = [
        _entry(ew, "core", "caliper-sim", "dtc", "small", "sampled", None, 0),
        _entry(ew, "core", "caliper-sim", "qsr", "typical", "sampled", None, 1),
        _entry(ew, "offsim", "pmx", "pmx", "-", "-", None, 0),
        _entry(ew, "stress", "caliper-sim", "saas", "typical", "sampled", "two_regions", 0),
        _entry(ew, "stress", "caliper-sim", "b2b", "typical", "sampled", "one_region", 0),
    ]
    run = xd.Run("tiny", root=tmp / "runs")
    xd._write(run.manifest, {"worlds": es, "unfilled": []})
    xd._write(run.shipped, {"fit": {}, "replan": {}, "trust": {}})
    chans = {c: {"roi": t, "spend": 100.0} for c, t in TRUTH.items()}
    for e in es:
        if e["case"] == "one_region":
            fit = {"status": "fit_refused", "reason": "one geo", "claims": []}
        else:
            plan = {"multipliers": {c: 1.0 for c in TRUTH}, "moved": False}
            fit = {"status": "ok", "claims": _claims(False), "shape": [4, 104, 3],
                   "fit": {"seconds": 1.0, "converged": True, "rhat_max": 1.0,
                           "evaluator_diagnostics": {"rhat_max": 1.001, "ess_bulk_min": 900.0}},
                   "replan": {"ran": True, "plans": {"shipped": plan, "ungated": plan}},
                   "function_seconds": 2.0}  # fmt: skip
        xd._write(run.record("fit", e["key"]), {**fit, **_ident(e, "fit")})
        sq = {"multipliers": [1.0] * 3, "moved": False, "true_profit": 0.0, "regret_pct": 0.0}
        truth = {"status": "ok", "truth": {"evaluator": {"channels": chans}},
                 "null_channel": "c" if e["part"] == "offsim" else None,
                 "replan": {"invalid": None, "shipped": sq, "ungated": sq, "best_profit": 0.0,
                            "useful_move": False, "achievable_pct": 0.0},
                 "function_seconds": 1.0}  # fmt: skip
        xd._write(run.record("truth", e["key"]), {**truth, **_ident(e, "truth")})
        if e["roles"]["trust"]:
            tr = {"status": "ok", "claims": _claims(True), "function_seconds": 3.0}
            xd._write(run.record("trust", e["key"]), {**tr, **_ident(e, "trust")})
    return run


def test_the_harness_scores_a_tiny_fixture_through_the_real_bars(xd, tmp_path):
    import exam_score as xs

    run = _fixture(xd, tmp_path)
    res = xd.score_run(run)
    assert set(res["bars"]) == set(xs.BARS)
    for b in xd.H_BARS:  # no reference engine ran: never a pass or a fail
        assert res["bars"][b] is None
        assert res["bar_reads"][b]["status"] == xd.NOT_RUN
    assert res["verdict"] in ("FAIL", "INCOMPLETE")
    assert res["bars"]["F1"] is True  # the one-region world was refused
    assert res["bar_reads"]["C1"]["mean"] == 1.0  # every interval holds its truth
    assert res["extras"]["status"]["fit"] == {"ok": 4, "fit_refused": 1}
    assert res["dev_rehearsal"]["replan_scored"] == "ungated"


def test_ungated_scoring_swaps_in_the_ungated_plan(xd):
    fits = [
        {
            "key": "k",
            "replan": {
                "ran": True,
                "rule": "channel:0.9",
                "plans": {
                    "shipped": {"multipliers": {"a": 1.0}},
                    "ungated": {"multipliers": {"a": 1.5}},
                },
            },
        }
    ]
    truths = [{"key": "k", "replan": {"invalid": "x", "shipped": None,
                                      "ungated": {"regret_pct": 3.0}}}]  # fmt: skip
    f, t = xd.as_ungated(fits, truths)
    assert f[0]["replan"]["plans"]["shipped"]["multipliers"] == {"a": 1.5}
    assert t[0]["replan"]["shipped"] == {"regret_pct": 3.0} and t[0]["replan"]["invalid"] is None
    assert fits[0]["replan"]["plans"]["shipped"]["multipliers"] == {"a": 1.0}  # not mutated


def test_dev_seeds_are_below_two_to_the_31(xd):
    for slot in xd.dev_slots(2, 1, 2)[:40]:
        for k in range(3):
            assert 0 <= xd.dev_seed(slot, k) < 2**31


@pytest.mark.parametrize("path", sorted((DEV / "runs").glob("*/manifest.json")))
def test_committed_manifests_hold_dev_seeds_only(path):
    body = json.loads(path.read_text())
    assert body["worlds"] and all(w["seed"] < 2**31 for w in body["worlds"])


@pytest.mark.parametrize("path", sorted((DEV / "runs").glob("*/results_*.json")))
def test_committed_results_are_what_the_records_rescore_to(xd, path):
    run = xd.Run(path.parent.name)
    replan, *flags = path.stem.removeprefix("results_").split("_")
    intervals = "raw" if "raw" in flags else "calibrated"
    res = xd.score_run(run, replan, "partial" in flags, intervals)
    got = json.loads(json.dumps(res, sort_keys=True))
    want = json.loads(path.read_text())
    assert_same(got["bars"], want["bars"])  # D638: floats to 1e-9, all else exact
    assert got["verdict"] == want["verdict"]
    assert_same(got["bar_reads"], want["bar_reads"])


def test_a_run_planned_like_another_keeps_its_sampler(xd, tmp_path, monkeypatch):
    """`plan --like` once fell back to the skill's 4 x 3000/7000 sampler whatever the
    source run used, so a tuning arm silently fitted with another sampler (D626)."""
    monkeypatch.setattr(xd, "RUNS", tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "manifest.json").write_text(json.dumps({"worlds": []}))
    (src / "shipped.json").write_text(json.dumps(xd.shipped_today((4, 1000, 1000))))
    xd.main(["plan", "--name", "arm", "--like", "src"])
    got = json.loads((tmp_path / "arm" / "shipped.json").read_text())["fit"]["sampler"]
    assert got == {"chains": 4, "warmup": 1000, "draws": 1000}
    xd.main(["plan", "--name", "arm2", "--like", "src", "--sampler", "2x500x500"])
    got = json.loads((tmp_path / "arm2" / "shipped.json").read_text())["fit"]["sampler"]
    assert got == {"chains": 2, "warmup": 500, "draws": 500}


@pytest.mark.parametrize("part", ["replan", "trust"])
def test_the_pins_replan_and_trust_evidence_reproduce_from_committed_records(part, tmp_path):
    """D633: the re-plan and trust evidence `shipped.json` cites is what its committed
    command gives from the committed records (the pin re-runs it, `exam.reproduce_evidence`),
    of the shipped part, on dev seeds, one row per seed with exactly the registered metrics."""
    spec = importlib.util.spec_from_file_location("part_evidence", DEV / "part_evidence.py")
    pe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pe)
    pin = DEV / "pin"
    shipped = json.loads((pin / "shipped.json").read_text())
    ev = json.loads((ROOT / shipped["evidence"][part]["file"]).read_text())
    assert ev["config"] == shipped[part]
    assert ev["measure"]["script"] == pe.SCRIPT
    out = tmp_path / "again.json"
    pe.main([*ev["measure"]["args"], "--out", str(out)])
    again = json.loads(out.read_text())
    assert again["results"] == ev["results"]
    assert again["results_sha256"] == ev["results_sha256"] == pe._digest(ev["results"])
    seeds = [r["seed"] for r in ev["results"]]
    assert seeds == ev["seeds"] and len(set(seeds)) == len(seeds)
    assert all(0 <= s < 2**31 for s in seeds)
    sys.path.insert(0, str(ROOT / "bench" / "final-exam"))
    import exam

    assert all(set(r["metrics"]) == set(exam.EVIDENCE_METRICS[part]) for r in ev["results"])


def test_the_replan_evidence_clips_only_the_rows_outside_the_sealed_ranges():
    """D633 amendment: the re-plan evidence differs from its unclipped side file only in the
    values it lists under `clipped`, each moved to the nearest end of its registered range."""
    pin = DEV / "pin"
    ev = json.loads((pin / "evidence_replan.json").read_text())
    raw = json.loads((pin / "evidence_replan_raw.json").read_text())
    clipped = {(c["seed"], c["metric"]): c for c in ev["clipped"]}
    assert [r["seed"] for r in raw["results"]] == [r["seed"] for r in ev["results"]]
    for a, b in zip(raw["results"], ev["results"], strict=True):
        for k, v in a["metrics"].items():
            c = clipped.get((a["seed"], k))
            if c is None:
                assert b["metrics"][k] == v
            else:
                lo, hi = {"regret_vs_hold": (-1.0, 1.0), "regret_vs_best": (0.0, 1.0)}[k]
                assert c["raw"] == v and not lo <= v <= hi
                assert b["metrics"][k] == c["clipped"] == min(max(v, lo), hi)
    assert len(clipped) == 2
