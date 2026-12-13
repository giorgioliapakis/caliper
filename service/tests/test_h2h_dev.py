"""The head-to-head dev benchmark (bench/h2h-dev, D635): it scores H1-H3 through the
exam's own `bar_h2h`, draws dev seeds only, keeps its spend inside its own ledger limit,
reads every engine's intervals the same way, and its committed results are what its
committed records rescore to."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from caliper_sim.lab.same import assert_same

ROOT = Path(__file__).resolve().parents[2]
H2H = ROOT / "bench" / "h2h-dev"
RUNS = sorted(p for p in (H2H / "runs").glob("*") if (p / "manifest.json").exists())


@pytest.fixture(scope="module")
def hd():
    spec = importlib.util.spec_from_file_location("h2h_dev", H2H / "h2h_dev.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["h2h_dev"] = mod
    spec.loader.exec_module(mod)
    return mod


def _entry(hd, part, fam, bm, prof, i, plan):
    ew = hd.ew
    w = ew.ExamWorld(part, fam, bm, prof, "sampled" if part == "core" else "-", None, i, 1000 + i)
    e = {**w.to_dict(), "key": w.key, "shape": {"n_geos": 4, "n_weeks": 104, "n_channels": 3},
         "sampler_seed": 7}  # fmt: skip
    e["roles"] = hd.roles(e, plan)
    return e


TRUTH = {"a": {"roi": 2.0, "spend": 100.0}, "b": {"roi": 1.0, "spend": 100.0},
         "c": {"roi": 0.0, "spend": 50.0}}  # fmt: skip


def _channels(scale: float) -> dict:
    out = {}
    for c, v in TRUTH.items():
        m = v["roi"] * scale
        out[c] = {"mean": m, "median": m, "q05": m * 0.7, "q95": m * 1.4 + 0.1,
                  "cal_low": m * 0.6, "cal_high": m * 1.6 + 0.1}  # fmt: skip
    return out


def _fixture(hd, tmp: Path, caliper_scale=1.1, ref_scale=1.5, broken=None):
    plan = {"core": 2, "offsim": 2, "meridian_core": 1, "meridian_offsim": 2, "pymc_core": 2}
    es = [
        _entry(hd, "core", "caliper-sim", "dtc", "small", 0, plan),
        _entry(hd, "core", "caliper-sim", "dtc", "typical", 1, plan),
        _entry(hd, "offsim", "pmx", "pmx", "-", 0, plan),
        _entry(hd, "offsim", "sgw", "sgw", "-", 1, plan),
    ]
    run = hd.Run("tiny", root=tmp / "runs")
    hd._write(run.manifest, {"worlds": es, "unfilled": [], "salt": "test", "plan": plan})
    hd._write(run.shipped, {"fit": {"sampler": {"chains": 4, "warmup": 1000, "draws": 1000}}})
    for e in es:
        k = e["key"]
        hd._write(run.record("truth", k), {"key": k, "status": "ok", "truth": TRUTH,
                                           "null_channel": "c" if e["part"] == "offsim" else None})  # fmt: skip
        for eng, sc in (("caliper", caliper_scale), ("meridian", ref_scale), ("pymc_qs", ref_scale)):
            if eng in hd.ROLE and not e["roles"][hd.ROLE[eng]]:
                continue
            ch = _channels(sc)
            rec = {"key": k, "engine": eng, "status": "ok", "final": True, "channels": ch,
                   "roi_mean": {c: v["mean"] for c, v in ch.items()},
                   "diag": {"rhat_max": 1.001, "ess_bulk_min": 900.0}, "seconds": 1.0}  # fmt: skip
            if broken and (eng, k) in broken:
                rec = {"key": k, "engine": eng, "status": broken[(eng, k)], "final": True}
            hd._write(run.record(eng, k), rec)
    return run, es


def test_roles_assign_the_registered_engines(hd):
    plan = hd.PLAN
    core6 = _entry(hd, "core", "caliper-sim", "qsr", "small", 6, plan)
    core7 = _entry(hd, "core", "caliper-sim", "qsr", "typical", 7, plan)
    off19 = _entry(hd, "offsim", "sgw", "sgw", "-", 19, plan)
    assert core6["roles"]["h2h_meridian"] and core6["roles"]["h2h_pymc"]
    assert not core7["roles"]["h2h_meridian"] and core7["roles"]["h2h_pymc"]
    assert off19["roles"]["h2h_meridian"] and not off19["roles"]["h2h_pymc"]
    assert all(e["roles"]["h2h"] for e in (core6, core7, off19))


def test_h1_h3_are_the_exams_own_bars_on_the_assembled_records(hd, tmp_path):
    sys.path.insert(0, str(ROOT / "bench" / "final-exam"))
    import exam_score as xs

    run, es = _fixture(hd, tmp_path)
    res = hd.score_run(run)
    direct = xs.bar_h2h(es, hd.assemble(run, json.loads(run.manifest.read_text())))
    for b in ("H1", "H2", "H3"):
        assert res["detail"][b] == json.loads(json.dumps(direct[b]))
    # Caliper 1.1x the truth, the references 1.5x: Caliper's loss is lower on every world
    d = res["readings"]["H1"]
    assert d["n"] == 3 and d["mean"] == pytest.approx(math.log(1.1) - math.log(1.5))
    assert res["readings"]["H3"]["n"] == 2
    wl = res["secondary"]["world_loss"]["by_engine"]
    assert wl["caliper"]["all"]["p50"] == pytest.approx(math.log(1.1))
    md = hd.summary_md(res)
    assert "H1" in md and "Readings" in md


def test_failures_are_scored_as_the_exam_scores_them(hd, tmp_path):
    """Caliper's error is the cap (scored); a reference's error is excluded."""
    k_core0 = "core.caliper-sim.dtc.small.sampled.0"
    k_off0 = "offsim.pmx.pmx.-.-.0"
    run, _ = _fixture(hd, tmp_path, broken={("caliper", k_core0): "error",
                                            ("meridian", k_off0): "error"})  # fmt: skip
    res = hd.score_run(run)
    h1 = res["detail"]["H1"]
    assert h1["caliper_minus_reference"]["n"] == 2  # the Meridian error is excluded
    assert [x["key"] for x in h1["excluded"]] == [k_off0]
    h3 = res["detail"]["H3"]["caliper_minus_reference"]
    assert h3["n"] == 2 and h3["mean"] > 0  # Caliper's error at log 10 on one world
    assert res["secondary"]["status"]["caliper"]["error"] == 1


def test_intervals_and_zero_effect_channels_are_read_the_same_way_for_every_engine(hd, tmp_path):
    run, _ = _fixture(hd, tmp_path, caliper_scale=1.0, ref_scale=1.0)
    s = hd.score_run(run)["secondary"]
    for arm in ("caliper", "caliper_raw", "meridian", "pymc_qs"):
        v = s["intervals"]["by_arm"][arm]["all"]
        assert v["coverage_world_mean"] == 1.0
    raw = s["intervals"]["by_arm"]["caliper_raw"]["all"]["width_hi_over_lo_median"]
    cal = s["intervals"]["by_arm"]["caliper"]["all"]["width_hi_over_lo_median"]
    assert cal > raw  # the calibrated interval is the wider one in the fixture
    z = s["zero_effect"]
    assert z["meridian"]["n"] == 2 and z["meridian"]["recognised"] == 2
    assert "pymc_qs" not in z  # PyMC runs on core worlds only


@pytest.mark.parametrize(
    ("upper", "lower", "want"),
    [(-0.01, -0.3, "better"), (0.1, -0.1, "non-inferior"), (0.5, 0.2, "worse beyond the margin"),
     (0.3, 0.05, "worse"), (0.3, -0.05, "inconclusive"), (None, None, "not scored")],
)  # fmt: skip
def test_readings(hd, upper, lower, want):
    assert hd.reading(upper, lower, math.log(1.2)) == want


def test_the_study_limit_is_everything_else_plus_its_own_cap(hd):
    led = {"batches": [
        {"batch_id": "x", "measured_usd": 0, "actual_usd": 10.0, "billing_final": True},
        {"batch_id": "y", "h2hdev": True, "measured_usd": 0, "actual_usd": 4.0, "billing_final": True},
    ]}  # fmt: skip
    assert hd.study_limit()(led) == pytest.approx(10.0 + hd.STUDY_CAP_USD)
    assert hd.study_spent(led) == pytest.approx(4.0)
    assert hd.STUDY_CAP_USD == 15.0


def test_a_pymc_result_is_summarised_from_its_draws(hd):
    rng = np.random.default_rng(0)
    roi = rng.lognormal(0.0, 0.3, (4, 500, 2))
    buf = io.BytesIO()
    np.savez_compressed(buf, roi=roi, mroi=roi)
    res = {"status": "ok", "seconds": 12.0,
           "result": {"draws": buf.getvalue(), "divergences": 0, "versions": {}}}  # fmt: skip
    e = {"key": "k"}
    prep = {"pymc_config": {"channels": ["a", "b"]}}
    rec = hd.ref_record("pymc_qs", e, prep, res, "ok", 1, 12.0)
    flat = roi.reshape(-1, 2)
    assert rec["roi_mean"]["b"] == pytest.approx(flat[:, 1].mean())
    assert rec["channels"]["a"]["q05"] == pytest.approx(np.quantile(flat[:, 0], 0.05))
    assert rec["channels"]["a"]["q95"] == pytest.approx(np.quantile(flat[:, 0], 0.95))
    assert rec["diag"]["rhat_max"] < 1.01


def test_a_lost_reference_call_keeps_its_error(hd):
    rec = hd.ref_record("meridian", {"key": "k"}, {}, TimeoutError("hour"), "timeout", 2, 3600.0)
    assert rec["status"] == "timeout" and "hour" in rec["error"] and rec["attempts"] == 2


def test_the_caliper_watcher_returns_the_sealed_stages_numbers(hd):
    """`caliper_product.py` is the exam's `h2h_caliper` stage plus claims from the same fit:
    its `roi_mean` is the sealed stage's exactly, on a small dev world. Both run in their
    own process, as the product does (the blocker would otherwise unload the simulator
    from this one)."""
    import subprocess

    import exam_world as xw

    w = hd.ew.ExamWorld("core", "caliper-sim", "dtc", "small", "sampled", None, 0, 12345)
    e = {**w.to_dict(), "key": w.key, "shape": w.shape(), "sampler_seed": 99}
    e["roles"] = hd.roles(e, hd.PLAN)
    shipped = json.loads(hd.SHIPPED.read_text())
    shipped["fit"]["sampler"] = {"chains": 2, "warmup": 150, "draws": 150}
    pr = xw.run_stage("h2h_prep", hd.stage_entry(e), shipped)
    assert pr["status"] == "ok"
    job = json.dumps({"stage": "h2h_caliper", "spec": pr["spec_caliper"],
                      "data_npz_b64": pr["data_npz_b64"], "shipped": shipped})  # fmt: skip
    watched = hd.product_call(job)
    fe = ROOT / "bench" / "final-exam"
    out = subprocess.run([sys.executable, str(fe / "exam_product.py")], input=job,
                         capture_output=True, text=True, cwd=fe, check=True)  # fmt: skip
    sealed = json.loads(out.stdout)
    assert watched["status"] == sealed["status"] == "ok"
    assert watched["roi_mean"] == sealed["roi_mean"]
    assert {c["channel"] for c in watched["claims"]} == set(sealed["roi_mean"])
    d = watched["draws"]
    x = np.frombuffer(base64.b64decode(d["roi_b64"]), np.float32).reshape(d["shape"])
    assert x.shape[0] == 2 and x.shape[2] == len(sealed["roi_mean"])


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.name)
def test_committed_manifests_hold_unsealed_dev_seeds_only(hd, run):
    from caliper_sim.lab import sealed

    body = json.loads((run / "manifest.json").read_text())
    for w in body["worlds"]:
        assert 0 <= w["seed"] < 2**31
        assert not sealed.is_sealed(w["seed"], w["family"])
    assert not body["salt"].startswith("caliper-final-exam/")


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.name)
def test_committed_results_are_what_the_records_rescore_to(hd, run):
    p = run / "results.json"
    if not p.exists():
        pytest.skip("not scored yet")
    want = json.loads(p.read_text())
    got = json.loads(json.dumps(hd.score_run(hd.Run(run.name, root=run.parent))))
    assert_same(got, want)  # D638: floats to 1e-9, all else exact


class _FakeCall:
    """A spawned call: not ready (`TimeoutError`, as modal 1.6.2's poll raises) for
    `polls` polls, then its outcome (a record, or an exception it raises)."""

    n = 0

    def __init__(self, outcome, polls: int) -> None:
        _FakeCall.n += 1
        self.object_id = f"fc-{_FakeCall.n}"
        self.outcome, self.polls = outcome, polls

    def get(self, timeout=None):  # noqa: ARG002
        if self.polls > 0:
            self.polls -= 1
            raise TimeoutError()
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def _pymc_result(chans):
    rng = np.random.default_rng(1)
    roi = rng.lognormal(0.0, 0.2, (4, 200, len(chans)))
    buf = io.BytesIO()
    np.savez_compressed(buf, roi=roi, mroi=roi)
    return {"status": "ok", "seconds": 30.0, "reason": None,
            "result": {"draws": buf.getvalue(), "divergences": 0, "versions": {}}}  # fmt: skip


class _Clock:
    """A fake monotonic clock: each poll sleep moves it on by `step` seconds."""

    def __init__(self, step: float) -> None:
        self.t, self.step = 1000.0, step

    def monotonic(self) -> float:
        return self.t

    def sleep(self, _s: float) -> None:
        self.t += self.step


def _drive(hd, tmp_path, monkeypatch, first, step=5.0, window=4, limit=None):
    """Run `cmd_modal` (pymc_qs) against a fake app on a fake clock. `first(key)` gives the
    outcome and poll count of a world's first call (None: ok after 2 polls); every retry is
    ok after 2 polls. Returns the spawn counts, the pymc worlds, the run, the batch's
    ledger entry, and (calls running, reservation) at every chunk the driver reserved."""
    import argparse
    import contextlib
    import types

    from caliper_sim.lab import budget

    run, es = _fixture(hd, tmp_path)
    monkeypatch.setattr(hd, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(hd, "WORK", tmp_path / "work")
    clock = _Clock(step)
    monkeypatch.setattr(hd, "time", types.SimpleNamespace(monotonic=clock.monotonic,
                                                          sleep=clock.sleep))  # fmt: skip
    pym = [e for e in es if e["roles"]["h2h_pymc"]]
    for e in pym:
        hd._write(run.prep(e["key"]), {"status": "ok", "pymc_config": {"channels": list(TRUTH)},
                                       "data_npz_b64": base64.b64encode(b"x").decode()})  # fmt: skip
        run.record("pymc_qs", e["key"]).unlink()
    seen: dict[str, int] = {}
    running = [0]

    class Call(_FakeCall):
        def get(self, timeout=None):
            if self.polls == 0:
                running[0] -= 1
            return super().get(timeout)

    class Fn:
        def spawn(self, key, config, data):  # noqa: ARG002
            seen[key] = seen.get(key, 0) + 1
            running[0] += 1
            got = first(key) if seen[key] == 1 else None
            if got is not None:
                return Call(*got)
            return Call(_pymc_result(config["channels"]), polls=2)

    class App:
        app_id = "ap-fake"

        @contextlib.contextmanager
        def run(self):
            yield self

    chunks = []
    real = budget.reserve_chunk

    def watched(batch_id, *a, **k):
        n, committed = real(batch_id, *a, **k)
        (b,) = [x for x in budget.load_ledger()["batches"] if x["batch_id"] == batch_id]
        chunks.append((running[0], n, b["reserved_usd"]))
        return n, committed

    monkeypatch.setattr(budget, "reserve_chunk", watched)
    monkeypatch.setattr(hd, "_load_app", lambda eng: argparse.Namespace(app=App(), fit_world=Fn()))
    monkeypatch.setattr(hd, "usd_per_call", lambda led, eng: {"usd": 0.01})
    if limit is not None:
        monkeypatch.setattr(hd, "study_limit", lambda: limit)
    hd.cmd_modal(
        argparse.Namespace(name="tiny", engine="pymc_qs", limit=0, window=window, poll=0.0)
    )
    (b,) = [x for x in budget.load_ledger()["batches"] if x.get("h2hdev")]
    return seen, pym, run, b, chunks


@pytest.mark.parametrize(
    ("step", "polls", "lost_s"),
    [
        (5.0, 1, 5.0),  # lost early (Modal reports the end after 5 s): infra, its 5 s
        (1000.0, 4, 3600.0),
    ],  # ended past 0.9 h: a timeout, charged the full hour (capped)
)
def test_the_modal_driver_polls_retries_and_charges_on_the_ledger(
    hd, tmp_path, monkeypatch, step, polls, lost_s
):
    """The rolling driver against a fake app: a call not ready yet is polled again (never a
    timeout), a lost call is charged exactly its time since dispatch (capped at the hour)
    and retried once, a returned call exactly its own seconds, every result is recorded,
    and the batch lands in the ledger tagged `h2hdev` with nothing reserved."""
    import exam
    import modal

    lost = {}

    def first(key):
        if not lost:
            lost["key"] = key
            return modal.exception.FunctionTimeoutError("lost"), polls
        return None

    seen, pym, run, b, _ = _drive(hd, tmp_path, monkeypatch, first, step=step)
    assert seen == {e["key"]: 1 + (e["key"] == lost["key"]) for e in pym}
    for e in pym:
        r = json.loads(run.record("pymc_qs", e["key"]).read_text())
        assert r["status"] == "ok" and r["final"] and set(r["roi_mean"]) == set(TRUTH)
        assert r["attempts"] == 1 + (e["key"] == lost["key"])
    assert b["ended"] and b["reserved_usd"] == 0.0 and b["n_done"] == len(pym)
    assert b["n_failed"] == 1
    secs = lost_s + 30.0 * len(pym)  # the lost try, then one ok record (30 s) per world
    assert b["container_seconds"] == pytest.approx(secs)
    assert b["measured_usd"] == pytest.approx(round(secs * exam.usd_per_second("pymc_qs"), 4))
    log = (run.dir / "run.log").read_text()
    assert f"{lost['key']}: {'infra' if lost_s < 3600 else 'timeout'} try 1" in log


def test_calls_in_flight_stay_reserved_when_no_new_call_fits(hd, tmp_path, monkeypatch):
    """Near the study limit (room for one call at the hour), the driver runs one call at a
    time: a chunk that fits no new call leaves the reservation alone, and every published
    reservation covers the calls already running at the hour."""
    import exam

    from caliper_sim.lab import budget

    led = budget.load_ledger()
    worst = hd.TIMEOUT_S * exam.usd_per_second("pymc_qs") * budget.overhead(led)
    f = budget.overhead(led)
    others = sum(budget.batch_cost(x, f) for x in led["batches"])
    limit = others + 1.5 * worst
    seen, pym, _run, b, chunks = _drive(hd, tmp_path, monkeypatch, lambda k: None,
                                        limit=lambda led: limit)  # fmt: skip
    assert seen == {e["key"]: 1 for e in pym} and b["n_done"] == len(pym)
    assert chunks and max(n for _, n, _ in chunks) == 1
    assert any(n == 0 and run_ > 0 for run_, n, _ in chunks)  # a chunk that fit nothing
    for run_, _n, reserved in chunks:
        assert reserved >= run_ * worst - 1e-6


def test_plan_refuses_to_redraw_a_started_run(hd, tmp_path, monkeypatch):
    """`plan --force` over a run with prep or records would keep the old work under the
    same keys for redrawn worlds; it is refused."""
    import argparse

    run, _ = _fixture(hd, tmp_path)
    monkeypatch.setattr(hd, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(hd, "WORK", tmp_path / "work")
    with pytest.raises(SystemExit, match="new run name"):
        hd.cmd_plan(argparse.Namespace(name="tiny", salt="test", force=True))


def test_not_ready_is_only_the_poll(hd):
    import modal

    assert hd.not_ready(TimeoutError()) and hd.not_ready(modal.exception.TimeoutError())
    assert not hd.not_ready(modal.exception.FunctionTimeoutError("hour"))
    assert not hd.not_ready(RuntimeError("crash"))
    assert hd.call_status(modal.exception.FunctionTimeoutError("x"), 10.0) == "infra"
    assert hd.call_status(modal.exception.FunctionTimeoutError("x"), 3600.0) == "timeout"
    assert hd.call_status({"status": "ok"}, 1.0) == "ok"
