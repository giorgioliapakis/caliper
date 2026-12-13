"""Value-of-information test ranking (`caliper.voi`, D350-D360): the engine's update
rules through the binding, the widening hook, the ranking on a real fit, and
`caliper recommend-test` / the MCP tool end to end."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("_caliper_engine")

import _caliper_engine as eng  # noqa: E402
from caliper.voi import text, widen  # noqa: E402
from caliper.voi.candidates import Candidate  # noqa: E402

# --- a toy decision: two channels, three levels each ---------------------------------


def _toy(n: int = 400):
    """Draw i says channel 0 returns r_i per unit (spread around break-even), channel 1
    returns exactly 1. Levels 0, 1, 2 units; a budget of 2 units; today 1 + 1."""
    r = 0.5 + (np.arange(n) + 0.5) / n
    mults = np.array([0.0, 1.0, 2.0])
    table = np.zeros((n, 2, 3))
    table[:, 0, :] = r[:, None] * mults[None, :]
    table[:, 1, :] = mults[None, :]
    cost = np.array([mults, mults])
    return table, cost, [True] * 6, [1, 1], 2.0, r


def _meas(signal, se, channels=None, above_only=False, pool=0.0):
    return {
        "signal": np.asarray(signal, float),
        "se": float(se),
        "carry": [1.0],
        "channels": channels or [],
        "above_only": above_only,
        "pool": pool,
    }


def test_rank_values_sharp_tests_near_perfect_information_and_vague_ones_near_zero():
    table, cost, allowed, sq, cap, r = _toy()
    res = eng.voi_rank(
        table, cost, allowed, sq, cap,
        [_meas(r, 1e-3), _meas(r, 0.2), _meas(r, 1e3)],
        units=200, n_outer=1000, seed=1, change_threshold=0.5, gain_threshold=0.01,
    )  # fmt: skip
    sharp, mid, vague = res["results"]
    assert res["evpi"] > 0
    assert sharp["evsi"] == pytest.approx(res["evpi"], abs=4 * sharp["evsi_se"] + 1e-3)
    assert vague["evsi"] < 0.05 * res["evpi"]
    assert vague["evsi"] < mid["evsi"] < sharp["evsi"]
    # at the prior mean every plan ties, so today's plan stays the status quo (D363);
    # a sharp readout then moves it whenever channel 0's ROI is 0.01 or more from
    # break-even (the gain threshold): 98% of draws
    assert list(res["decision"]) == [1, 1]
    assert sharp["p_change"] == pytest.approx(0.98, abs=0.02)
    assert mid["p_change"] > vague["p_change"]
    assert all(x["p_linear"] == 0.0 for x in res["results"])  # floor 0: always reweight


def test_the_ess_floor_switches_to_the_fallback_and_acting_uses_the_same_rule():
    table, cost, allowed, sq, cap, r = _toy()
    m = _meas(r, 1e-3, channels=[0])
    res = eng.voi_rank(table, cost, allowed, sq, cap, [m], units=200, n_outer=400, seed=2,
                       change_threshold=0.5, gain_threshold=0.01, min_ess=50.0)  # fmt: skip
    assert res["results"][0]["p_linear"] > 0.99
    # a sharp readout that says channel 0 is worth 1.4 per unit: put everything there
    up = eng.voi_update(table, cost, allowed, sq, cap, m, 1.4, units=200, min_ess=50.0)
    assert up["method"] == "linear" and up["weights"] is None and up["ess"] < 50
    assert list(up["choice"]) == [2, 0]
    # without the floor, reweighting
    up2 = eng.voi_update(table, cost, allowed, sq, cap, m, 1.4, units=200, min_ess=0.0)
    assert up2["method"] == "reweight" and len(up2["weights"]) == len(r)
    assert list(up2["choice"]) == [2, 0]


def test_fallback_scales_only_the_tested_channel_and_what_the_test_probed():
    table, cost, allowed, sq, cap, r = _toy()
    mean = table.mean(axis=0)
    # channel 0 tested, readout at half what the model expects
    m = _meas(r, 1e-6, channels=[0])
    up = eng.voi_update(table, cost, allowed, sq, cap, m, 0.5 * r.mean(), units=200, min_ess=1e9)
    v = np.asarray(up["value"])
    base = mean[0, 1]
    np.testing.assert_allclose(v[0], base + 0.5 * (mean[0] - base), rtol=1e-6)
    np.testing.assert_allclose(v[1], mean[1])  # untested: unchanged without pooling
    # pooled: the untested channel moves by theta^pool
    up = eng.voi_update(table, cost, allowed, sq, cap, _meas(r, 1e-6, [0], pool=1.0),
                        0.5 * r.mean(), units=200, min_ess=1e9)  # fmt: skip
    v = np.asarray(up["value"])
    np.testing.assert_allclose(v[1], mean[1, 1] + 0.5 * (mean[1] - mean[1, 1]), rtol=1e-6)
    # a heavy-up only probed above today's level: below it stays as the model said
    up = eng.voi_update(table, cost, allowed, sq, cap, _meas(r, 1e-6, [0], above_only=True),
                        0.5 * r.mean(), units=200, min_ess=1e9)  # fmt: skip
    v = np.asarray(up["value"])
    assert v[0, 0] == pytest.approx(mean[0, 0]) and v[0, 1] == pytest.approx(mean[0, 1])
    assert v[0, 2] == pytest.approx(base + 0.5 * (mean[0, 2] - base), rel=1e-6)


def test_widening_factors_keep_the_mean_or_the_median():
    chans = ["a", "b"]
    w = widen.flat(chans, 0.5, mode="mean")
    f = widen.factors(4000, chans, w, seed=3)
    np.testing.assert_allclose(f.mean(axis=0), 1.0, rtol=1e-12)
    assert 0.3 < np.std(np.log(f[:, 0])) < 0.7
    asym = widen.Widening({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 0.0}, mode="median")
    g = widen.factors(4000, chans, asym, seed=3)
    # only the lower side widens: half the factors stay at one, the rest fall below it
    assert np.mean(g[:, 0] == 1.0) == pytest.approx(0.5, abs=0.03) and g[:, 0].max() <= 1.0
    assert np.all(g[:, 1] == 1.0)
    assert widen.factors(10, chans, widen.flat(chans, 0.0)) is None
    with pytest.raises(ValueError):
        widen.Widening({"a": -1.0}, {"a": 0.0})


def test_widening_from_a_calibration_module_uses_its_taus():
    class FakeIv:
        def __init__(self, lo, hi):
            self.tau_low, self.tau_high, self.regime, self.note = lo, hi, "r", "n"

    class Fake:
        @staticmethod
        def load_table():
            return {"version": "t1", "metrics": {"roi": {"widest_tau": 2.0}}}

        @staticmethod
        def widen(lo, hi, f, table, version=""):
            return FakeIv(0.7, 0.2)

    roi = np.exp(np.random.default_rng(0).normal(0.5, 0.2, (500, 2)))
    w = widen.from_calibration(roi, ["a", "b"], None, module=Fake, mode="median")
    assert w.tau_low == {"a": 0.7, "b": 0.7} and w.tau_high == {"a": 0.2, "b": 0.2}
    assert "t1" in w.source
    assert w.scaled(0.5).tau_low["a"] == pytest.approx(0.35)


def test_sentences_say_what_a_test_is_worth_and_when_none_is():
    c = Candidate("go_dark", ("meta",), 6, 0.2).to_dict()
    row = {"candidate": c, "p_change": 0.3, "evsi": 12000.0, "cost": 3000.0,
           "net_value": 9000.0, "shift": {"meta": -500.0, "tv": 500.0}}  # fmt: skip
    s = text.candidate_sentence(row)
    assert s.startswith("Pausing meta for 6 weeks in 20% of regions has a 30% chance")
    assert "$12k" in s and "$3k" in s
    today = {"evpi": 50.0}
    none = {**row, "net_value": -1.0, "worth_it": False, "sentence": s}
    assert text.headline([none], today, 1e6).startswith(
        "By the model's estimate, no test is worth its cost now"
    )
    assert "barely changes" in text.headline([none], today, 1e6)
    # a worthwhile test is suggested as advice, never claimed as the best pick (D643)
    worth = {**none, "net_value": 9000.0, "worth_it": True}
    h = text.headline([worth], today, 1e6)
    assert h.startswith("Highest estimated value (advice, not a proven pick)")
    assert "Recommended" not in h
    assert "random" in text.ADVICE_NOTE and "D642" in text.ADVICE_NOTE


# --- the ranking on a real (small) fit ------------------------------------------------


@pytest.fixture(scope="module")
def small_fit():
    """A small simulated brand, fitted quickly on the Rust core."""
    from caliper.engines.caliper_rust import ENGINE
    from caliper.voi import Panel, draws_from_fit
    from caliper_sim.lab import loop as lab_loop
    from caliper_sim.lab.grid import WorldTask
    from caliper_sim.lab.settings import Sampler, Settings
    from caliper_sim.worlds import simulate

    task = WorldTask("dev", "dtc", "small", "sampled", seed=0, index=0)
    cfg = task.config()
    world = simulate(cfg)
    ds, _, _ = lab_loop._load(lab_loop._history(world, cfg.n_days))
    s = Settings(sampler=Sampler(chains=2, warmup=150, draws=150))
    (spec, wk), _ = lab_loop._prepare(ds, s, 1)
    f = ENGINE.fit(spec, wk)
    d = draws_from_fit(spec, wk, f.draws)
    return d, Panel.from_dataset(ds, d.channels)


def test_recommend_ranks_candidates_with_sentences_and_is_deterministic(small_fit):
    from caliper.voi import Decision, Settings, recommend
    from caliper.voi.model import self_check

    d, panel = small_fit
    assert self_check(d) < 1e-6
    st = Settings(n_outer=128, seed=4, pool=0.5)
    out, ctx = recommend(d, panel, Decision(horizon_weeks=13, tail_weeks=4), settings=st)
    rows = out["candidates"]
    assert rows and [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    assert all(rows[i]["net_value"] >= rows[i + 1]["net_value"] for i in range(len(rows) - 1))
    designs = {r["candidate"]["design"] for r in rows}
    assert {"go_dark", "heavy_up", "flighting"} <= designs
    for r in rows:
        # the posterior gain is never negative; the realised gain (the value) can be,
        # when the update rule's plan does worse than today's in the model's own world
        assert r["evsi_posterior"] >= 0 and 0 <= r["p_change"] <= 1 and r["readout_se"] > 0
        assert math.isfinite(r["evsi"]) and math.isfinite(r["evsi_se"])
        assert r["sentence"].endswith(".") and "chance of changing your plan" in r["sentence"]
        assert r["evsi"] <= out["today"]["evpi"] + 4 * r["evsi_se"] + 1e-6
    assert out["headline"] and out["advice_note"] == text.ADVICE_NOTE
    assert (out["recommended"] is None) == (not rows[0]["worth_it"])
    assert out["timing"]["n_candidates"] == len(rows) + len(out["skipped"])
    again, _ = recommend(d, panel, Decision(horizon_weeks=13, tail_weeks=4), settings=st)
    assert [r["evsi"] for r in again["candidates"]] == [r["evsi"] for r in rows]
    # acting on a readout goes through the same rule
    from caliper.voi.rank import act

    key = rows[0]["candidate"]["key"]
    m = ctx.measurements[key]
    a = act(ctx, key, float(np.mean(m["signal"])), m["se"], st.min_ess, st.pool)
    assert a["method"] in ("reweight", "linear") and len(a["multipliers"]) == len(d.channels)


def test_widening_raises_the_value_of_information(small_fit):
    from caliper.voi import Decision, Settings, recommend

    d, panel = small_fit
    dec = Decision(horizon_weeks=13, tail_weeks=4)
    raw, _ = recommend(d, panel, dec, settings=Settings(n_outer=64, seed=1))
    wide, _ = recommend(
        d, panel, dec, settings=Settings(n_outer=64, seed=1, widening=widen.flat(d.channels, 0.5))
    )
    assert wide["today"]["evpi"] > raw["today"]["evpi"]
    assert wide["model_error_applied"] and not raw["model_error_applied"]
    sp = wide["roi_spread"][d.channels[0]]
    assert sp["widened_hi"] - sp["widened_lo"] > sp["roi_hi"] - sp["roi_lo"]


def test_the_merged_interval_calibration_plugs_into_the_hook(small_fit):
    """With `caliper.interval_calibration` installed (PR #36), `from_calibration` reads its
    table: every channel gets taus from it and a note saying which regime."""
    from caliper import interval_calibration as ic

    d, _ = small_fit
    f = ic.Features(n_geos=None, n_weeks=None, n_channels=len(d.channels), rhat_max=None)
    w = widen.from_calibration(d.roi, d.channels, f, mode="mean")
    assert w is not None and set(w.tau_low) == set(d.channels)
    assert w.source.startswith("interval calibration") and d.channels[0] in w.notes
    assert all(t >= 0 for t in (*w.tau_low.values(), *w.tau_high.values()))


# --- `caliper recommend-test` and the MCP tool, end to end --------------------------------


@pytest.mark.db
def test_cli_recommend_test_records_a_replayable_run(tmp_path, db_engine, monkeypatch):  # noqa: ANN001
    import uuid

    from service_testkit import agent_token
    from typer.testing import CliRunner

    from caliper.cli.main import app
    from caliper.config import SafetyCaps
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace
    from caliper_sim.serve import main as sim

    ws = f"ws_voi_{uuid.uuid4().hex[:6]}"
    with session_scope() as s:
        ensure_workspace(s, ws, "VOI tests", SafetyCaps())
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    demo = tmp_path / "demo"
    assert (
        sim(["export", "--world", "us_dtc", "--n-days", "420", "--out", str(demo), "--clean"]) == 0
    )
    runner = CliRunner()

    def cli(*args: str) -> tuple[int, dict]:
        res = runner.invoke(app, [*args, "--json"])
        return res.exit_code, json.loads(res.stdout)

    code, env = cli("data", "load", "-w", ws, str(demo))
    assert code == 0 and env["ok"], env["errors"]
    snap = env["data"]["snapshot_id"]
    chans = ["meta", "google_search", "tiktok", "pinterest"]
    spec = {
        "kpi": "revenue",
        "channels": [{"name": c, "spend_column": f"{c}_spend"} for c in chans],
        "sampler": {"chains": 2, "warmup": 100, "draws": 100, "seed": 3},
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    tok = agent_token(ws)
    code, fit = cli("fit", "-w", ws, "--spec", str(tmp_path / "spec.json"), "--snapshot", snap,
                    "--token", tok)  # fmt: skip
    assert code == 0 and fit["ok"], fit["errors"]
    fit_id = fit["data"]["run_id"]

    # the MCP tool first, on the fresh fit: the workspace's latest fit by default, and
    # read-only (brief 6.6): no analysis run recorded and no draws cached
    from sqlalchemy import func, select

    from caliper import mcp
    from caliper.db.models import Run

    def n_runs() -> int:
        with session_scope() as s:
            return s.scalar(select(func.count()).select_from(Run).where(Run.workspace_id == ws))

    def objects() -> dict[str, float]:
        return {str(p): p.stat().st_mtime_ns for p in (tmp_path / "objects").rglob("*")}

    before, objs_before = n_runs(), objects()
    monkeypatch.setenv("CALIPER_TOKEN", tok)
    # force the refit path (no readable draws): it must still not write the cache
    from caliper import storage

    def no_cache(run_id, cfg=None):  # noqa: ANN001, ANN202
        raise FileNotFoundError(run_id)

    writes = []  # the cache write swallows errors, so record calls instead of raising

    def no_write(*a, **k):  # noqa: ANN002, ANN003, ANN202
        writes.append(a)

    with monkeypatch.context() as mp:
        mp.setattr(storage, "get_draws_table", no_cache)
        mp.setattr(storage, "put_draws", no_write)
        env = mcp.recommend_test(workspace=ws, weeks=[4], widen="0.3", top=2)
    assert env["ok"], env
    assert writes == []
    assert env["data"]["fit_run_id"] == fit_id and len(env["data"]["candidates"]) <= 2
    assert env["data"]["recorded"] is False and "run_id" not in env["data"]
    assert "W_VOI_ADVICE_ONLY" in {w["code"] for w in env["warnings"]}
    assert n_runs() == before
    assert objects() == objs_before
    monkeypatch.setenv("CALIPER_TOKEN", "")
    assert mcp.recommend_test(workspace=ws)["errors"][0]["code"] == "E_UNAUTHENTICATED"

    code, env = cli("recommend-test", fit_id, "-w", ws, "--weeks", "4,8", "--n-outer", "64",
                    "--widen", "0.3", "--top", "3")  # fmt: skip
    assert code == 0 and env["ok"], env["errors"]
    data = env["data"]
    assert data["fit_run_id"] == fit_id and len(data["candidates"]) <= 3
    assert data["n_candidates"] >= len(data["candidates"])
    assert data["headline"] and data["candidates"][0]["sentence"]
    assert data["advice_note"] == text.ADVICE_NOTE
    assert "W_VOI_ADVICE_ONLY" in {w["code"] for w in env["warnings"]}
    code, rep = cli("replay", data["run_id"])
    assert code == 0 and rep["data"]["match"] is True, rep
    # the second call reads the cached draws and gives the same ranking
    code, env2 = cli("recommend-test", fit_id, "-w", ws, "--weeks", "4,8", "--n-outer", "64",
                     "--widen", "0.3", "--top", "3")  # fmt: skip
    assert [c["evsi"] for c in env2["data"]["candidates"]] == [
        c["evsi"] for c in data["candidates"]
    ]

    assert "gated" not in data  # off by default
    # the opt-in gate (D476; the confident re-plan since D624), beside the ungated one, replayed
    code, env3 = cli("recommend-test", fit_id, "-w", ws, "--weeks", "4,8", "--n-outer", "64",
                     "--widen", "0.3", "--top", "3", "--gate", "0.9")  # fmt: skip
    assert code == 0 and env3["ok"], env3["errors"]
    g = env3["data"]["gated"]
    assert g["threshold"] == 0.9 and g["sentence"].startswith("Confident re-plan at 90%")
    assert g["rule"] == "confident"
    assert set(g["multipliers"]) == set(env3["data"]["today"]["multipliers"])
    assert set(g["changed"]) <= set(g["multipliers"]) and not set(g["changed"]) & set(
        g["not_informed"]
    )
    assert all(g["multipliers"][c] == 1.0 for c in g["not_informed"])
    code, rep = cli("replay", env3["data"]["run_id"])
    assert code == 0 and rep["data"]["match"] is True, rep
    code, bad = cli("recommend-test", fit_id, "-w", ws, "--gate", "0.3")
    assert code != 0 and bad["errors"][0]["code"] == "E_VOI_OPTION"

    code, bad = cli("recommend-test", fit_id, "-w", ws, "--shares", "1.5")
    assert code != 0 and bad["errors"][0]["code"] == "E_VOI_OPTION"
    code, bad = cli("recommend-test", "no_such_run", "-w", ws)
    assert code != 0 and bad["errors"][0]["code"] == "E_RUN_NOT_FOUND"


def test_options_are_validated_and_replay_is_strict():
    from caliper.voi.service import Options

    for bad in (
        {"shares": (0.0,)},
        {"shares": ()},
        {"weeks": (0,)},
        {"designs": ("holdout",)},
        {"min_multiplier": 1.2},
        {"max_multiplier": 0.9},
        {"cap_monthly": -1.0},
        {"pool": 2.0},
        {"n_outer": 0},
        {"widen": "wide"},
        {"gate": 0.4},
        {"gate": 1.0},
    ):
        with pytest.raises(ValueError):
            Options(**bad)
    o = Options(weeks=(4,), widen="calibrated")
    assert Options.from_params(json.loads(json.dumps(o.to_params()))) == o
    p = o.to_params()
    with pytest.raises(ValueError, match="missing"):
        Options.from_params({k: v for k, v in p.items() if k != "pool"})
    with pytest.raises(ValueError, match="unknown"):
        Options.from_params({**p, "extra": 1})
    # a run recorded before the gate existed (D476) replays with no gate; nothing else
    # may be missing
    assert Options.from_params({k: v for k, v in p.items() if k != "gate"}).gate is None
    g = Options(gate=0.9)
    assert Options.from_params(json.loads(json.dumps(g.to_params()))) == g


def test_an_infeasible_cap_is_a_clear_error_not_a_panic():
    table, cost, allowed, sq, _cap, _r = _toy(50)
    # channel 1 is fixed at 1 unit, channel 0 at least 0: a cap of 0.5 can't be met
    allowed = [True, True, True, False, True, False]
    with pytest.raises(ValueError, match="cap"):
        eng.voi_rank(table, cost, allowed, sq, 0.5, [_meas(table[:, 0, 1], 0.1)])


def test_the_decision_starts_after_the_longest_requested_test(small_fit):
    """A 12-week test pushes the decision past its readout (the default assumed 8)."""
    from caliper.voi import Decision, Settings
    from caliper.voi.rank import setup

    d, panel = small_fit
    dec = Decision(horizon_weeks=13, tail_weeks=4)
    st = Settings(n_outer=16, seed=0)
    ctx, cands = setup(d, panel, dec, settings=st, candidate_options={"weeks": (4, 12)})
    assert max(c.weeks for c in cands) == 12
    assert ctx.decision_start_week >= ctx.test_start_week + 12
    ctx8, _ = setup(d, panel, dec, settings=st, candidate_options={"weeks": (4, 8)})
    assert ctx8.decision_start_week == ctx.decision_start_week - 4
    with pytest.raises(ValueError, match="reads out"):
        setup(
            d,
            panel,
            Decision(horizon_weeks=13, tail_weeks=4, start_week=ctx.test_start_week + 6),
            settings=st,
            candidate_options={"weeks": (4, 8)},
        )


def test_calibrated_widening_sees_the_runs_configuration(monkeypatch):
    """D390: a run the table doesn't cover (here population-scaled, the default) is
    widened with the widest tau in the ranking too, not with in-range taus."""
    from types import SimpleNamespace

    from caliper.contracts import ModelSpec
    from caliper.voi import service, widen
    from caliper.voi.service import Options

    seen = {}
    monkeypatch.setattr(
        widen, "from_calibration", lambda roi, ch, f, module, mode: seen.setdefault("f", f)
    )
    spec = {
        "kpi": "revenue",
        "channels": [{"name": "a", "spend_column": "a"}],
        "knots": 26,
        "sampler": {"chains": 4, "warmup": 1000, "draws": 1000},
    }
    weekly = SimpleNamespace(geos=["g"] * 20, dates=list(range(104)), channels=["a"] * 6)

    def loaded(**kw):
        return SimpleNamespace(
            spec=ModelSpec.model_validate({**spec, **kw}),
            weekly=weekly,
            diagnostics={"rhat_max": 1.0},
        )

    d = SimpleNamespace(roi=None, channels=["a"])
    service._widening(Options(widen="calibrated"), d, loaded())
    assert any("geo_scale" in u or "scaled" in u for u in seen["f"].unsupported)
    seen.clear()
    service._widening(Options(widen="calibrated"), d, loaded(geo_scale="kpi"))
    assert seen["f"].unsupported == ()


def test_the_gate_keeps_only_changes_the_posterior_is_sure_of(small_fit):
    from caliper.voi import Decision, Settings, gate, recommend

    d, panel = small_fit
    out, ctx = recommend(
        d, panel, Decision(horizon_weeks=13, tail_weeks=4), settings=Settings(n_outer=64)
    )
    pb = ctx.problem
    path = gate.elimination_path(
        pb.table, pb.cost, pb.allowed, pb.status_quo, pb.cap, pb.decision.units
    )
    # it starts at the ungated re-plan and ends at today's plan
    assert [pb.grid[k] for k in path[0]["choice"]] == list(out["today"]["multipliers"].values())
    assert path[-1]["choice"] == list(pb.status_quo) and path[-1]["p"] == {}
    assert len(path) <= len(d.channels) + 1
    for q in (0.5, 0.9, 0.99):
        g = gate.channel_gated_plan(pb, q, d.channels)
        assert all(p >= q for p in g["kept"].values()) and all(p < q for p in g["held"].values())
        # within the cap itself (D624: before, up to `n_channels / units` over it)
        assert sum(g["spend"].values()) <= pb.cap * (1 + 1e-9)
        assert sum(out["today"]["spend"].values()) <= pb.cap * (1 + 1e-9)
        assert gate.sentence(g).startswith(f"Gated at {round(100 * q)}%")
        assert pb.roi_width is not None and len(pb.roi_width) == len(d.channels)
        assert all(0 < w < 3 for w in pb.roi_width)  # the posterior's log sd over the prior's
        c = gate.gated_plan(pb, q, d.channels)
        assert c["rule"] == "confident" and sum(c["spend"].values()) <= pb.cap * (1 + 1e-9)
        assert gate.sentence(c).startswith(f"Confident re-plan at {round(100 * q)}%")
    # a toy: a sure winner, a sure loser, a coin toss; the coin toss is held first
    rng = np.random.default_rng(0)
    cost = np.array([100.0, 100.0, 100.0])[:, None] * np.array([0.5, 1.0, 1.5])[None, :]
    roi = np.stack([np.full(1000, 2.0), np.full(1000, 0.5), rng.normal(1, 1, 1000)], axis=1)
    p = gate.elimination_path(roi[:, :, None] * cost[None], cost, [True] * 9, [1, 1, 1], 300, 300)
    assert p[0]["choice"] == [2, 0, 0] and p[1]["choice"] == [2, 0, 1]
    assert gate.channel_gate(p, 0.9) == [2, 0, 1] and gate.channel_gate(p, 0.5) == [2, 0, 0]


def test_the_gate_keeps_the_cuts_a_reduced_cap_forces():
    """D477 (review repro): two $100 channels and a $150 cap. Holding both at today's
    level is infeasible, so the gate can't hold every change back: it keeps the cut the
    cap forces, names it, and still returns a plan within the cap."""
    from types import SimpleNamespace

    from caliper.voi import gate

    grid = np.array([0.5, 1.0, 1.5])
    cost = np.array([100.0, 100.0])[:, None] * grid[None, :]
    rng = np.random.default_rng(1)
    roi = np.stack([rng.normal(1.2, 1.0, 500), rng.normal(1.1, 1.0, 500)], axis=1)
    table = roi[:, :, None] * cost[None]
    allowed, sq, cap = [True] * 6, [1, 1], 150.0
    ungated = gate._decide(table.mean(axis=0), cost, allowed, sq, cap, 300)
    assert cost[[0, 1], ungated].sum() <= cap
    path = gate.elimination_path(table, cost, allowed, sq, cap, 300)
    assert path[-1]["p"] == {} and path[-1]["forced"]
    pb = SimpleNamespace(
        table=table, cost=cost, allowed=allowed, status_quo=sq, cap=cap, grid=grid,
        decision=SimpleNamespace(units=300),
    )  # fmt: skip
    for q in (0.5, 0.9, 0.999):
        g = gate.channel_gated_plan(pb, q, ["a", "b"])
        assert sum(g["spend"].values()) <= cap
        c = gate.gated_plan(pb, q, ["a", "b"])  # the confident re-plan (D624) too
        assert c["forced"] and sum(c["spend"].values()) <= cap
    # at the strictest gate everything holdable is held; the forced cut stays and is named
    g = gate.channel_gated_plan(pb, 1.01, ["a", "b"])
    assert g["forced"] and sum(g["spend"].values()) <= cap
    assert "spending cap requires" in gate.sentence(g)


def test_report_limits_on_a_real_model(small_fit):
    """D646: the limits `caliper report --intake` passes. Every channel fixed (both
    multipliers 1) runs and moves nothing; a monthly budget below what fixed channels and
    the cut limit allow is refused with the cap error the report falls back from."""
    from caliper.voi import Decision, Settings, gate, recommend

    d, panel = small_fit
    st = Settings(n_outer=16, seed=0)
    out, ctx = recommend(
        d, panel, Decision(horizon_weeks=13, tail_weeks=4, max_multiplier=1, min_multiplier=1),
        settings=st,
    )  # fmt: skip
    g = gate.gated_plan(ctx.problem, 0.8, d.channels)
    assert not g["moves"] and not g["changed"] and not g["forced"]
    with pytest.raises(ValueError, match="cap"):
        recommend(
            d, panel, Decision(horizon_weeks=13, tail_weeks=4, cap_monthly=1.0), settings=st
        )  # fmt: skip
