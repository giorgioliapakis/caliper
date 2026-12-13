"""Budget scenarios with probabilities (queue item 9): the product's rules (D700)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from caliper.forecast import core
from caliper.forecast import scenarios as sc

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench" / "scenarios"


def test_the_products_maps_are_the_holdouts_frozen_ones():
    """scenario_calibration.json copies what D698 froze and D699 measured: a changed number
    here is a new rule, which needs its own holdout."""
    cal = sc.calibration()
    raw = (BENCH / "frozen.json").read_bytes()
    fz = json.loads(raw)
    assert cal["source_sha256"] == hashlib.sha256(raw).hexdigest()
    held = json.loads((BENCH / "holdout_sc-hold.json").read_text())
    assert held["frozen_sha256"] == cal["source_sha256"]
    assert not held["void"] and cal["holdout_worlds"] == held["worlds"]["scored"] == 74
    for g in ("down", "up", "flat"):
        c, h = cal["groups"][g], held["groups"][g]
        assert c["pits"] == fz["groups"][g]["pits"]
        assert c["base_rate"] == fz["groups"][g]["base_rate"]
        # every group passed, which is what licenses stating its recalibrated numbers
        assert h["pass"] is True
        for k, v in c["holdout"].items():
            assert v == h[k]
        for kind, m in c["holdout_by_kind"].items():
            assert all(m[k] == h["by_kind"][kind][k] for k in m)
        assert c["holdout_kpi_raw90"] == h["kpi_raw90"]


def _bench_holdout():
    """bench/scenarios/holdout.py under its own name (bench/forecast has a `holdout` too)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("scen_holdout", BENCH / "holdout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("group", ["down", "up", "flat"])
def test_recalibration_is_the_holdouts_rule(group):
    """A value is inside the recalibrated range iff `holdout.py` would count it covered,
    and the chance is 1 - R(1 - c), with the group's map."""
    holdout = _bench_holdout()

    pits = np.asarray(sc.calibration()["groups"][group]["pits"], float)
    R = holdout._cdf(pits)
    for c in (0.05, 0.3, 0.5, 0.7, 0.95):
        assert core.recalibrated_chance(c, pits) == pytest.approx(float(1 - R(1 - c)))
    gains = np.random.default_rng(2).normal(0, 1, 20000)
    s = sc.profit_summary(gains, group)
    for lv in ("0.8", "0.9"):
        rng = s["recalibrated"]["ranges"][lv]
        if rng is None:
            continue
        lo, hi = rng
        a = (1 - float(lv)) / 2
        for v, inside in ((lo - 0.3, False), ((lo + hi) / 2, True), (hi + 0.3, False)):
            pit = float((gains < v).mean())
            assert (0 < pit < 1 and a <= R(pit) <= 1 - a) == inside, (group, lv, v)
    # the recalibrated centre sits where the map crosses 0.5, inside the 50% range
    med = s["recalibrated"]["median"]
    assert abs(R(float((gains <= med).mean())) - 0.5) < 0.01
    lo, hi = s["recalibrated"]["ranges"]["0.5"]
    assert lo <= med <= hi
    # D692's single map is the default and unchanged
    assert core.recalibrated_chance(0.7) == core.recalibrated_chance(
        0.7, core.calibration()["shift"]["pits"]
    )


def test_requests_resolve_to_the_holdouts_kinds():
    chans = ["a", "b", "c"]
    ps = np.array([100.0, 50.0, 0.0])
    std = [sc.resolve(r, chans, ps) for r in sc.standard(chans, ps)]
    assert [x["id"] for x in std] == [
        "total.x0.8", "total.x0.9", "total.x1.1", "total.x1.25", "pause.a", "pause.b",
    ]  # fmt: skip
    assert all(x["size"] == "tested" for x in std)
    assert std[0]["multipliers"] == {"a": 0.8, "b": 0.8}  # channels with no spend left out
    r = sc.resolve(sc.parse_shift("a:b"), chans, ps)
    assert r["multipliers"] == {"a": 0.8, "b": pytest.approx(1.4)} and r["size"] == "tested"
    assert sc.resolve(sc.parse_shift("a:b:0.1"), chans, ps)["size"] == "untested"
    assert sc.resolve({"kind": "total", "factor": 1.2}, chans, ps)["size"] == "between_tested"
    assert sc.resolve({"kind": "total", "factor": 0.5}, chans, ps)["size"] == "untested"
    # between two tested sizes of its own direction only
    assert sc.resolve({"kind": "total", "factor": 0.85}, chans, ps)["size"] == "between_tested"
    for f in (0.95, 1.05, 1.3):
        assert sc.resolve({"kind": "total", "factor": f}, chans, ps)["size"] == "untested"
    assert sc.direction("shift", 0.0) == "flat"
    assert sc.direction("total", 10.0) == "up" and sc.direction("pause", -5.0) == "down"
    for bad, code in (
        ({"kind": "pause", "channel": "z"}, "E_SCENARIO_CHANNEL"),
        ({"kind": "pause", "channel": "c"}, "E_SCENARIO_NO_SPEND"),
        ({"kind": "total", "factor": 1.0}, "E_SCENARIO_SIZE"),
        ({"kind": "total", "factor": 4.0}, "E_SCENARIO_SIZE"),
        (sc.parse_shift("a:c"), "E_SCENARIO_NO_SPEND"),
        (sc.parse_shift("a:a"), "E_SCENARIO_REQUEST"),
        (sc.parse_shift("a:b:0"), "E_SCENARIO_SIZE"),
    ):
        with pytest.raises(sc.ScenarioError) as e:
            sc.resolve(bad, chans, ps)
        assert e.value.code == code, bad
    # the receiver may reach 3x its planned spend, not more
    assert sc.resolve(sc.parse_shift("a:b:1"), chans, ps)["multipliers"]["b"] == pytest.approx(3)
    with pytest.raises(sc.ScenarioError) as e:
        sc.resolve(sc.parse_shift("a:b:1"), chans, np.array([110.0, 50.0, 0.0]))
    assert e.value.code == "E_SCENARIO_SIZE"
    with pytest.raises(sc.ScenarioError):
        sc.parse_shift("a")
    with pytest.raises(sc.ScenarioError):
        sc.parse_shift("a:b:x")


def test_the_scenario_schema_is_exported():
    from caliper.contracts import EXPORTED

    assert "scenario_set" in EXPORTED
    assert (ROOT / "contracts" / "schemas" / "scenario_set.schema.json").exists()


@pytest.mark.db
def test_cli_scenario_records_replayable_scenarios(tmp_path, db_engine, monkeypatch):  # noqa: ANN001
    import sys
    import uuid

    from service_testkit import agent_token
    from typer.testing import CliRunner

    from caliper.cli.main import app
    from caliper.config import SafetyCaps
    from caliper.contracts.scenario import ScenarioSet
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace
    from caliper_sim.serve import main as sim

    ws = f"ws_sc_{uuid.uuid4().hex[:6]}"
    with session_scope() as s:
        ensure_workspace(s, ws, "scenario tests", SafetyCaps())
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
    code, adv = cli("recommend-test", fit_id, "-w", ws, "--weeks", "4", "--n-outer", "16",
                    "--gate", "0.8", "--top", "1", "--token", tok)  # fmt: skip
    assert code == 0 and adv["ok"], adv["errors"]
    adv_id = adv["data"]["run_id"]

    out = tmp_path / "scenarios.json"
    code, env = cli("scenario", adv_id, "-w", ws, "--token", tok, "--out", str(out))
    assert code == 0 and env["ok"], env["errors"]
    res = ScenarioSet.model_validate(json.loads(out.read_text()))
    assert res.advice_run_id == adv_id and res.fit_run_id == fit_id and res.valued
    ids = [x.id for x in res.scenarios]
    assert ids[:4] == ["total.x0.8", "total.x0.9", "total.x1.1", "total.x1.25"]
    assert {i for i in ids if i.startswith("pause.")} == {f"pause.{c}" for c in chans}
    by = {x.id: x for x in res.scenarios}
    assert by["total.x0.8"].direction == "down" and by["total.x1.1"].direction == "up"
    assert by["total.x0.8"].spend_change_pct == pytest.approx(-20.0)
    for x in res.scenarios:
        p = x.profit_change
        assert x.holdout.measured_on == "kind" and x.size == "tested"
        lo, hi = p.raw.ranges["0.9"]
        assert lo <= p.raw.ranges["0.8"][0] <= p.median <= p.raw.ranges["0.8"][1] <= hi
        assert 0 <= p.raw.chance_gain <= 1 and 0 <= p.recalibrated.chance_gain <= 1
    # raising spend on a fit that under-rates the margin: the map widens raises' ranges up
    up = by["total.x1.25"].profit_change
    if up.recalibrated.ranges["0.9"] is not None:
        assert up.recalibrated.ranges["0.9"][1] >= up.raw.ranges["0.9"][1]

    # the product's arithmetic is the one the holdout scored (`scen_dev.scenario_draws`)
    for p in (ROOT / "bench" / "final-exam", ROOT / "bench" / "exam-dev",
              ROOT / "bench" / "forecast", BENCH):  # fmt: skip
        sys.path.insert(0, str(p))
    import scen_dev

    from caliper.forecast import service as fs

    with session_scope() as s:
        dc = fs.decision(s, adv_id)
        for x in res.scenarios:
            got = sc.scenario_draws(dc.ctx, x.multipliers)
            want = scen_dev.scenario_draws(dc.ctx, x.multipliers)
            assert np.array_equal(got[0], want[0]) and got[2] == want[2]
            assert float(np.median(got[0])) == pytest.approx(x.profit_change.median)

    code, rep = cli("replay", env["data"]["run_id"])
    assert code == 0 and rep["data"]["match"] is True, rep

    # asked-for scenarios; an untested size is warned about
    code, env = cli("scenario", adv_id, "-w", ws, "--token", tok, "--shift",
                    "meta:tiktok:0.2", "--total", "0.7")  # fmt: skip
    assert code == 0 and env["ok"], env["errors"]
    got = {x["id"]: x for x in env["data"]["scenarios"]}
    assert set(got) == {"shift.meta.tiktok.0.2", "total.x0.7"}
    assert got["shift.meta.tiktok.0.2"]["direction"] == "flat"
    assert abs(got["shift.meta.tiktok.0.2"]["spend_change"]) < 1e-6 * sum(
        res.planned_spend.values()
    )
    assert got["total.x0.7"]["holdout"]["measured_on"] == "direction"
    assert any(w["code"] == "W_SCENARIO_UNTESTED_SIZE" for w in env["warnings"])

    code, bad = cli("scenario", adv_id, "-w", ws, "--token", tok, "--pause", "nope")
    assert code != 0 and bad["errors"][0]["code"] == "E_SCENARIO_CHANNEL"
    code, bad = cli("scenario", fit_id, "-w", ws, "--token", tok)
    assert code != 0 and bad["errors"][0]["code"] == "E_FORECAST_ADVICE"
