"""M3 acceptance: a whole geo test on a simulated brand, end to end (package 7).

design -> setup audit (fails: a leftover exclusion on a control region) -> the agent's
setup_fix proposal, approved by a person, applied by the company's agent -> audit
passes -> launch proposed by the agent, approved by a person; the agent applies the
launch list on its effective day -> daily monitoring, with a leak injected by the
simulator's chaos (15% of delivery reaches the excluded regions 7 days after the
exclusions), detected and alerted with a fix proposal -> end (the reversal, applied on
its day) -> readout on the data after the post-period -> the readout calibrates the
MMM (`caliper fit --calibrate --readout`). Delivery in the test regions is checked
before, during and after the test, so the changes landed on the right days.

The brand is the us_dtc preset; the test sits before Meta's own lift study so the two
don't overlap. Light compute only: one small local fit. Nothing touches a real
platform; only the simulated company agent writes, and only to the simulators.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from statistics import NormalDist

import pytest
from guard_kit import GuardWorld, cli

pytestmark = pytest.mark.db

N_DAYS = 220
START = 140  # day index; Meta's default lift study runs days 178-205
LEAK = {"meta": {"leak_rules": [{"campaigns": "all", "fraction": 0.15, "delay_days": 7}]}}


def test_m3_geo_test_end_to_end(db_engine, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    pytest.importorskip("_caliper_engine")
    from caliper.db import session_scope
    from caliper.db.models import AuditLog, Calibration, Experiment, Proposal
    from caliper.decisions import DecisionError
    from caliper_sim.brands.presets import preset
    from caliper_sim.chaos import Chaos
    from caliper_sim.env import SimEnv

    env = SimEnv(
        preset("us_dtc", n_days=N_DAYS),
        chaos={k: Chaos.model_validate(v) for k, v in LEAK.items()},
    )
    gw = GuardWorld(env, tmp_path, monkeypatch)
    gw.set_today(gw.day(START - 1))  # the day before the test

    # design on the data the brand has today
    gw.load()
    start = gw.day(START)
    d = gw.design("meta", start, 14, "--post-days", "14")
    gw.eid = eid = d["experiment_id"]
    end = start + timedelta(days=13)
    treated, control = d["treatment_geos"], d["control_geos"]

    # the account as the company left it: an old exclusion on one of the control regions
    leftover = {"action": "exclude_geos", "channel": "meta", "platform": "meta",
                "campaigns": None, "geos": [control[0]], "effective_from": None}  # fmt: skip
    assert gw.agent_apply({"changes": [leftover]}, "meta") > 0

    # audit (agent token): it fails and proposes the fix; nothing changes until approved
    code, a = gw.guard("audit", eid, agent=True)
    assert a["data"]["status"] == "fail"
    checks = {c["check"]: c for c in a["data"]["checks"]}
    assert checks["holdout_exclusions"]["status"] == "fail"
    with pytest.raises(DecisionError) as exc:
        gw.launch(d)
    assert exc.value.problems[0].code == "E_AUDIT_FAILED"
    fix = gw.approve(a["data"]["proposal_id"])
    assert fix["platform_writes"] == 0
    undo = fix["change_list"]["changes"]
    assert {c["action"] for c in undo} == {"remove_geo_exclusions"}
    assert {g for c in undo for g in c["geos"]} == {control[0]}
    assert gw.agent_apply(fix["change_list"], "meta") > 0
    code, a = gw.guard("audit", eid)
    assert a["data"]["status"] != "fail", a["data"]["checks"]

    # launch: the agent proposes, a person approves, the change list is issued; the
    # company's agent applies it on its effective day (the first day of the test)
    rec = gw.launch(d)
    assert rec["platform_writes"] == 0 and rec["audited"]
    assert gw.agent_apply(rec["change_list"], "meta") == 0  # nothing before the start

    # monitoring, every morning of the test
    runs = gw.monitor_until(end + timedelta(days=1))
    before = gw.spend_in("meta", "meta", treated, start - timedelta(days=1))
    assert before > 0
    first_week = [gw.spend_in("meta", "meta", treated, start + timedelta(days=k))
                  for k in range(7)]  # fmt: skip
    assert max(first_week) < 0.01 * before, (before, first_week)  # held out from day one
    assert gw.spend_in("meta", "meta", control, start) > 0  # the control regions run as usual
    leaks = [(r["today"], al) for r in runs for al in r["new_alerts"] if al["kind"] == "leak"]
    assert len(leaks) == 1, [r["new_alerts"] for r in runs]
    seen, alert = leaks[0]
    # the exclusions took effect on the first day; the leak begins 7 days later
    leak_starts = start + timedelta(days=7)
    assert date.fromisoformat(alert["day"]) >= leak_starts
    assert leak_starts <= seen <= leak_starts + timedelta(days=3)
    leaked = gw.spend_in("meta", "meta", treated, leak_starts)
    assert 0.05 * before < leaked < 0.3 * before  # about 15% of usual
    with session_scope() as s:
        p = s.get(Proposal, alert["proposal_id"])
        assert p.type == "test_fix" and p.payload["kind"] == "stop_holdout_delivery"
        alerts = s.query(AuditLog).filter_by(action="experiment.alert", target=eid).all()
        assert len(alerts) == 1

    # the end: the reversal list, then the post-period
    code, e = cli("experiments", "end", eid, "-w", gw.ws)
    assert code == 0 and e["ok"], e["errors"]
    assert e["data"]["change_list"]["purpose"] == "reversal"
    gw.agent_apply(e["data"]["change_list"], "meta")
    due = e["data"]["readout_due"]

    # readout on the data after the post-period
    gw.set_today(end + timedelta(days=18))
    after = gw.spend_in("meta", "meta", treated, end + timedelta(days=2))
    assert after > 0.5 * before  # the reversal brought the regions back
    gw.load()
    code, ro = cli("readout", eid, "-w", gw.ws)
    assert code == 0 and ro["ok"], ro["errors"]
    r = ro["data"]
    assert r["analysis_end"] == due
    assert r["calibration_row"] is not None, r
    lo, hi = r["lift_ci"]
    assert lo < hi

    # the readout calibrates the MMM: a small local fit
    spec = {
        "kpi": "revenue",
        "time_grain": "week",
        "channels": [
            {"name": c, "spend_column": c} for c in ("google_search", "meta", "pinterest", "tiktok")
        ],
        "controls": [],
        "seasonality": "knots",
        "knots": 6,
        "sampler": {"chains": 1, "warmup": 100, "draws": 100, "seed": 1},
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    code, fit = cli(
        "fit", "--spec", str(path), "--calibrate", "--readout", r["run_id"], "-w", gw.ws,
        env={"CALIPER_TOKEN": gw.boss},
    )  # fmt: skip
    assert code == 0 and fit["ok"], fit["errors"]
    used = {c["channel"]: c for c in fit["data"]["calibration"]["channels"]}
    assert eid in json.dumps(used["meta"])
    # the likelihood the fit used is the readout's ROI over the test's own days
    row, lik = r["calibration_row"], used["meta"]["calibration"]
    assert row["unit"] == "roi" and lik["roi"] == pytest.approx(row["estimate"])
    assert lik["periods"] == [{"start": start.isoformat(), "end": end.isoformat()}]
    z = NormalDist().inv_cdf(0.5 + row["ci_level"] / 2)
    assert lik["roi_se"] == pytest.approx((row["ci_high"] - row["ci_low"]) / (2 * z), rel=0.05)
    with session_scope() as s:
        assert s.query(Calibration).filter_by(source_experiment_id=eid).one().channel == "meta"
        assert s.get(Experiment, eid).status == "calibrated"
