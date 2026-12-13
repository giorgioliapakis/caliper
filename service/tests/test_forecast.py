"""Forecast, act, check (queue item 8): the predictions' rules in the product (D693)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from caliper.forecast import core

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "bench" / "forecast" / "frozen.json"


def test_the_products_rules_are_the_holdouts_frozen_ones():
    """calibration.json copies what D691 froze and D692 confirmed: a changed number here
    is a new rule, which needs its own holdout."""
    import hashlib

    cal = core.calibration()
    raw = FROZEN.read_bytes()
    fr = json.loads(raw)
    assert cal["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert cal["registration"] == fr["registration"] == "D691"
    assert cal["shift"]["pits"] == fr["shift"]["pits"]
    assert cal["shift"]["base_rate"] == fr["shift"]["base_rate"]
    k = fr["kpi"]["h26"]
    assert cal["kpi"]["centre"] == fr["kpi"]["centre"] == "seasonal"
    assert (cal["kpi"]["floor"], cal["kpi"]["m"]) == (k["floor"], k["m"])
    for band in ("naive_shrunk", "pooled"):
        for lv in core.KPI_LEVELS:
            assert cal["kpi"][band][lv] == k[band][lv]
    held = json.loads((FROZEN.parent / "holdout_fc-hold.json").read_text())
    shipped = held["shift"]["results"]["guarded:0.8:10:0.05"]
    rel = cal["suggested_shift_reliability"]
    assert rel["plans"] == shipped["n"] == 19
    assert rel["came_true"] == shipped["base_rate_holdout"]
    assert rel["stated_chance_gain"] == shipped["reliability_raw"][0]["stated"]


def test_kpi_ranges_are_the_holdouts_band():
    k = core.calibration()["kpi"]
    r, band = core.kpi_ranges(1000.0, 0.2)
    s = np.sqrt(0.2**2 + k["m"] ** 2)
    assert band == "naive_shrunk"
    assert r["0.9"] == pytest.approx([1000 * np.exp(z * s) for z in k["naive_shrunk"]["0.9"]])
    assert r["0.9"][0] < r["0.8"][0] < 1000 < r["0.8"][1] < r["0.9"][1]
    # a tiny scale is floored, none falls back to the pooled band
    assert core.kpi_ranges(1000.0, 1e-6)[0] == core.kpi_ranges(1000.0, k["floor"])[0]
    r, band = core.kpi_ranges(1000.0, None)
    assert band == "pooled"
    assert r["0.8"] == pytest.approx([1000 * np.exp(z) for z in k["pooled"]["0.8"]])


def test_naive_scale_and_the_seasonal_centre_match_the_bench():
    import sys

    sys.path.insert(0, str(ROOT / "bench" / "forecast"))
    sys.path.insert(0, str(ROOT / "bench" / "exam-dev"))
    sys.path.insert(0, str(ROOT / "bench" / "final-exam"))
    import kpi_band
    import kpi_dev

    rng = np.random.default_rng(0)
    y = 100 + 10 * np.sin(np.arange(80) / 8) + rng.normal(0, 3, 80)
    full = np.ones(80, bool)
    full[30] = False
    ne = kpi_band.naive_errors(y, full)
    assert core.naive_scale(y, full) == pytest.approx(float(np.sqrt(np.mean(np.square(ne)))))
    assert core.naive_scale(y[:16], full[:16]) is None
    nm = rng.normal(50, 5, (7, 80))
    weeks = np.arange(80 + 10, 80 + 36)
    got, used = core.seasonal_nonmedia(nm, weeks)
    want, wused = kpi_dev._baseline(nm, "seasonal", weeks)
    assert used == wused == "seasonal" and np.array_equal(got, want)
    got, used = core.seasonal_nonmedia(nm[:, :50], weeks - 30)
    want, wused = kpi_dev._baseline(nm[:, :50], "seasonal", weeks - 30)
    assert used == wused == "last4" and np.array_equal(got, want)


def test_the_recalibration_is_the_holdouts_map():
    """For item 9's hypothetical shifts: the chance and the range as `holdout.py` judged
    them (a value is inside the recalibrated range iff the holdout counted it covered)."""
    import sys

    sys.path.insert(0, str(ROOT / "bench" / "forecast"))
    import holdout

    pits = np.asarray(core.calibration()["shift"]["pits"], float)
    for c in (0.05, 0.3, 0.5, 0.7, 0.95):
        assert core.recalibrated_chance(c) == pytest.approx(
            float(1 - holdout._recal(pits, np.array([1 - c]))[0])
        )
    gains = np.random.default_rng(1).normal(0, 1, 20000)
    for lv in (0.8, 0.9):
        lo, hi = core.recalibrated_range(gains, lv)
        a = (1 - lv) / 2
        # the ends sit where the holdout's map crosses a and 1 - a (to the draws' grain)
        r_lo = holdout._recal(pits, np.array([float((gains < lo).mean())]))[0]
        r_hi = holdout._recal(pits, np.array([float((gains <= hi).mean())]))[0]
        assert abs(r_lo - a) < 0.01 and abs(r_hi - (1 - a)) < 0.01, (lv, r_lo, r_hi)
        # well inside and well outside, the holdout agrees
        for v, inside in ((lo - 0.3, False), ((lo + hi) / 2, True), (hi + 0.3, False)):
            pit = float((gains < v).mean())
            cal = holdout._recal(pits, np.array([pit]))[0]
            assert (0 < pit < 1 and a <= cal <= 1 - a) == inside, (lv, v)


def test_the_measured_reliability_is_only_for_the_measured_rule():
    """D692 measured the shipped re-plan; other settings get no reliability numbers."""
    from dataclasses import replace

    from caliper.forecast.service import as_tested
    from caliper.voi.service import Options

    shipped = Options(gate=0.8)
    assert as_tested(shipped)
    assert as_tested(Options.from_params(shipped.to_params()))
    for other in (
        replace(shipped, gate=0.9),
        replace(shipped, loss_guard=None),
        replace(shipped, widen="calibrated"),
        replace(shipped, horizon_weeks=13),
    ):
        assert not as_tested(other)


def test_raw_summary():
    g = np.arange(-50, 150, dtype=float)
    s = core.raw_summary(g)
    assert s["chance_gain"] == pytest.approx(149 / 200)
    assert s["ranges"]["0.9"][0] < s["ranges"]["0.8"][0] < s["median"] < s["ranges"]["0.8"][1]


def test_the_predictions_schema_is_exported():
    from caliper.contracts import EXPORTED

    assert "predictions" in EXPORTED
    assert (ROOT / "contracts" / "schemas" / "predictions.schema.json").exists()


@pytest.mark.db
def test_cli_forecast_records_replayable_dated_predictions(tmp_path, db_engine, monkeypatch):  # noqa: ANN001
    import uuid

    from service_testkit import agent_token
    from typer.testing import CliRunner

    from caliper.cli.main import app
    from caliper.config import SafetyCaps
    from caliper.contracts.forecast import Predictions
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace
    from caliper_sim.serve import main as sim

    ws = f"ws_fc_{uuid.uuid4().hex[:6]}"
    with session_scope() as s:
        ensure_workspace(s, ws, "forecast tests", SafetyCaps())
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

    out = tmp_path / "p" / "predictions.json"
    code, env = cli("forecast", adv_id, "-w", ws, "--token", tok, "--out", str(out))
    assert code == 0 and env["ok"], env["errors"]
    pred = Predictions.model_validate(json.loads(out.read_text()))
    assert pred.forecast_run_id == env["data"]["run_id"]
    assert (pred.fit_run_id, pred.advice_run_id) == (fit_id, adv_id)
    today = next(k for k in pred.kpi_forecasts if k.plan == "today")
    assert today.window.weeks == 26 and today.window.first_day > pred.data_end
    assert today.band == "naive_shrunk" and today.brand_scale is not None
    lo9, hi9 = today.ranges["0.9"]
    lo8, hi8 = today.ranges["0.8"]
    assert 0 < lo9 < lo8 < today.median < hi8 < hi9
    g = adv["data"]["gated"]
    assert (pred.shift is not None) == bool(g["moves"])
    if pred.shift is not None:
        # the same plan and the same chance the advice stated
        assert pred.shift.multipliers == g["multipliers"]
        assert pred.shift.chance_gain == pytest.approx(g["chance_gain"])
        assert pred.shift.gain_mean == pytest.approx(g["gain_mean"])
        assert not pred.shift.checkable and not pred.shift.recalibrated
        assert {k.plan for k in pred.kpi_forecasts} == {"today", "suggested"}
    code, rep = cli("replay", env["data"]["run_id"])
    assert code == 0 and rep["data"]["match"] is True, rep

    code, bad = cli("forecast", fit_id, "-w", ws, "--token", tok)
    assert code != 0 and bad["errors"][0]["code"] == "E_FORECAST_ADVICE"

    # D695: the same fit's forecast under the spend that ran. Spend equal to today's plan
    # gives today's forecast (same seed, same rules) ...
    import datetime as dt
    from types import SimpleNamespace

    from caliper.db import session_scope
    from caliper.forecast import service as fs

    with session_scope() as s:
        dc = fs.decision(s, adv_id)
        n = dc.start_week + core.KPI_WEEKS
        plan0 = np.asarray(dc.ctx.model.plan, float)[:, :, :n]
        day0 = dc.wk.dates[-1] + dt.timedelta(days=7)
        same = SimpleNamespace(
            dates=[day0 + dt.timedelta(days=i) for i in range(7 * n)],
            geo_names=list(dc.d.geos),
            channels=list(dc.d.channels),
            spend=np.repeat(plan0 / 7, 7, axis=2).transpose(0, 2, 1),
            start=day0,
            end=day0 + dt.timedelta(days=7 * n - 1),
        )
        ar = fs.as_run_forecast(dc, same, adv_id)
    assert ar["window"] == today.window.model_dump() and ar["plan"] == "as_run"
    assert ar["median"] == pytest.approx(today.median, rel=1e-9)
    for lv in core.KPI_LEVELS:
        assert ar["ranges"][lv] == pytest.approx(today.ranges[lv], rel=1e-9)
    assert ar["spend"] == pytest.approx(today.spend, rel=1e-9)

    # ... and `caliper check --as-run` scores it against the brand's later months
    later = tmp_path / "later"
    days = 420 + 7 * n + 14
    assert sim(["export", "--world", "us_dtc", "--n-days", str(days), "--out", str(later),
                "--clean"]) == 0  # fmt: skip
    code, chk = cli("check", str(out), str(later), "--as-run", "-w", ws, "--token", tok)
    assert code == 0 and chk["ok"], chk["errors"]
    by = {e["prediction_id"]: e for e in chk["data"]["checked"]}
    e = by["kpi.as_run"]
    assert e["status"] == "scored" and e["window"] == by["kpi.today"]["window"]
    assert e["actual"] == pytest.approx(by["kpi.today"]["actual"])
    assert not any(w["code"] == "W_CHECK_AS_RUN" for w in chk["warnings"]), chk["warnings"]
    s = chk["data"]["summary"]
    assert s["plan_ran"] == (1 if e["plan_ran"] or by["kpi.today"]["plan_ran"] else 0)
    # another workspace can't re-forecast this one's fit
    other = f"ws_fc2_{uuid.uuid4().hex[:6]}"
    with session_scope() as s:
        ensure_workspace(s, other, "forecast tests", SafetyCaps())
    code, chk = cli("check", str(out), str(later), "--as-run", "-w", other, "--no-write")
    assert code == 0 and "kpi.as_run" not in {e["prediction_id"] for e in chk["data"]["checked"]}
    assert any(w["code"] == "W_CHECK_AS_RUN" for w in chk["warnings"])
