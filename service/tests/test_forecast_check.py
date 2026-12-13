"""`caliper check` (D694): later data against predictions.json's KPI forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from data_kit import DAYS, GEOS, base, day, write

from caliper.contracts.forecast import CheckLedger, Predictions
from caliper.forecast import check as ck

ROOT = Path(__file__).resolve().parents[2]


def _pred(first: int, last: int, median: float, spend: dict, *, run="analysis_fc1",
          suggested: dict | None = None, issued="2025-01-01") -> dict:  # fmt: skip
    def kf(plan: str, sp: dict) -> dict:
        return {
            "id": f"kpi.{plan}",
            "plan": plan,
            "window": {
                "first_day": day(first).isoformat(),
                "last_day": day(last).isoformat(),
                "weeks": (last - first + 1) // 7,
            },
            "kpi": "revenue",
            "median": median,
            "ranges": {"0.8": [median * 0.9, median * 1.1], "0.9": [median * 0.85, median * 1.2]},
            "band": "naive_shrunk",
            "centre": "last4",
            "brand_scale": 0.1,
            "spend": sp,
            "media_share": 0.2,
        }

    kpis = [kf("today", spend)] + ([kf("suggested", suggested)] if suggested else [])
    return Predictions.model_validate(
        {
            "issued_on": issued,
            "data_end": day(0).isoformat(),
            "kpi": "revenue",
            "kpi_is_revenue": True,
            "fit_run_id": "fit_1",
            "advice_run_id": "analysis_adv",
            "forecast_run_id": run,
            "fit_converged": True,
            "kpi_forecasts": kpis,
            "shift": None,
            "method": {},
            "caveats": [],
        }
    ).model_dump(mode="json")


def _truth(tables: dict, first: int, last: int) -> tuple[float, dict]:
    lo, hi = day(first), day(last)
    kpi = sum(r["value"] for r in tables["kpi_daily"] if lo <= r["date"] <= hi)
    spend: dict[str, float] = {}
    for r in tables["media_daily"]:
        if lo <= r["date"] <= hi:
            spend[r["channel_id"]] = spend.get(r["channel_id"], 0.0) + r["spend"]
    return kpi, spend


@pytest.fixture
def later(tmp_path):  # noqa: ANN001, ANN201
    m, t = base()
    return write(tmp_path / "later", m, t), t


def test_a_covered_window_is_scored_against_the_datas_kpi(later, tmp_path):  # noqa: ANN001
    src, t = later
    kpi, spend = _truth(t, 7, 34)
    moved = {"meta": spend["meta"] * 1.5, "tv": spend["tv"] * 0.5}
    p = tmp_path / "predictions.json"
    p.write_text(json.dumps(_pred(7, 34, kpi * 1.05, spend, suggested=moved)))
    got = ck.run_check(p, src, "2025-03-01")
    today, sugg = got["entries"]
    assert today["status"] == "scored" and today["actual"] == pytest.approx(kpi)
    assert today["held"] == {"0.8": True, "0.9": True} and today["side"] == "inside"
    assert today["log_error"] == pytest.approx(-float(__import__("math").log(1.05)))
    assert today["spend"]["close"] and today["spend"]["total_change"] == pytest.approx(0, abs=1e-9)
    # the spend that ran is today's plan, not the suggested one
    assert today["plan_ran"] is True and sugg["plan_ran"] is False
    assert sugg["spend"]["mix_distance"] > ck.MIX_TOLERANCE
    led = ck.merge(None, got["entries"])
    assert led["summary"]["plan_ran"] == 1 and led["summary"]["held"] == {"0.8": 1, "0.9": 1}
    CheckLedger.model_validate(led)


def test_a_miss_says_which_side(later, tmp_path):  # noqa: ANN001
    src, t = later
    kpi, spend = _truth(t, 0, 27)
    p = tmp_path / "predictions.json"
    p.write_text(json.dumps(_pred(0, 27, kpi * 0.8, spend)))  # actual 1.25x the centre
    (e,) = ck.run_check(p, src, "2025-03-01")["entries"]
    assert e["held"] == {"0.8": False, "0.9": False} and e["side"] == "above"


def test_windows_the_data_doesnt_reach_are_pending_or_not_covered(later, tmp_path):  # noqa: ANN001
    src, t = later
    _, spend = _truth(t, 0, 6)
    p = tmp_path / "a.json"
    p.write_text(json.dumps(_pred(28, DAYS + 6, 1e6, spend)))
    (e,) = ck.run_check(p, src, "2025-03-01")["entries"]
    assert e["status"] == "pending" and e["actual"] is None and e["plan_ran"] is None
    p.write_text(json.dumps(_pred(-7, 20, 1e6, spend)))
    (e,) = ck.run_check(p, src, "2025-03-01")["entries"]
    assert e["status"] == "not_covered"


def test_a_missing_kpi_day_leaves_the_sum_unknown_not_zero(tmp_path):  # noqa: ANN001
    m, t = base()
    gone = {(day(10), GEOS[1][0])}
    t["kpi_daily"] = [r for r in t["kpi_daily"] if (r["date"], r["geo_id"]) not in gone]
    src = write(tmp_path / "later", m, t)
    kpi, spend = _truth(t, 7, 34)
    p = tmp_path / "predictions.json"
    p.write_text(json.dumps(_pred(7, 34, kpi, spend)))
    (e,) = ck.run_check(p, src, "2025-03-01")["entries"]
    assert e["status"] == "incomplete" and e["actual"] is None
    assert e["observed_share"] == pytest.approx(1 - 1 / (28 * len(GEOS)))
    # a window clear of the gap still scores
    p.write_text(json.dumps(_pred(14, 41, kpi, spend)))
    (e,) = ck.run_check(p, src, "2025-03-01")["entries"]
    assert e["status"] == "scored"


def test_spend_far_from_every_plan_isnt_counted(later, tmp_path):  # noqa: ANN001
    src, t = later
    kpi, spend = _truth(t, 7, 34)
    p = tmp_path / "predictions.json"
    p.write_text(json.dumps(_pred(7, 34, kpi, {c: v * 1.3 for c, v in spend.items()})))
    (e,) = ck.run_check(p, src, "2025-03-01")["entries"]
    assert e["status"] == "scored" and e["plan_ran"] is False
    assert e["spend"]["total_change"] == pytest.approx(1 / 1.3 - 1)
    s = ck.merge(None, [e])["summary"]
    assert (s["scored"], s["plan_ran"]) == (1, 0) and "none for a plan that ran" in s["sentence"]


def test_spend_match_rules():
    m = ck.spend_match({"a": 110.0, "b": 0.0}, {"a": 100.0})
    assert m["close"] and m["total_change"] == pytest.approx(0.1) and m["mix_distance"] == 0
    m = ck.spend_match({"a": 50.0, "b": 50.0}, {"a": 100.0})
    assert not m["close"] and m["mix_distance"] == pytest.approx(0.5)
    assert not ck.spend_match({"a": 1.0}, {})["close"]
    assert ck.spend_match({}, {"a": 1.0})["mix_distance"] == 1.0


def test_the_kpi_must_match(tmp_path):  # noqa: ANN001
    m, t = base()
    m["kpi"] = {"name": "orders", "is_revenue": False, "revenue_per_kpi": 50.0}
    for r in t["kpi_daily"]:
        r["kpi_name"] = "orders"
    src = write(tmp_path / "later", m, t)
    p = tmp_path / "predictions.json"
    p.write_text(json.dumps(_pred(7, 34, 1.0, {"meta": 1.0})))
    with pytest.raises(ck.CheckError) as e:
        ck.run_check(p, src, "2025-03-01")
    assert e.value.code == "E_CHECK_KPI"


def test_a_report_folder_counts_each_set_once_and_the_ledger_keeps_scores(later, tmp_path):  # noqa: ANN001
    src, t = later
    kpi, spend = _truth(t, 7, 34)
    rep = tmp_path / "report"
    (rep / "predictions").mkdir(parents=True)
    one = json.dumps(_pred(7, 34, kpi, spend, run="analysis_a", issued="2025-01-01"))
    two = json.dumps(_pred(14, DAYS + 30, kpi, spend, run="analysis_b", issued="2025-02-01"))
    (rep / "predictions" / "2025-01-01-analysis_a.json").write_text(one)
    (rep / "predictions" / "2025-02-01-analysis_b.json").write_text(two)
    (rep / "predictions.json").write_text(two)
    got = ck.run_check(rep, src, "2025-03-01")
    assert got["sets"] == 2
    led = ck.merge(None, got["entries"])
    s = led["summary"]
    assert (s["scored"], s["pending"]) == (1, 1)
    assert ck.default_ledger(rep) == rep / "checks.json"
    assert ck.default_ledger(rep / "predictions" / "2025-01-01-analysis_a.json") == (
        rep / "checks.json"
    )
    # a later check on shorter data doesn't undo a score; a pending one gets replaced
    old = CheckLedger.model_validate(led)
    short = [dict(e, status="pending", actual=None) for e in got["entries"]]
    again = ck.merge(old, short)
    assert {e["key"]: e["status"] for e in again["entries"]} == {
        "analysis_a/kpi.today": "scored",
        "analysis_b/kpi.today": "pending",
    }


def test_cli_check_writes_the_ledger(later, tmp_path):  # noqa: ANN001
    from typer.testing import CliRunner

    from caliper.cli.main import app

    src, t = later
    kpi, spend = _truth(t, 7, 34)
    rep = tmp_path / "report"
    rep.mkdir()
    (rep / "predictions.json").write_text(json.dumps(_pred(7, 34, kpi, spend)))
    runner = CliRunner()
    res = runner.invoke(app, ["check", str(rep), str(src), "--json"])
    env = json.loads(res.stdout)
    assert res.exit_code == 0 and env["ok"], env["errors"]
    assert env["data"]["summary"]["plan_ran"] == 1
    # the keys that count, for `caliper report`'s table (D696)
    assert env["data"]["counted"] == [e["key"] for e in env["data"]["checked"] if e["plan_ran"]]
    assert len(env["data"]["counted"]) == 1
    led = CheckLedger.model_validate_json((rep / "checks.json").read_text())
    assert [e.status for e in led.entries] == ["scored"]
    # twice is the same ledger
    runner.invoke(app, ["check", str(rep), str(src), "--json"])
    assert len(CheckLedger.model_validate_json((rep / "checks.json").read_text()).entries) == 1
    # --no-write leaves no ledger
    other = tmp_path / "other.json"
    res = runner.invoke(
        app,
        [
            "check",
            str(rep / "predictions.json"),
            str(src),
            "--ledger",
            str(other),
            "--no-write",
            "--json",
        ],  # fmt: skip
    )
    assert json.loads(res.stdout)["ok"] and not other.exists()
    res = runner.invoke(app, ["check", str(tmp_path / "nope"), str(src), "--json"])
    env = json.loads(res.stdout)
    assert res.exit_code == 1 and env["errors"][0]["code"] == "E_CHECK_PREDICTIONS"


def test_the_ledger_schema_is_exported():
    from caliper.contracts import EXPORTED

    assert "check_ledger" in EXPORTED
    assert (ROOT / "contracts" / "schemas" / "check_ledger.schema.json").exists()


def test_check_windows_line_up_with_the_forecasts_dating():
    """`service._window` dates future fitted weeks from the last fitted week's start; the
    check's slice of those days is exactly 7 x weeks days."""
    import datetime as dt
    from types import SimpleNamespace

    from caliper.forecast.service import _window

    wk = SimpleNamespace(dates=[dt.date(2025, 1, 1) + dt.timedelta(days=7 * i) for i in range(5)])
    w = _window(wk, 0, 2)
    assert w["first_day"] == "2025-02-05" and w["last_day"] == "2025-02-18"
    w = _window(wk, 3, 26)
    lo, hi = dt.date.fromisoformat(w["first_day"]), dt.date.fromisoformat(w["last_day"])
    assert (hi - lo).days + 1 == 7 * 26 and lo == wk.dates[-1] + dt.timedelta(days=28)


def test_national_spend_counts_and_a_channel_nobody_assumed_is_named(tmp_path):  # noqa: ANN001
    m, t = base()
    t["channels"].append({"channel_id": "radio", "platform": None, "has_geo": False})
    for i in range(DAYS):
        t["media_daily"].append(
            {
                "date": day(i),
                "geo_id": "NATIONAL",
                "channel_id": "radio",
                "spend": 50.0,
                "impressions": None,
                "clicks": None,
            }  # fmt: skip
        )
    src = write(tmp_path / "later", m, t)
    kpi, spend = _truth(t, 7, 34)
    assumed = {c: v for c, v in spend.items() if c != "radio"}
    p = tmp_path / "predictions.json"
    p.write_text(json.dumps(_pred(7, 34, kpi, assumed)))
    (e,) = ck.run_check(p, src, "2025-03-01")["entries"]
    # national TV and radio spread over the regions add back up to their national totals
    assert e["spend"]["actual"]["tv"] == pytest.approx(spend["tv"])
    assert e["spend"]["actual"]["radio"] == pytest.approx(28 * 50.0)
    assert e["spend"]["unassumed"] == ["radio"]


def test_overlapping_windows_count_as_one_outcome():
    def e(first: str, last: str) -> dict:
        return {"window": {"first_day": first, "last_day": last, "weeks": 26}}

    assert ck.separate_windows([]) == 0
    assert ck.separate_windows([e("2025-01-01", "2025-06-30"), e("2025-01-08", "2025-07-07")]) == 1
    assert ck.separate_windows([e("2025-01-01", "2025-06-30"), e("2025-07-01", "2025-12-31")]) == 2


def test_a_revised_dataset_with_a_gap_replaces_a_score(later, tmp_path):  # noqa: ANN001
    src, t = later
    kpi, spend = _truth(t, 7, 34)
    p = tmp_path / "predictions.json"
    p.write_text(json.dumps(_pred(7, 34, kpi, spend)))
    first = ck.merge(None, ck.run_check(p, src, "2025-03-01")["entries"])
    revised = [dict(e, status="incomplete", actual=None, held=None, side=None, log_error=None)
               for e in first["entries"]]  # fmt: skip
    again = ck.merge(CheckLedger.model_validate(first), revised)
    assert [x["status"] for x in again["entries"]] == ["incomplete"]
    assert "missing on some days" in again["summary"]["sentence"]


def test_cli_check_warnings_and_error_envelopes(later, tmp_path):  # noqa: ANN001
    from typer.testing import CliRunner

    from caliper.cli.main import app

    src, t = later
    kpi, spend = _truth(t, 7, 34)
    rep = tmp_path / "report"
    (rep / "predictions").mkdir(parents=True)
    far = {c: v * 2 for c, v in spend.items()}
    (rep / "predictions.json").write_text(json.dumps(_pred(7, 34, kpi, far)))
    (rep / "predictions" / "notes.json").write_text("{}")
    runner = CliRunner()

    def run(*args: str) -> tuple[int, dict]:
        res = runner.invoke(app, ["check", *args, "--json"])
        return res.exit_code, json.loads(res.stdout)

    code, env = run(str(rep), str(src))
    assert code == 0 and env["ok"]
    codes = {w["code"] for w in env["warnings"]}
    assert {"W_CHECK_PLAN_DIFFERS", "W_CHECK_SKIPPED"} <= codes
    # a ledger path that can't be written is an envelope, not a crash
    code, env = run(str(rep), str(src), "--ledger", str(rep / "predictions"))
    assert code == 1 and env["errors"][0]["code"] == "E_CHECK_LEDGER"
    # a broken ledger blocks a write but not a dry run
    (rep / "checks.json").write_text("not json")
    code, env = run(str(rep), str(src))
    assert code == 1 and env["errors"][0]["code"] == "E_CHECK_LEDGER"
    code, env = run(str(rep), str(src), "--no-write")
    assert code == 0 and env["ok"]
    # a malformed predictions file passed directly fails
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    code, env = run(str(bad), str(src))
    assert code == 1 and env["errors"][0]["code"] == "E_CHECK_PREDICTIONS"


def _as_run(p: dict, median: float, spend: dict) -> dict:
    k = dict(p["kpi_forecasts"][0])
    return {**k, "id": "kpi.as_run", "plan": "as_run", "median": median, "spend": spend,
            "ranges": {"0.8": [median * 0.9, median * 1.1], "0.9": [median * 0.85, median * 1.2]}}  # fmt: skip


def test_the_re_forecast_under_the_spend_that_ran_is_the_one_that_counts(later, tmp_path):  # noqa: ANN001
    """D695: a set whose plans didn't run is still judged, once, by its as-run forecast."""
    src, t = later
    kpi, spend = _truth(t, 7, 34)
    assumed = {c: v * 1.4 for c, v in spend.items()}  # the brand spent far less
    p = _pred(7, 34, kpi * 1.05, assumed)
    f = tmp_path / "predictions.json"
    f.write_text(json.dumps(p))
    calls = []

    def as_run(sets, lat):  # noqa: ANN001, ANN202
        calls.append(len(sets))
        return [{"set": "analysis_fc1", "forecast": _as_run(p, kpi * 1.3, spend)}], []

    got = ck.run_check(f, src, "2025-03-01", as_run)
    today, ar = got["entries"]
    assert calls == [1] and got["as_run_failed"] == []
    assert today["plan_ran"] is False and today["held"]["0.9"] is True
    assert ar["plan"] == "as_run" and ar["key"] == "analysis_fc1/kpi.as_run"
    assert ar["status"] == "scored" and ar["actual"] == pytest.approx(kpi)
    assert ar["spend"]["close"] and ar["plan_ran"] is True
    assert ar["held"] == {"0.8": False, "0.9": False} and ar["side"] == "below"
    s = ck.merge(None, got["entries"])["summary"]
    assert s["scored"] == 2 and s["plan_ran"] == 1 and s["held"] == {"0.8": 0, "0.9": 0}
    assert "spend that ran" in s["sentence"]


def test_one_forecast_counts_per_set_even_when_today_also_ran(later, tmp_path):  # noqa: ANN001
    src, t = later
    kpi, spend = _truth(t, 7, 34)
    p = _pred(7, 34, kpi * 1.3, spend)  # today's plan ran, and missed
    f = tmp_path / "predictions.json"
    f.write_text(json.dumps(p))
    got = ck.run_check(
        f, src, "2025-03-01",
        lambda sets, lat: ([{"set": "analysis_fc1", "forecast": _as_run(p, kpi, spend)}], []),
    )  # fmt: skip
    today, ar = got["entries"]
    assert today["plan_ran"] is True and ar["plan_ran"] is True
    (only,) = ck.counted(got["entries"])
    assert only["plan"] == "as_run"
    s = ck.merge(None, got["entries"])["summary"]
    assert s["plan_ran"] == 1 and s["held"] == {"0.8": 1, "0.9": 1}
    # without a re-forecast the plan that ran counts, as before
    assert [e["plan"] for e in ck.counted([today])] == ["today"]


def test_as_run_doesnt_count_when_spend_the_fit_cant_see_moves_it(later, tmp_path):  # noqa: ANN001
    src, t = later
    kpi, spend = _truth(t, 7, 34)
    p = _pred(7, 34, kpi, spend)
    f = tmp_path / "predictions.json"
    f.write_text(json.dumps(p))
    seen = {"meta": spend["meta"]}  # the fit has no TV: most of the spend is invisible to it
    got = ck.run_check(
        f, src, "2025-03-01",
        lambda sets, lat: ([{"set": "analysis_fc1", "forecast": _as_run(p, kpi, seen)}], []),
    )  # fmt: skip
    ar = got["entries"][1]
    assert ar["spend"]["unassumed"] == ["tv"] and ar["plan_ran"] is False


def test_as_run_plan_is_the_weekly_spend_after_the_fit():
    """`service.as_run_plan` sums each future week's days, region by region, from the day
    after the last fitted week; a channel the later data lacks spent nothing."""
    import datetime as dt
    from types import SimpleNamespace

    import numpy as np

    from caliper.forecast import core
    from caliper.forecast.service import ForecastError, as_run_plan

    s0, n = 2, 2 + core.KPI_WEEKS
    last = dt.date(2025, 1, 6)
    dc = SimpleNamespace(
        start_week=s0,
        wk=SimpleNamespace(dates=[last - dt.timedelta(days=7), last]),
        d=SimpleNamespace(geos=["A", "B"], channels=["meta", "tv", "radio"]),
    )
    days = 3 + 7 * n + 5  # starts before the fit's end, runs past the window
    d0 = last + dt.timedelta(days=7 - 3)
    rng = np.random.default_rng(0)
    spend = rng.uniform(0, 10, (3, days, 2))  # geos C, A, B; channels tv, meta
    later = SimpleNamespace(
        dates=[d0 + dt.timedelta(days=i) for i in range(days)],
        geo_names=["C", "A", "B"],
        channels=["tv", "meta"],
        spend=spend,
        start=d0,
        end=d0 + dt.timedelta(days=days - 1),
    )
    plan = as_run_plan(dc, later)
    assert plan.shape == (2, 3, n)
    assert plan[0, 0, 0] == pytest.approx(spend[1, 3:10, 1].sum())  # A, meta, week 0
    assert plan[1, 1, n - 1] == pytest.approx(spend[2, 3 + 7 * (n - 1) : 3 + 7 * n, 0].sum())
    assert not plan[:, 2].any()  # radio
    short = SimpleNamespace(**{**vars(later), "end": later.end - dt.timedelta(days=6)})
    with pytest.raises(ForecastError) as e:
        as_run_plan(dc, short)
    assert e.value.code == "E_CHECK_AS_RUN_DAYS"
    nogeo = SimpleNamespace(**{**vars(later), "geo_names": ["C", "A", "X"]})
    with pytest.raises(ForecastError) as e:
        as_run_plan(dc, nogeo)
    assert e.value.code == "E_CHECK_AS_RUN_GEOS"


def test_a_stale_as_run_entry_stops_counting_and_a_failed_one_decides(later, tmp_path):  # noqa: ANN001
    src, t = later
    kpi, spend = _truth(t, 7, 34)
    p = _pred(7, 34, kpi, spend)
    f = tmp_path / "predictions.json"
    f.write_text(json.dumps(p))
    ar = _as_run(p, kpi, spend)
    got = ck.run_check(
        f, src, "2025-03-01", lambda s, la: ([{"set": "analysis_fc1", "forecast": ar}], [])
    )
    led = CheckLedger.model_validate(ck.merge(None, got["entries"]))
    assert [e["plan"] for e in ck.counted(got["entries"])] == ["as_run"]
    # a later check on revised data, without --as-run: the old as-run entry is stale
    newer = [dict(e, data_end="2099-01-01") for e in ck.run_check(f, src, "2025-04-01")["entries"]]
    merged = ck.merge(led, newer)
    assert {e["plan"] for e in merged["entries"]} == {"today", "as_run"}
    assert [e["plan"] for e in ck.counted(merged["entries"])] == ["today"]
    # a fresh as-run entry whose spend isn't the spend that ran decides: nothing counts
    bad = [dict(e, plan_ran=False) if e["plan"] == "as_run" else e for e in got["entries"]]
    assert ck.counted(bad) == []


def test_predictions_never_carry_an_as_run_forecast():
    p = _pred(7, 34, 100.0, {"meta": 1.0})
    p["kpi_forecasts"].append({**p["kpi_forecasts"][0], "id": "kpi.as_run", "plan": "as_run"})
    with pytest.raises(ValueError, match="as_run"):
        Predictions.model_validate(p)


def test_as_run_database_errors_are_one_envelope(later, tmp_path, monkeypatch):  # noqa: ANN001
    from typer.testing import CliRunner

    from caliper.cli.main import app

    src, t = later
    kpi, spend = _truth(t, 7, 34)
    f = tmp_path / "predictions.json"
    f.write_text(json.dumps(_pred(7, 34, kpi, spend)))
    monkeypatch.setenv("CALIPER_DATABASE_URL", "postgresql+psycopg://x:y@127.0.0.1:9/none")
    res = CliRunner().invoke(app, ["check", str(f), str(src), "--as-run", "--no-write", "--json"])
    env = json.loads(res.stdout)  # exactly one JSON document
    assert res.exit_code == 1 and not env["ok"]
    assert env["errors"][0]["code"] == "E_DB", env
