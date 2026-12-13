"""The input data contract: the validator catches each problem class (one
fixture per check), and loading builds the arrays the contract promises."""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from data_kit import DAYS, GEOS, base, day, write
from typer.testing import CliRunner

from caliper.data import CHECKS, to_dataset, validate


def codes(path: Path, **kw) -> set[str]:  # noqa: ANN003
    report, _ = validate(path, **kw)
    return {f.code for f in report.findings}


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_a_clean_dataset_has_no_findings(tmp_path, fmt) -> None:  # noqa: ANN001
    m, t = base()
    report, _ = validate(write(tmp_path / "d", m, t, fmt))
    assert report.ok and report.findings == [], [f.as_dict() for f in report.findings]
    assert report.summary["kpi"]["observed_share"] == 1.0
    assert report.summary["tables"]["media_daily"] == len(t["media_daily"])


# ---------------------------------------------------------------- one fixture per check
def _drop(rows, pred):  # noqa: ANN001, ANN202
    return [r for r in rows if not pred(r)]


def _set(rows, pred, **kw):  # noqa: ANN001, ANN003, ANN202
    for r in rows:
        if pred(r):
            r.update(kw)
    return rows


def _first(rows, **kw):  # noqa: ANN001, ANN003, ANN202
    rows[0].update(kw)
    return rows


TX = GEOS[1][0]
meta = lambda r: r["channel_id"] == "meta"  # noqa: E731


def m_manifest_missing(m, t):  # noqa: ANN001, ANN201
    return None, t


def m_manifest_invalid(m, t):  # noqa: ANN001, ANN201
    m["timezone"] = "Mars/Olympus_Mons"
    return m, t


def m_table_missing(m, t):  # noqa: ANN001, ANN201
    del t["channels"]
    return m, t


def m_column_missing(m, t):  # noqa: ANN001, ANN201
    for r in t["media_daily"]:
        del r["spend"]
    return m, t


def m_column_unknown(m, t):  # noqa: ANN001, ANN201
    _set(t["media_daily"], lambda r: True, campaign="Prospecting")
    return m, t


def m_type(m, t):  # noqa: ANN001, ANN201
    _first(t["media_daily"], spend="$1,200")
    return m, t


def m_null(m, t):  # noqa: ANN001, ANN201
    _first(t["media_daily"], channel_id=None)
    return m, t


def m_duplicate_key(m, t):  # noqa: ANN001, ANN201
    # two KPI sources writing one KPI name: Shopify and GA4 both as revenue
    t["kpi_daily"].append({**t["kpi_daily"][0], "value": 1.0})
    return m, t


def m_non_finite(m, t):  # noqa: ANN001, ANN201
    _first(t["media_daily"], spend="inf")
    t["kpi_daily"][1]["value"] = "NaN"
    return m, t


def m_negative(m, t):  # noqa: ANN001, ANN201
    _first(t["kpi_daily"], value=-25.0)
    return m, t


def m_currency(m, t):  # noqa: ANN001, ANN201
    # an AUD account exported without converting to the reporting currency
    _set(t["media_daily"], lambda r: True, currency="USD")
    _first(t["media_daily"], currency="AUD")
    return m, t


def m_reserved_geo(m, t):  # noqa: ANN001, ANN201
    t["geos"].append({"geo_id": "UNKNOWN", "name": "Unknown", "population": 1})
    return m, t


def m_population(m, t):  # noqa: ANN001, ANN201
    t["geos"][0]["population"] = 0
    return m, t


def m_channel_id(m, t):  # noqa: ANN001, ANN201
    t["channels"].append({"channel_id": "Meta Ads", "platform": "meta", "has_geo": True})
    return m, t


def m_unknown_geo(m, t):  # noqa: ANN001, ANN201
    _first(t["kpi_daily"], geo_id="US-ZZ")
    return m, t


def m_unknown_channel(m, t):  # noqa: ANN001, ANN201
    _first(t["media_daily"], channel_id="snapchat")
    return m, t


def m_national_mismatch(m, t):  # noqa: ANN001, ANN201
    t["media_daily"].append({"date": day(0), "geo_id": "NATIONAL", "channel_id": "meta", "spend": 5.0,
                             "impressions": 500.0, "clicks": 1.0})  # fmt: skip
    return m, t


def m_channel_no_spend(m, t):  # noqa: ANN001, ANN201
    t["channels"].append({"channel_id": "radio", "platform": None, "has_geo": True})
    return m, t


def m_complete_in_future(m, t):  # noqa: ANN001, ANN201
    m["complete"]["end"] = (date.today() + timedelta(days=1)).isoformat()
    return m, t


def m_complete_beyond_data(m, t):  # noqa: ANN001, ANN201
    m["complete"]["end"] = day(DAYS + 4).isoformat()
    return m, t


def m_rows_outside_complete(m, t):  # noqa: ANN001, ANN201
    m["complete"]["end"] = day(DAYS - 4).isoformat()  # the last 3 days are provisional
    return m, t


def m_channel_ends_early(m, t):  # noqa: ANN001, ANN201
    t["media_daily"] = _drop(t["media_daily"], lambda r: meta(r) and r["date"] >= day(DAYS - 5))
    return m, t


def m_channel_went_dark(m, t):  # noqa: ANN001, ANN201
    t["media_daily"] = _drop(t["media_daily"], lambda r: meta(r) and r["date"] >= day(DAYS - 10))
    return m, t


def m_channel_gap(m, t):  # noqa: ANN001, ANN201
    # an always-on channel's rows missing for 6 days mid-range (D650)
    t["media_daily"] = _drop(
        t["media_daily"], lambda r: meta(r) and day(15) <= r["date"] <= day(20)
    )
    return m, t


def m_channel_starts_late(m, t):  # noqa: ANN001, ANN201
    # meta's rows start 30 days in: a launch, or an export that starts late (D652)
    t["media_daily"] = _drop(t["media_daily"], lambda r: meta(r) and r["date"] < day(30))
    return m, t


def m_spend_scale_jump(m, t):  # noqa: ANN001, ANN201
    # meta's spend written in cents for 6 days mid-range (D652)
    for r in t["media_daily"]:
        if meta(r) and day(15) <= r["date"] <= day(20):
            r["spend"] = r["spend"] * 100
    return m, t


def _declare(t, channel, **kw):  # noqa: ANN001, ANN003, ANN202
    for r in t["channels"]:
        r.update({"active_from": None, "active_to": None})
        if r["channel_id"] == channel:
            r.update(kw)
    return t


def m_channel_active_range(m, t):  # noqa: ANN001, ANN201
    _declare(t, "meta", active_from=day(20), active_to=day(10))
    return m, t


def m_spend_outside_active(m, t):  # noqa: ANN001, ANN201
    _declare(t, "meta", active_to=day(DAYS - 10))  # but meta spends to the end
    return m, t


def m_media_day_empty(m, t):  # noqa: ANN001, ANN201
    t["media_daily"] = _drop(t["media_daily"], lambda r: r["date"] == day(10))
    return m, t


def m_kpi_not_found(m, t):  # noqa: ANN001, ANN201
    m["kpi"]["name"] = "orders"
    return m, t


def m_kpi_value_missing(m, t):  # noqa: ANN001, ANN201
    _first(t["kpi_daily"], value=None)
    return m, t


def m_kpi_day_empty(m, t):  # noqa: ANN001, ANN201
    t["kpi_daily"] = _drop(t["kpi_daily"], lambda r: r["date"] == day(20))
    return m, t


def m_kpi_coverage(m, t):  # noqa: ANN001, ANN201
    t["kpi_daily"] = _drop(t["kpi_daily"], lambda r: r["geo_id"] != GEOS[0][0])
    return m, t


def m_kpi_unobserved(m, t):  # noqa: ANN001, ANN201
    _set(
        t["kpi_daily"],
        lambda r: r["geo_id"] == TX and day(5) <= r["date"] <= day(7),
        observed=False,
    )
    return m, t


def m_kpi_zero_run(m, t):  # noqa: ANN001, ANN201
    # broken tracking sent as observed zeros: the connectors' KPI gap rule (D82)
    _set(t["kpi_daily"], lambda r: r["geo_id"] == TX and day(10) <= r["date"] <= day(14), value=0.0)
    return m, t


def m_unknown_geo_spend(m, t):  # noqa: ANN001, ANN201
    t["media_daily"].append({"date": day(0), "geo_id": "UNKNOWN", "channel_id": "meta", "spend": 50.0,
                             "impressions": 5000.0, "clicks": 50.0})  # fmt: skip
    return m, t


def m_spend_without_exposure(m, t):  # noqa: ANN001, ANN201
    _first(t["media_daily"], impressions=0.0, clicks=0.0)
    return m, t


def m_exposure_partial(m, t):  # noqa: ANN001, ANN201
    _first(t["media_daily"], impressions=None)
    return m, t


def m_clicks_exceed_impressions(m, t):  # noqa: ANN001, ANN201
    _first(t["media_daily"], clicks=1e9)
    return m, t


def m_control_incomplete(m, t):  # noqa: ANN001, ANN201
    t["controls_daily"] = [
        {"date": day(i), "geo_id": g, "control_name": "price_index", "value": 1.0}
        for i in range(DAYS - 1)  # the last day is missing
        for g, _, _ in GEOS
    ]
    return m, t


def m_control_outlier(m, t):  # noqa: ANN001, ANN201
    # a percentage among fractions on one geo-day (D650)
    t["controls_daily"] = [
        {"date": day(i), "geo_id": g, "control_name": "price_index",
         "value": 1.0 + 0.01 * (i % 5) + (99.0 if (i, g) == (9, TX) else 0.0)}
        for i in range(DAYS)
        for g, _, _ in GEOS
    ]  # fmt: skip
    return m, t


def m_kpi_level_shift(m, t):  # noqa: ANN001, ANN201
    # tracking loses 40% of the KPI from day 21 in every geo; spend unchanged (D650)
    for r in t["kpi_daily"]:
        if r["date"] >= day(21):
            r["value"] = round(r["value"] * 0.6, 2)
    return m, t


def _experiment(**kw):  # noqa: ANN003, ANN202
    return {"experiment_id": "lift_1", "channel_id": "meta", "kind": "platform_lift",
            "start_date": day(0), "end_date": day(13), "kpi_name": "revenue", "estimate": 1.8,
            "ci_low": 1.2, "ci_high": 2.4, "ci_level": 0.9, "unit": "roi", **kw}  # fmt: skip


def m_experiment_dates(m, t):  # noqa: ANN001, ANN201
    t["experiments"] = [_experiment(end_date=day(0) - timedelta(days=3))]
    return m, t


def m_experiment_interval(m, t):  # noqa: ANN001, ANN201
    t["experiments"] = [_experiment(estimate=3.0)]
    return m, t


FIXTURES = {
    "E_DATA_MANIFEST_MISSING": m_manifest_missing,
    "E_DATA_MANIFEST_INVALID": m_manifest_invalid,
    "E_DATA_TABLE_MISSING": m_table_missing,
    "E_DATA_COLUMN_MISSING": m_column_missing,
    "W_DATA_COLUMN_UNKNOWN": m_column_unknown,
    "E_DATA_TYPE": m_type,
    "E_DATA_NULL": m_null,
    "E_DATA_DUPLICATE_KEY": m_duplicate_key,
    "E_DATA_NON_FINITE": m_non_finite,
    "E_DATA_NEGATIVE": m_negative,
    "E_DATA_CURRENCY": m_currency,
    "E_DATA_RESERVED_GEO": m_reserved_geo,
    "E_DATA_POPULATION": m_population,
    "E_DATA_CHANNEL_ID": m_channel_id,
    "E_DATA_UNKNOWN_GEO": m_unknown_geo,
    "E_DATA_UNKNOWN_CHANNEL": m_unknown_channel,
    "W_DATA_NATIONAL_MISMATCH": m_national_mismatch,
    "W_DATA_CHANNEL_NO_SPEND": m_channel_no_spend,
    "E_DATA_COMPLETE_IN_FUTURE": m_complete_in_future,
    "E_DATA_COMPLETE_BEYOND_DATA": m_complete_beyond_data,
    "W_DATA_ROWS_OUTSIDE_COMPLETE": m_rows_outside_complete,
    "W_DATA_CHANNEL_ENDS_EARLY": m_channel_ends_early,
    "W_DATA_CHANNEL_WENT_DARK": m_channel_went_dark,
    "W_DATA_CHANNEL_GAP": m_channel_gap,
    "W_DATA_CHANNEL_STARTS_LATE": m_channel_starts_late,
    "W_DATA_SPEND_SCALE_JUMP": m_spend_scale_jump,
    "E_DATA_CHANNEL_ACTIVE_RANGE": m_channel_active_range,
    "E_DATA_SPEND_OUTSIDE_ACTIVE": m_spend_outside_active,
    "W_DATA_MEDIA_DAY_EMPTY": m_media_day_empty,
    "E_DATA_KPI_NOT_FOUND": m_kpi_not_found,
    "E_DATA_KPI_VALUE_MISSING": m_kpi_value_missing,
    "E_DATA_KPI_DAY_EMPTY": m_kpi_day_empty,
    "E_DATA_KPI_COVERAGE": m_kpi_coverage,
    "W_DATA_KPI_UNOBSERVED": m_kpi_unobserved,
    "W_DATA_KPI_ZERO_RUN": m_kpi_zero_run,
    "W_DATA_KPI_LEVEL_SHIFT": m_kpi_level_shift,
    "W_DATA_UNKNOWN_GEO_SPEND": m_unknown_geo_spend,
    "W_DATA_SPEND_WITHOUT_EXPOSURE": m_spend_without_exposure,
    "W_DATA_EXPOSURE_PARTIAL": m_exposure_partial,
    "W_DATA_CLICKS_EXCEED_IMPRESSIONS": m_clicks_exceed_impressions,
    "E_DATA_CONTROL_INCOMPLETE": m_control_incomplete,
    "W_DATA_CONTROL_OUTLIER": m_control_outlier,
    "E_DATA_EXPERIMENT_DATES": m_experiment_dates,
    "E_DATA_EXPERIMENT_INTERVAL": m_experiment_interval,
}


@pytest.mark.parametrize("code", sorted(FIXTURES))
def test_each_check_catches_its_problem(tmp_path, code) -> None:  # noqa: ANN001
    m, t = FIXTURES[code](*base())
    report, _ = validate(write(tmp_path / "d", m, t))
    found = [f for f in report.findings if f.code == code]
    assert found, (code, [f.as_dict() for f in report.findings])
    f = found[0]
    assert f.hint and f.message
    assert f.severity == ("error" if code.startswith("E_") else "warning")
    assert report.ok is (not any(c.startswith("E_") for c in {x.code for x in report.findings}))


def test_source_level_problems(tmp_path) -> None:  # noqa: ANN001
    assert "E_DATA_SOURCE_MISSING" in codes(tmp_path / "nope")
    m, t = base()
    d = write(tmp_path / "d", m, t)
    write(d, None, {"geos": t["geos"]}, fmt="parquet")  # geos.csv and geos.parquet
    assert "E_DATA_TABLE_AMBIGUOUS" in codes(d)
    (d / "geos.csv").unlink()
    (d / "geos.parquet").write_bytes(b"not parquet")
    assert "E_DATA_TABLE_UNREADABLE" in codes(d)
    pg = "postgresql://nobody:secret@127.0.0.1:1/none?schema=brand"
    report, _ = validate(pg, manifest=d / "dataset.yaml")
    assert "E_DATA_SOURCE_UNREADABLE" in {f.code for f in report.findings}
    assert "secret" not in report.origin
    report, _ = validate(pg)
    assert "E_DATA_MANIFEST_MISSING" in {f.code for f in report.findings}


def test_regional_trend_needs_a_year_and_a_geo_pulling_away(tmp_path) -> None:  # noqa: ANN001
    # D707: Texas's revenue grows 40% a year while the others are flat and spend stays put
    m, t = base(days=420)
    tx = GEOS[1][0]
    for r in t["kpi_daily"]:
        if r["geo_id"] == tx:
            r["value"] = round(r["value"] * 1.4 ** ((r["date"] - day(0)).days / 365.25), 2)
    report, _ = validate(write(tmp_path / "d", m, t))
    (f,) = [f for f in report.findings if f.code == "W_DATA_REGIONAL_TREND"]
    assert f.examples[0]["geo_id"] == tx and f.examples[0]["kpi_share_change_per_year"] > 0.1
    assert "1.8x" in f.hint and report.ok
    assert "W_DATA_REGIONAL_TREND" in {x.code for x in report.findings}
    m, t = base(days=420)  # no trend: quiet
    assert "W_DATA_REGIONAL_TREND" not in codes(write(tmp_path / "e", m, t))


def test_every_check_has_a_fixture() -> None:
    source = Path(__file__).read_text()
    tested = set(FIXTURES) | set(re.findall(r'"([EW]_DATA_[A-Z_]+)" in', source))
    assert set(CHECKS) <= tested, sorted(set(CHECKS) - tested)


def test_a_valid_dataset_with_controls_and_experiments(tmp_path) -> None:  # noqa: ANN001
    m, t = base()
    t["controls_daily"] = [
        {"date": day(i), "geo_id": g, "control_name": "promo", "value": float(i % 7 == 0)}
        for i in range(DAYS)
        for g, _, _ in GEOS
    ]
    t["experiments"] = [_experiment()]
    report, _ = validate(write(tmp_path / "d", m, t))
    assert report.ok and report.findings == [], [f.as_dict() for f in report.findings]


# ---------------------------------------------------------------- loading
def test_load_builds_the_arrays_the_contract_promises(tmp_path) -> None:  # noqa: ANN001
    m, t = base()
    ca, tx, ny = (g for g, _, _ in GEOS)
    # media: an absent row is zero spend; UNKNOWN spend is counted, not placed
    t["media_daily"] = _drop(
        t["media_daily"], lambda r: meta(r) and r["geo_id"] == ca and r["date"] == day(5)
    )
    t["media_daily"].append({"date": day(0), "geo_id": "UNKNOWN", "channel_id": "meta", "spend": 50.0,
                             "impressions": 5000.0, "clicks": 5.0})  # fmt: skip
    # KPI: an absent row and an observed: false row are unobserved, never zero
    t["kpi_daily"] = _drop(t["kpi_daily"], lambda r: r["geo_id"] == ny and r["date"] == day(3))
    _set(
        t["kpi_daily"],
        lambda r: r["geo_id"] == tx and r["date"] == day(4),
        value=0.0,
        observed=False,
    )
    report, src = validate(write(tmp_path / "d", m, t))
    assert report.ok
    ds = to_dataset(src, report.manifest)
    assert ds.dates == [day(i) for i in range(DAYS)] and ds.geos == sorted([ca, tx, ny])
    assert ds.channels == ["meta", "tv"]
    g = {x: i for i, x in enumerate(ds.geos)}
    meta_i, tv_i = ds.channels.index("meta"), ds.channels.index("tv")
    assert ds.spend[g[ca], 5, meta_i] == 0.0
    # national TV spread by population, 900 a day
    np.testing.assert_allclose(ds.spend[:, :, tv_i].sum(axis=0), 900.0)
    np.testing.assert_allclose(ds.spend[:, 0, tv_i] / 900.0, ds.population / ds.population.sum())
    meta_total = sum(r["spend"] for r in t["media_daily"] if meta(r))
    assert ds.spend[:, :, meta_i].sum() == pytest.approx(meta_total - 50.0)
    assert ds.geo_coverage["meta"] == pytest.approx((meta_total - 50.0) / meta_total)
    assert ds.geo_coverage["tv"] == 1.0
    obs = ds.kpi_observed
    assert not obs[g[ny], 3] and not obs[g[tx], 4] and obs.sum() == obs.size - 2
    assert ds.kpi[g[ny], 3] == 0.0 and ds.kpi[g[tx], 4] == 0.0
    assert ds.exposure is not None and ds.exposure[:, :, meta_i].sum() > 0


def test_load_uses_exactly_the_complete_range(tmp_path) -> None:  # noqa: ANN001
    m, t = base()
    m["complete"] = {"start": day(7).isoformat(), "end": day(DAYS - 4).isoformat()}
    report, src = validate(write(tmp_path / "d", m, t))
    assert report.ok
    ds = to_dataset(src, report.manifest)
    assert ds.dates[0] == day(7) and ds.dates[-1] == day(DAYS - 4)


def test_postgres_schema_source(tmp_path, db_engine, ws) -> None:  # noqa: ANN001
    """The same tables in a Postgres schema validate the same way."""
    from sqlalchemy import text

    m, t = base()
    d = write(tmp_path / "d", m, {})
    schema = "test_contract_src"
    cols = {
        "media_daily": "date date, geo_id text, channel_id text, spend double precision, "
        "impressions double precision, clicks double precision",
        "kpi_daily": "date date, geo_id text, kpi_name text, value double precision, observed boolean",
        "geos": "geo_id text, name text, population bigint",
        "channels": "channel_id text, platform text, has_geo boolean",
    }
    with db_engine.begin() as c:
        c.execute(text(f"drop schema if exists {schema} cascade"))
        c.execute(text(f"create schema {schema}"))
        for name, ddl in cols.items():
            c.execute(text(f"create table {schema}.{name} ({ddl})"))
            names = [x.split()[0] for x in ddl.split(", ")]
            c.execute(
                text(
                    f"insert into {schema}.{name} ({', '.join(names)}) values "
                    f"({', '.join(':' + n for n in names)})"
                ),
                [{n: r.get(n) for n in names} for r in t[name]],
            )
    try:
        url = db_engine.url.render_as_string(hide_password=False)
        report, src = validate(url, manifest=d / "dataset.yaml", schema=schema)
        assert report.ok and report.findings == [], [f.as_dict() for f in report.findings]
        assert to_dataset(src, report.manifest).spend.sum() == pytest.approx(
            sum(r["spend"] for r in t["media_daily"])
        )
    finally:
        with db_engine.begin() as c:
            c.execute(text(f"drop schema if exists {schema} cascade"))


# ---------------------------------------------------------------- the CLI
runner = CliRunner()
#: Loads go to a workspace of their own, so they don't become every workspace's data.
WS = "ws_contract_cli"


@pytest.fixture
def ws(db_engine):  # noqa: ANN001, ANN201
    from caliper.config import SafetyCaps
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace

    with session_scope() as s:
        ensure_workspace(s, WS, "Contract tests", SafetyCaps())
    return WS


def _cli(*args: str) -> tuple[int, dict]:
    from caliper.cli.main import app

    res = runner.invoke(app, [*args, "--json"])
    # exactly one envelope on stdout
    env = json.loads(res.stdout)
    return res.exit_code, env


def test_cli_validate_lists_every_problem(tmp_path) -> None:  # noqa: ANN001
    m, t = m_negative(*base())
    m, t = m_unknown_channel(m, t)
    code, env = _cli("data", "validate", str(write(tmp_path / "d", m, t)))
    assert code == 1 and not env["ok"]
    assert {"E_DATA_NEGATIVE", "E_DATA_UNKNOWN_CHANNEL"} <= {e["code"] for e in env["errors"]}
    assert all(e["hint"] for e in env["errors"])
    code, env = _cli("data", "validate", str(write(tmp_path / "ok", *base())))
    assert code == 0 and env["ok"] and env["next_steps"][0].startswith("caliper data load")


@pytest.mark.db
def test_cli_load_refuses_invalid_data(tmp_path, db_engine, ws) -> None:  # noqa: ANN001
    m, t = m_duplicate_key(*base())
    code, env = _cli("data", "load", "-w", WS, str(write(tmp_path / "d", m, t)))
    assert code == 1 and "E_DATA_DUPLICATE_KEY" in {e["code"] for e in env["errors"]}
    assert "snapshot_id" not in (env["data"] or {})


@pytest.mark.db
def test_cli_load_freezes_and_readiness_replays(tmp_path, db_engine, ws, monkeypatch) -> None:  # noqa: ANN001
    """load -> snapshot -> readiness on it -> replay matches; the snapshot
    hash covers everything (the old test_datasets checks, on the contract)."""
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope

    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    code, env = _cli("data", "load", "-w", WS, str(write(tmp_path / "d", *base())))
    assert code == 0 and env["ok"], env["errors"]
    snap, load_run = env["data"]["snapshot_id"], env["data"]["run_id"]
    assert snap.startswith("snap_") and env["data"]["days"] == DAYS
    with session_scope() as s:
        ds = load_snapshot(s, snap)
    assert ds.snapshot_id == snap and ds.kpi_observed.all()
    h = ds.content_hash()
    ds.population = ds.population * 2
    assert ds.content_hash() != h
    code, env = _cli("readiness", "-w", WS, "--snapshot", snap)
    assert code == 0 and env["data"]["data_snapshot_id"] == snap
    for run in (load_run, env["data"]["run_id"]):
        code, out = _cli("replay", run)
        assert code == 0 and out["data"]["match"] is True, out
    code, env = _cli("readiness", "-w", WS, "--snapshot", "snap_nope")
    assert code == 1 and env["errors"][0]["code"] == "E_SNAPSHOT_NOT_FOUND"


def test_every_check_is_documented_for_agents() -> None:
    root = Path(__file__).resolve().parents[2]
    doc = (root / ".agents" / "skills" / "validate-data" / "SKILL.md").read_text()
    missing = [c for c in CHECKS if f"`{c}`" not in doc]
    assert not missing, f"validate-data skill doesn't explain {missing}"
