"""Offline media spreadsheets and Fivetran/Airbyte warehouse tables."""

from __future__ import annotations

import csv
import re
from datetime import date, datetime

import duckdb
import pyarrow.parquet as pq
import pytest
from openpyxl import load_workbook

from caliper_sim.brands.offline import Flight, spread_daily, write_offline_media
from caliper_sim.brands.warehouse import write_warehouse
from caliper_sim.delivery import to_cents


def parse_date(v: object) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v)
    for f in ("%Y-%m-%d", "%d/%m/%Y", "%d %b %Y", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, f).date()
        except ValueError:
            pass
    raise ValueError(s)


def reference_parse(rows: list[list[object]], sheet) -> list[Flight]:
    """What the prepare-data skill (offline media) must end up doing, written plainly."""
    out = []
    for r in rows[sheet.header_rows :]:
        if not r or r[0] in (None, "") or len(r) < 5 or r[2] in (None, ""):
            continue  # blank, note, subtotal and footer rows
        label = str(r[0])
        money = r[4]
        cents = round(float(str(money).replace("$", "").replace(",", "")) * 100)
        grps = float(r[5]) if r[5] not in (None, "") else None
        out.append(
            Flight(
                sheet.channel_labels[label],
                sheet.market_labels[str(r[1])],
                parse_date(r[2]),
                parse_date(r[3]),
                cents,
                grps,
            )
        )
    return out


@pytest.fixture
def enterprise(make_env):
    return make_env("enterprise", n_days=365)  # TV runs in long flights: a year of them


def test_xlsx_is_messy_but_recoverable(enterprise, tmp_path) -> None:
    sheet = write_offline_media(enterprise, tmp_path, fmt="xlsx")
    ws = load_workbook(sheet.path).active
    merged = {str(m) for m in ws.merged_cells.ranges}
    assert {"C4:D4", "E4:F4", "A4:A5", "B4:B5"} <= merged
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    cells = [c for r in rows[sheet.header_rows :] for c in r[2:4] if c is not None]
    kinds = (
        {type(c).__name__ for c in cells}
        | {"dmy" for c in cells if isinstance(c, str) and re.fullmatch(r"\d\d/\d\d/\d{4}", c)}
        | {
            "text"
            for c in cells
            if isinstance(c, str) and re.fullmatch(r"\d\d [A-Z][a-z]{2} \d{4}", c)
        }
    )
    assert {"datetime", "dmy", "text"} <= kinds, "dates come in several formats"
    labels = {r[0] for r in rows if r and isinstance(r[0], str)}
    assert "Televsion" in labels and "Television" in labels, "a typo'd channel name appears"
    assert any(str(lbl).startswith("Subtotal") for lbl in labels)
    assert any(str(lbl).startswith("Note:") for lbl in labels)
    assert any(
        isinstance(r[4], str) and r[4].startswith("$")
        for r in rows[sheet.header_rows :]
        if len(r) > 4
    )
    assert reference_parse(rows, sheet) == sorted(
        sheet.flights, key=lambda f: (f.channel_id, f.geo_id or "", f.start)
    )


def test_flights_reconcile_with_world(enterprise, tmp_path) -> None:
    sheet = write_offline_media(enterprise, tmp_path, fmt="csv")
    rows = list(csv.reader(sheet.path.open()))
    parsed = reference_parse([[c if c != "" else None for c in r] for r in rows], sheet)
    assert parsed == sorted(sheet.flights, key=lambda f: (f.channel_id, f.geo_id or "", f.start))
    media = enterprise.backend.world.media.to_pylist()
    for ch in ("tv", "ooh"):
        world = sum(r["spend"] for r in media if r["channel_id"] == ch)
        got = sum(f.cents for f in parsed if f.channel_id == ch)
        n = sum(1 for f in parsed if f.channel_id == ch)
        assert abs(got - world * 100) <= n * 0.5 + 1e-6
    tv = [f for f in parsed if f.channel_id == "tv"]
    assert all(f.geo_id is None and f.grps for f in tv), "TV is national with GRPs"
    assert all((f.end - f.start).days <= 6 and f.start.weekday() in (0, 2) for f in tv)


def test_spread_daily_is_exact() -> None:
    f = Flight("tv", None, date(2025, 3, 3), date(2025, 3, 9), 1_000_003, 12.5)
    days = spread_daily(f)
    assert len(days) == 7 and sum(c for _, c in days) == f.cents


@pytest.mark.parametrize("layout", ["fivetran", "airbyte"])
def test_warehouse_duckdb(make_env, tmp_path, layout: str) -> None:
    env = make_env("us_dtc", n_days=60)
    out = write_warehouse(env, tmp_path / "wh.duckdb", layout=layout)
    con = duckdb.connect(str(tmp_path / "wh.duckdb"), read_only=True)
    media = env.backend.world.media.to_pylist()
    google_cents = sum(
        int(to_cents(r["spend"])) for r in media if r["channel_id"] == "google_search"
    )
    meta_cents = sum(int(to_cents(r["spend"])) for r in media if r["channel_id"] == "meta")
    if layout == "fivetran":
        assert out["facebook_ads"] == [
            "account_history",
            "basic_ad",
            "campaign_history",
            "demographics_region",
        ]
        micros = con.execute(
            "select sum(cost_micros) from google_ads.user_location_report"
        ).fetchone()[0]
        assert micros == google_cents * 10_000
        assert (
            con.execute("select sum(cost_micros) from google_ads.campaign_stats").fetchone()[0]
            == micros
        )
        spend = con.execute("select sum(spend) from facebook_ads.demographics_region").fetchone()[0]
        cols = {r[0] for r in con.execute("describe facebook_ads.basic_ad").fetchall()}
        assert {"ad_id", "date", "spend", "inline_link_clicks", "_fivetran_synced"} <= cols
    else:
        micros = con.execute(
            'select sum("metrics.cost_micros") from airbyte_google_ads.user_location_view'
        ).fetchone()[0]
        assert micros == google_cents * 10_000
        spend = con.execute(
            "select sum(spend) from airbyte_facebook_marketing.ads_insights_region"
        ).fetchone()[0]
        cols = {
            r[0] for r in con.execute("describe airbyte_facebook_marketing.ads_insights").fetchall()
        }
        assert {"_airbyte_raw_id", "_airbyte_extracted_at", "_airbyte_meta", "date_start"} <= cols
    assert round(spend * 100) == meta_cents


def test_warehouse_parquet(make_env, tmp_path) -> None:
    env = make_env("us_dtc", n_days=30)
    out = write_warehouse(env, tmp_path, layout="airbyte", fmt="parquet")
    for schema, tables in out.items():
        for t in tables:
            assert pq.read_table(tmp_path / schema / f"{t}.parquet").num_rows > 0
