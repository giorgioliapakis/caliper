"""Platform reports reconcile with the world, to the cent, across every page."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

import numpy as np
import pytest

from caliper_sim import fx
from caliper_sim.chaos import Chaos
from caliper_sim.delivery import to_cents
from caliper_sim.probes import Probe

SINCE, UNTIL = date(2025, 1, 1), date(2025, 3, 31)  # 90-day worlds


def world_cents(env, channel_id: str, currency: str) -> int:
    t = env.backend.world.media.to_pylist()
    return int(
        sum(
            to_cents(r["spend"] * fx.rate(r["date"], env.config.currency, currency))
            for r in t
            if r["channel_id"] == channel_id
        )
    )


def by_channel(env, platform: str, rows) -> dict[str, int]:
    ch = {c.id: c.channel_id for c in env.platform(platform).campaigns}
    out: dict[str, int] = defaultdict(int)
    for r in rows:
        out[ch[r.campaign_id]] += r.cents
    return dict(out)


@pytest.mark.parametrize("use_async", [True, False])
def test_meta_report_reconciles(make_client, use_async: bool) -> None:
    sc = make_client("us_dtc")
    if not use_async:
        sc.env.meta.sync_row_limit = 10**9
    rows = Probe(sc, "meta").meta(SINCE, UNTIL, use_async=use_async, limit=500)
    assert by_channel(sc.env, "meta", rows) == {"meta": world_cents(sc.env, "meta", "USD")}
    assert {r.geo for r in rows} == {g.name for g in sc.env.config.geos}


@pytest.mark.parametrize("stream", [False, True])
def test_google_report_reconciles_in_micros(make_client, stream: bool) -> None:
    sc = make_client("us_dtc")
    sc.env.google.page_size = 700
    rows = Probe(sc, "google").google(SINCE, UNTIL, stream=stream)
    assert by_channel(sc.env, "google", rows) == {
        "google_search": world_cents(sc.env, "google_search", "USD")
    }


def test_tiktok_report_reconciles(make_client) -> None:
    sc = make_client("adversarial")  # us_dtc's TikTok launches after a 90-day world ends
    rows = Probe(sc, "tiktok").tiktok(SINCE, UNTIL, page_size=333)
    assert by_channel(sc.env, "tiktok", rows) == {"tiktok": world_cents(sc.env, "tiktok", "USD")}


def test_reconciles_with_unknown_buckets_and_currency(make_client) -> None:
    sc = make_client(
        "us_dtc", chaos={"meta": Chaos(unknown_geo_fraction=0.04, account_currency="AUD")}
    )
    rows = Probe(sc, "meta").meta(SINCE, UNTIL)
    unknown = sum(r.cents for r in rows if r.geo is None)
    total = sum(r.cents for r in rows)
    assert 0.035 < unknown / total < 0.045
    assert total == world_cents(sc.env, "meta", "AUD")
    # converting back to the world currency with the published daily rates lands
    # within half a cent per row of the world's USD spend
    usd = sum(r.cents / 100 / fx.rate(r.date, "USD", "AUD") for r in rows)
    world_usd = sum(
        r["spend"] for r in sc.env.backend.world.media.to_pylist() if r["channel_id"] == "meta"
    )
    assert abs(usd - world_usd) < 0.005 * len(rows)


def test_rows_are_unique_and_stable(make_client) -> None:
    sc = make_client("us_dtc")
    sc.env.meta.sync_row_limit = 10**9
    first = Probe(sc, "meta").meta(SINCE, SINCE + timedelta(days=13), use_async=False, limit=137)
    second = Probe(sc, "meta").meta(SINCE, SINCE + timedelta(days=13), use_async=False, limit=250)
    assert first == second
    keys = [(r.date, r.campaign_id, r.geo) for r in first]
    assert len(keys) == len(set(keys))
    assert keys == sorted(keys, key=lambda k: (k[0], k[1], k[2] or ""))


def test_reports_stop_at_yesterday(make_client) -> None:
    sc = make_client("adversarial", today=date(2025, 2, 10))
    rows = Probe(sc, "tiktok").tiktok(date(2025, 2, 1), date(2025, 2, 20))
    assert max(r.date for r in rows) == date(2025, 2, 9)


def test_impressions_and_clicks_reconcile(make_client) -> None:
    sc = make_client("us_dtc")
    rows = Probe(sc, "google").google(SINCE, UNTIL)
    media = sc.env.backend.world.media.to_pylist()
    imps = sum(int(np.rint(r["impressions"])) for r in media if r["channel_id"] == "google_search")
    assert sum(r.impressions for r in rows) == imps


def test_rounding_is_per_row_and_bounded(make_client) -> None:
    """The world's spend is float; platforms round each reported world row (one
    geo and day) to cents, then split cents across campaigns exactly. So the
    report matches the per-row-rounded world to the cent, and the raw float sum
    within half a cent per world row."""
    sc = make_client("us_dtc")
    rows = Probe(sc, "meta").meta(SINCE, UNTIL)
    media = [r for r in sc.env.backend.world.media.to_pylist() if r["channel_id"] == "meta"]
    got = sum(r.cents for r in rows)
    assert got == world_cents(sc.env, "meta", "USD")
    raw = sum(r["spend"] for r in media) * 100
    assert abs(got - raw) <= 0.5 * len(media)
    assert got != round(raw) or len(media) < 10, "rounding is per row, not on the total"


def test_national_channel_reports_country_level_rows(make_client) -> None:
    """A national-only platform channel: the generator puts its media under geo
    `NATIONAL`; platforms report it as country-level rows."""
    from caliper.contracts import WorldConfig
    from caliper_sim.brands.presets import preset
    from caliper_sim.worlds import NATIONAL_GEO_ID

    b = preset("us_dtc", n_days=60)
    cfg = b.world.model_dump()
    for ch in cfg["channels"]:
        if ch["channel_id"] == "meta":
            ch["has_geo"] = False
    b = b.model_copy(update={"world": WorldConfig.model_validate(cfg)})
    sc = make_client(b)
    media = sc.env.backend.world.media
    assert {
        g
        for g, c in zip(media["geo_id"].to_pylist(), media["channel_id"].to_pylist(), strict=True)
        if c == "meta"
    } == {NATIONAL_GEO_ID}
    s, e = date(2025, 1, 1), date(2025, 3, 1)
    meta = Probe(sc, "meta").meta(s, e)
    assert meta and all(r.geo == "Unknown" or r.geo is None for r in meta)
    assert sum(r.cents for r in meta) == world_cents(sc.env, "meta", "USD")
    tok = sc.token("meta")
    body = sc.http.get(
        sc.url("meta", f"/v25.0/act_{sc.env.meta.account.id}/insights"),
        params={
            "access_token": tok,
            "level": "campaign",
            "time_increment": "1",
            "breakdowns": "country",
            "fields": "campaign_id,spend",
            "time_range": '{"since": "2025-01-01", "until": "2025-01-07"}',
            "limit": "500",
        },
    ).json()
    assert {r["country"] for r in body["data"]} == {"US"}
    # geo channels on the same world still report by region and reconcile
    google = Probe(sc, "google").google(s, e)
    assert {r.geo for r in google} - {None}
    assert sum(r.cents for r in google) == world_cents(sc.env, "google_search", "USD")


def test_cube_places_national_unknown_and_out_of_window_rows() -> None:
    """Hand-built media table: geo rows land on the geo axis, `NATIONAL` rows in
    `national`, and rows for unknown geos or outside the window are dropped."""
    import pyarrow as pa

    from caliper_sim.brands.presets import preset
    from caliper_sim.delivery import Cube
    from caliper_sim.worlds import NATIONAL_GEO_ID, World, simulate

    real = simulate(preset("us_dtc", n_days=28).world)
    d0 = real.config.start_date
    media = pa.table(
        {
            "date": pa.array(
                [d0, d0, d0 + timedelta(days=3), d0 - timedelta(days=1), d0], pa.date32()
            ),
            "geo_id": ["US-CA", NATIONAL_GEO_ID, NATIONAL_GEO_ID, "US-CA", "XX-NOPE"],
            "channel_id": ["meta", "meta", "meta", "meta", "meta"],
            "spend": [10.0, 5.0, 7.0, 99.0, 99.0],
            "impressions": [1000.0, 500.0, 700.0, 1.0, 1.0],
            "clicks": [10.0, 5.0, 7.0, 1.0, 1.0],
        }
    )
    w = World(real.config, real.truth, media, real.kpi, real.contributions, real.controls, [])
    cube = Cube.from_world(w)
    m = cube.channel_ids.index("meta")
    assert cube.spend[:, :, m].sum() == 10.0
    assert cube.spend[0, cube.geo_ids.index("US-CA"), m] == 10.0
    assert cube.national["spend"][:, m].tolist()[:4] == [5.0, 0.0, 0.0, 7.0]
    assert cube.total("meta").sum() == 22.0
