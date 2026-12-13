"""Shopify, GA4 and Stripe daily sums match the world's reported KPI."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest

from caliper_sim.delivery import to_cents
from caliper_sim.probes import Probe

SINCE, UNTIL = date(2025, 2, 1), date(2025, 2, 14)


def world_kpi(env) -> dict[tuple[date, str], int]:
    return {
        (r["date"], r["geo_id"]): int(to_cents(r["value"]))
        for r in env.backend.world.kpi.to_pylist()
        if SINCE <= r["date"] <= UNTIL
    }


@pytest.mark.parametrize("brand", ["us_dtc", "au_brand"])
def test_shopify_daily_sums_match_world(make_client, brand: str) -> None:
    sc = make_client(brand)
    got = Probe(sc, "shopify").shopify_daily(SINCE, UNTIL)
    assert got == world_kpi(sc.env)


def test_ga4_daily_sums_match_world(make_client) -> None:
    sc = make_client("us_dtc")
    got = Probe(sc, "ga4").ga4_daily(SINCE, UNTIL, limit=50)
    names = {g.geo_id: g.name for g in sc.env.config.geos}
    assert got == {(d, names[g]): v for (d, g), v in world_kpi(sc.env).items()}


def test_ga4_conversions_count_orders(make_client) -> None:
    sc = make_client("us_dtc")
    body = sc.http.post(
        sc.url("ga4", f"/v1beta/properties/{sc.env.ga4.property_id}:runReport"),
        headers={"Authorization": f"Bearer {sc.token('ga4')}"},
        json={
            "dateRanges": [{"startDate": "2025-02-03", "endDate": "2025-02-03"}],
            "metrics": [{"name": "conversions"}, {"name": "totalRevenue"}],
        },
    ).json()
    assert body["metricHeaders"][0] == {"name": "conversions", "type": "TYPE_INTEGER"}
    assert int(body["rows"][0]["metricValues"][0]["value"]) == len(sc.env.ga4.orders(33))
    assert body["metadata"] == {"currencyCode": "USD", "timeZone": "America/New_York"}


def test_stripe_charges_match_world(make_client) -> None:
    sc = make_client("us_dtc")
    tz = ZoneInfo(sc.env.brand.timezone)
    h = {"Authorization": f"Bearer {sc.token('stripe')}"}
    lo = int(datetime(2025, 2, 1, tzinfo=tz).timestamp())
    hi = int(datetime(2025, 2, 3, tzinfo=tz).timestamp())
    out: dict[tuple[date, str], int] = defaultdict(int)
    after = None
    while True:
        p = {"limit": 100, "created[gte]": lo, "created[lt]": hi}
        if after:
            p["starting_after"] = after
        body = sc.http.get(sc.url("stripe", "/v1/charges"), headers=h, params=p).json()
        for c in body["data"]:
            day = datetime.fromtimestamp(c["created"], UTC).astimezone(tz).date()
            a = c["billing_details"]["address"]
            out[(day, f"{a['country']}-{a['state']}")] += c["amount"]
        if not body["has_more"]:
            break
        after = body["data"][-1]["id"]
    want = {k: v for k, v in world_kpi(sc.env).items() if k[0] < date(2025, 2, 3)}
    assert dict(out) == want


def test_shopify_times_are_utc_and_shop_local_days_matter(make_client) -> None:
    sc = make_client("au_brand")
    tok = sc.token("shopify")
    body = sc.http.post(
        sc.url("shopify", "/admin/api/2026-10/graphql.json"),
        headers={"X-Shopify-Access-Token": tok},
        json={
            "query": '{ shop { ianaTimezone currencyCode } orders(first: 5, query: "created_at:>=2025-02-01") '
            "{ nodes { createdAt totalPriceSet { shopMoney { currencyCode } } } } }"
        },
    ).json()["data"]
    assert body["shop"] == {"ianaTimezone": "Australia/Sydney", "currencyCode": "AUD"}
    first = datetime.fromisoformat(body["orders"]["nodes"][0]["createdAt"].replace("Z", "+00:00"))
    # midnight Sydney on 1 Feb is 13:00 UTC on 31 Jan
    assert first.date() == date(2025, 1, 31)
    assert body["orders"]["nodes"][0]["totalPriceSet"]["shopMoney"]["currencyCode"] == "AUD"


def test_shopify_oauth_and_auth_errors(make_client) -> None:
    sc = make_client()
    t = sc.env.shopify.tokens
    code = t.authorization_code()
    r = sc.http.post(
        sc.url("shopify", "/admin/oauth/access_token"),
        json={"client_id": t.client_id, "client_secret": t.client_secret, "code": code},
    )
    assert r.json()["scope"] == "read_orders,write_orders"
    bad = sc.http.post(
        sc.url("shopify", "/admin/api/2026-10/graphql.json"),
        headers={"X-Shopify-Access-Token": "SIM-nope"},
        json={"query": "{ shop { name } }"},
    )
    assert bad.status_code == 401 and "Invalid API key or access token" in bad.json()["errors"]


def test_orders_appear_when_the_clock_moves(make_client) -> None:
    sc = make_client("us_dtc", today=date(2025, 2, 10))
    day = (date(2025, 2, 12) - sc.env.config.start_date).days
    assert sc.env.shopify.orders(day) == []
    sc.env.clock.set(date(2025, 2, 20))
    assert sc.env.shopify.orders(day), "a day that was in the future must fill in later"


def _count_world_env(backend_factory):  # noqa: ANN001, ANN202
    """A count-KPI world (lab SaaS: signups) on the demo calendar."""
    from caliper.contracts import WorldConfig
    from caliper_sim.brands.presets import Brand
    from caliper_sim.env import SimEnv
    from caliper_sim.worlds.business import preset

    cfg = preset("saas", seed=1, n_days=90)
    cfg = WorldConfig.model_validate({**cfg.model_dump(), "start_date": date(2025, 1, 1)})
    b = Brand(brand_id="saas", name="Lab saas brand", timezone="UTC", world=cfg)
    return SimEnv(b, backend_factory(cfg))


def test_count_kpi_worlds_are_refused_by_money_only_sources(backend_factory) -> None:
    """Review M1 #7, amended by D185: Shopify and Stripe model money (orders and
    charges), so a count-KPI world is refused there, clearly, instead of being
    reported as revenue with made-up orders."""
    from caliper_sim.testing import sim_client

    env = _count_world_env(backend_factory)
    for source in ("shopify", "stripe"):
        with pytest.raises(ValueError, match="kpi_is_revenue=False.*D44"):
            env.platform(source)
    sc = sim_client(env)
    assert sc.http.get("/shopify/admin/api/2024-10/graphql.json").status_code == 404


def test_ga4_reports_a_count_kpi_exactly(backend_factory) -> None:
    """D185: GA4 serves a count KPI as its conversion metrics, equal to the world's
    integer KPI per day and region, and no revenue."""
    from caliper_sim.testing import sim_client

    sc = sim_client(_count_world_env(backend_factory))
    names = {g.geo_id: g.name for g in sc.env.config.geos}
    want = {
        (r["date"].strftime("%Y%m%d"), names[r["geo_id"]]): int(r["value"])
        for r in sc.env.backend.world.kpi.to_pylist()
        if date(2025, 2, 1) <= r["date"] <= date(2025, 2, 10) and r["value"] > 0
    }
    assert want and all(isinstance(v, int) for v in want.values())
    body = sc.http.post(
        sc.url("ga4", f"/v1beta/properties/{sc.env.ga4.property_id}:runReport"),
        headers={"Authorization": f"Bearer {sc.token('ga4')}"},
        json={
            "dateRanges": [{"startDate": "2025-02-01", "endDate": "2025-02-10"}],
            "dimensions": [{"name": "date"}, {"name": "region"}],
            "metrics": [{"name": "keyEvents"}, {"name": "totalRevenue"}],
            "limit": 100_000,
        },
    ).json()
    got = {
        (r["dimensionValues"][0]["value"], r["dimensionValues"][1]["value"]): int(
            r["metricValues"][0]["value"]
        )
        for r in body["rows"]
    }
    assert got == want
    assert {r["metricValues"][1]["value"] for r in body["rows"]} == {"0.00"}


def test_ga4_leaves_out_kpi_gaps_and_unsettled_days(backend_factory) -> None:
    """Review of PR #23: a count KPI's tracking gaps and the days it hasn't
    settled by today arrive as no row at all, not as a zero (D182, D185)."""
    from caliper.contracts import WorldConfig
    from caliper_sim.brands.presets import Brand
    from caliper_sim.env import SimEnv
    from caliper_sim.testing import sim_client
    from caliper_sim.worlds.business import preset

    data = preset("saas", seed=1, n_days=90).model_dump()
    gap_geo = data["geos"][0]["geo_id"]
    data |= {
        "start_date": date(2025, 1, 1),
        "kpi_gaps": [{"start_day": 33, "days": 3, "geo_ids": [gap_geo]}],  # 3-5 Feb
    }
    data["funnel"]["stages"][0]["report_lag_days"] = 3
    cfg = WorldConfig.model_validate(data)
    env = SimEnv(Brand(brand_id="saas", name="Lab saas brand", timezone="UTC", world=cfg),
                 backend_factory(cfg))  # fmt: skip
    env.clock.set(date(2025, 2, 12))  # 42 days available; the last 3 unsettled
    sc = sim_client(env)
    body = sc.http.post(
        sc.url("ga4", f"/v1beta/properties/{env.ga4.property_id}:runReport"),
        headers={"Authorization": f"Bearer {sc.token('ga4')}"},
        json={
            "dateRanges": [{"startDate": "2025-02-01", "endDate": "2025-02-11"}],
            "dimensions": [{"name": "date"}, {"name": "region"}],
            "metrics": [{"name": "keyEvents"}],
            "keepEmptyRows": True,
            "limit": 100_000,
        },
    ).json()
    got = {
        (r["dimensionValues"][0]["value"], r["dimensionValues"][1]["value"]) for r in body["rows"]
    }
    names = [g.name for g in cfg.geos]
    gap_name = names[0]
    for day in range(1, 12):
        d = f"202502{day:02d}"
        for name in names:
            settled = day <= 8  # 9-11 Feb haven't settled by 12 Feb
            in_gap = name == gap_name and 3 <= day <= 5
            assert ((d, name) in got) == (settled and not in_gap), (d, name)


def _ga4_cells(env, start: str, end: str) -> set[tuple[str, str]]:  # noqa: ANN001
    from caliper_sim.testing import sim_client

    sc = sim_client(env)
    body = sc.http.post(
        sc.url("ga4", f"/v1beta/properties/{env.ga4.property_id}:runReport"),
        headers={"Authorization": f"Bearer {sc.token('ga4')}"},
        json={
            "dateRanges": [{"startDate": start, "endDate": end}],
            "dimensions": [{"name": "date"}, {"name": "region"}],
            "metrics": [{"name": "keyEvents"}],
            "keepEmptyRows": True,
            "limit": 100_000,
        },
    ).json()
    return {(r["dimensionValues"][0]["value"], r["dimensionValues"][1]["value"])
            for r in body.get("rows", [])}  # fmt: skip


def _lagged_env(backend_factory, gaps: list[dict], lag: int = 3):  # noqa: ANN001, ANN202
    from caliper.contracts import WorldConfig
    from caliper_sim.brands.presets import Brand
    from caliper_sim.env import SimEnv
    from caliper_sim.worlds.business import preset

    data = preset("saas", seed=1, n_days=90).model_dump()
    data |= {"start_date": date(2025, 1, 1), "kpi_gaps": gaps}
    data["funnel"]["stages"][0]["report_lag_days"] = lag
    cfg = WorldConfig.model_validate(data)
    b = Brand(brand_id="saas", name="Lab saas brand", timezone="UTC", world=cfg)
    return SimEnv(b, backend_factory(cfg))


def test_ga4_lagged_days_arrive_once_the_clock_passes_the_world_end(backend_factory) -> None:
    """Round 2: settling is on the calendar, not clamped to the world's last day
    (31 Mar), so the last lagged days arrive once today passes them by the lag."""
    env = _lagged_env(backend_factory, [])
    names = [g.name for g in env.config.geos]
    env.clock.set(date(2025, 4, 3))  # 31 Mar settles on 3 Apr + 1
    got = _ga4_cells(env, "2025-03-28", "2025-03-31")
    assert ("20250330", names[0]) in got and ("20250331", names[0]) not in got
    env.clock.set(date(2025, 4, 4))
    got = _ga4_cells(env, "2025-03-28", "2025-03-31")
    assert {(f"202503{d}", n) for d in (28, 29, 30, 31) for n in names} <= got


def test_ga4_empty_gap_lists_hide_nothing(backend_factory) -> None:
    """Round 2: as in the engine, `geo_ids: []` or `stages: []` lists nothing, so
    the gap hides no row (None means all)."""
    env = _lagged_env(
        backend_factory,
        [
            {"start_day": 33, "days": 3, "geo_ids": []},
            {"start_day": 33, "days": 3, "stages": []},
        ],  # fmt: skip
        lag=0,
    )
    env.clock.set(date(2025, 2, 12))
    names = [g.name for g in env.config.geos]
    got = _ga4_cells(env, "2025-02-03", "2025-02-05")
    assert {(f"202502{d:02d}", n) for d in (3, 4, 5) for n in names} <= got
    st = env.backend.world.stages.to_pandas()
    signups = st[st["stage"] == "signups"]
    assert signups["observed"].all(), "the engine hides nothing either"
