"""M1 checks: does the simulator really do what each edge case says?

Each check takes a `SimClient` for the case's environment plus the case's
params and raises `AssertionError` with a plain message if the behaviour
doesn't occur. Writes go through the platforms' own HTTP endpoints, and
reads through `caliper_sim.probes`, so the checks exercise the same surface a
connector would.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

import numpy as np

from caliper.contracts import Intervention
from caliper_sim import fx
from caliper_sim.delivery import LATE_COMPLETENESS, to_cents
from caliper_sim.env import SimEnv
from caliper_sim.probes import Probe, ProbeError, Row
from caliper_sim.testing import SimClient, sim_client
from caliper_sim.worlds import NATIONAL_GEO_ID, simulate

Check = Callable[..., None]
CHECKS: dict[str, Check] = {}


def check(fn: Check) -> Check:
    CHECKS[fn.__name__] = fn
    return fn


def run_check(sc: SimClient, name: str, params: dict[str, Any]) -> None:
    if name not in CHECKS:
        raise KeyError(f"no simulator check {name!r}")
    CHECKS[name](sc, **params)


# helpers ------------------------------------------------------------------------
def d(s: str | date) -> date:
    return s if isinstance(s, date) else date.fromisoformat(s)


def pull(sc: SimClient, platform: str, since: date, until: date, **kw: Any) -> list[Row]:
    p = Probe(sc, platform)
    return {"meta": p.meta, "google": p.google, "tiktok": p.tiktok}[platform](since, until, **kw)


def geo_of(env: SimEnv, platform: str, label: str | None) -> str | None:
    if label is None:
        return None
    attr = {"google": "google_resource", "tiktok": "tiktok_location_id"}.get(platform)
    for g in env.crosswalk.geos:
        if (attr and getattr(g, attr) == label) or (
            not attr and label in (g.name, g.meta_dma_name, g.meta_comscore_name)
        ):
            return g.geo_id
    raise AssertionError(f"{platform} geo label {label!r} is not in the crosswalk")


def daily_geo(env: SimEnv, platform: str, rows: list[Row], campaigns: set[str] | None = None):
    out: dict[tuple[date, str | None], int] = defaultdict(int)
    for r in rows:
        if campaigns is None or r.campaign_id in campaigns:
            out[(r.date, geo_of(env, platform, r.geo))] += r.cents
    return out


def world_cents(env: SimEnv, platform: str, currency: str | None = None) -> int:
    chans = set(env.platform(platform).channel_ids)
    cur = currency or env.config.currency
    return int(
        sum(
            to_cents(r["spend"] * fx.rate(r["date"], env.config.currency, cur))
            for r in env.backend.world.media.to_pylist()
            if r["channel_id"] in chans
        )
    )


def world_daily_geo(env: SimEnv, platform: str, since: date, until: date) -> dict:
    """What a complete report must contain: cents per (date, geo) from the world,
    rounded per world row like the platforms do, for days the account has seen.
    Valid when the account shares the brand's timezone."""
    core = env.platform(platform)
    assert core.delta_hours == 0, "expected rows assume the account is on brand time"
    cube = env.cube()
    cfg = env.config
    out: dict[tuple[date, str | None], int] = {}
    last = min(until, env.clock.today - timedelta(days=1))
    for day in range((since - cfg.start_date).days, (last - cfg.start_date).days + 1):
        if not 0 <= day < cube.n_days:
            continue
        on = cube.day(day)
        f = fx.rate(on, cfg.currency, core.account.currency)
        for g, geo_id in enumerate(cube.geo_ids):
            cents = sum(
                int(to_cents(cube.spend[day, g, cube.channel_ids.index(c)] * f))
                for c in core.channel_ids
            )
            if cents > 0:
                out[(on, geo_id)] = cents
    return out


def twin(sc: SimClient) -> SimClient:
    """Same brand, chaos and clock, but no writes: the counterfactual platform."""
    env = sc.env
    chaos = {p: env.platform(p).chaos for p in ("meta", "google", "tiktok")}
    return sim_client(
        SimEnv(env.brand, type(env.backend)(env.config), chaos=chaos, today=env.clock.today)
    )


def exclude(sc: SimClient, platform: str, geo_ids: list[str]) -> list[str]:
    """Exclude geos on every visible campaign through the platform's write API."""
    env = sc.env
    core = env.platform(platform)
    tok = core.tokens.issue().access_token
    xw = env.crosswalk.by_geo
    ids = [c.id for c in core.visible_campaigns()]
    for c in core.visible_campaigns():
        if platform == "meta":
            targeting = {
                "geo_locations": {"countries": ["US"]},
                "excluded_geo_locations": {
                    "regions": [{"key": xw[g].meta_region_key} for g in geo_ids]
                },
            }
            r = sc.http.post(
                sc.url("meta", f"/v25.0/{core.adset_id(c)}"),
                data={"access_token": tok, "targeting": json.dumps(targeting)},
            )
            assert r.status_code == 200 and r.json() == {"success": True}, r.text
        elif platform == "google":
            ops = [
                {
                    "create": {
                        "campaign": f"customers/{core.cid}/campaigns/{c.id}",
                        "negative": True,
                        "location": {"geoTargetConstant": xw[g].google_resource},
                    }
                }
                for g in geo_ids
            ]
            r = sc.http.post(
                sc.url("google", f"/v21/customers/{core.cid}/campaignCriteria:mutate"),
                headers={"Authorization": f"Bearer {tok}", "developer-token": core.developer_token},
                json={"operations": ops},
            )
            assert r.status_code == 200, r.text
        else:
            r = sc.http.post(
                sc.url("tiktok", "/open_api/v1.3/adgroup/update/"),
                headers={"Access-Token": tok},
                json={
                    "advertiser_id": core.account.id,
                    "adgroup_id": core.adgroup_id(c),
                    "excluded_location_ids": [xw[g].tiktok_location_id for g in geo_ids],
                },
            )
            assert r.json()["code"] == 0, r.text
    return ids


def ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


# data cases -----------------------------------------------------------------------
@check
def spend_correlation(sc: SimClient, channels: list[str], min_rho: float) -> None:
    cube = sc.env.cube()
    series = [cube.total(c) for c in channels]
    rho = float(np.corrcoef(series)[0, 1])
    assert rho >= min_rho, f"daily spend correlation {rho:.3f} < {min_rho}"


@check
def geo_collinearity(
    sc: SimClient, channels: list[str], min_rho: float, min_condition: float
) -> None:
    """Collinear in the geo-level design a geo model sees: the channels' daily
    impressions per geo, after removing geo and day means, are near-proportional
    (correlation >= min_rho, condition number of the standardized two-column
    design >= min_condition)."""
    cube = sc.env.cube()
    cols = []
    for c in channels:
        x = cube.impressions[:, :, cube.channel_ids.index(c)]
        assert x.sum() > 0, f"{c} has no geo-level delivery"
        r = x - x.mean(axis=0, keepdims=True) - x.mean(axis=1, keepdims=True) + x.mean()
        cols.append(r.ravel() / r.std())
    x = np.column_stack(cols)
    rho = float(np.corrcoef(x.T)[0, 1])
    sv = np.linalg.svd(x, compute_uv=False)
    cond = float(sv[0] / sv[-1])
    assert rho >= min_rho, f"geo/day-demeaned impressions correlation {rho:.3f} < {min_rho}"
    assert cond >= min_condition, f"design condition number {cond:.1f} < {min_condition}"
    # per capita (how geo models usually scale media): no geo-level variation
    # left to separate the channels, or what's left moves together
    pop = np.array([g.population for g in sc.env.config.geos], dtype=float)
    res = []
    for c in channels:
        x = cube.impressions[:, :, cube.channel_ids.index(c)] / pop
        r = x - x.mean(axis=0, keepdims=True) - x.mean(axis=1, keepdims=True) + x.mean()
        res.append((r.ravel(), float(np.abs(r).max() / x.mean())))
    if max(rel for _, rel in res) > 1e-9:
        rho_pc = float(np.corrcoef(res[0][0], res[1][0])[0, 1])
        assert rho_pc >= min_rho, f"per-capita geo variation correlation {rho_pc:.3f} < {min_rho}"


@check
def spend_tracks_demand(sc: SimClient, channel: str, min_corr: float) -> None:
    cube = sc.env.cube()
    spend = cube.total(channel)
    kpi = sc.env.backend.world.kpi
    base = np.zeros(cube.n_days)
    days = [(r - sc.env.config.start_date).days for r in kpi["date"].to_pylist()]
    np.add.at(base, days, kpi["baseline"].to_numpy())
    rho = float(np.corrcoef(np.log(spend), np.log(base))[0, 1])
    assert rho >= min_corr, f"spend/demand correlation {rho:.3f} < {min_corr}"


@check
def baseline_shift(sc: SimClient, day: int, magnitude: float, tolerance: float) -> None:
    kpi = sc.env.backend.world.kpi
    n = sc.env.config.n_days
    base = np.zeros(n)
    days = [(r - sc.env.config.start_date).days for r in kpi["date"].to_pylist()]
    np.add.at(base, days, kpi["baseline"].to_numpy())
    before, after = base[max(0, day - 28) : day].mean(), base[day : day + 28].mean()
    got = after / before - 1
    assert abs(got - magnitude) <= tolerance, f"baseline shift {got:.3f}, expected {magnitude}"


@check
def kpi_dropout(sc: SimClient, geo_ids: list[str], start: str, days: int) -> None:
    lo = d(start)
    hi = lo + timedelta(days=days - 1)
    shop = Probe(sc, "shopify").shopify_daily(lo - timedelta(days=3), hi + timedelta(days=3))
    ga4 = Probe(sc, "ga4").ga4_daily(lo, hi)
    world = {
        (r["date"], r["geo_id"]): int(to_cents(r["value"]))
        for r in sc.env.backend.world.kpi.to_pylist()
    }
    names = {g.geo_id: g.name for g in sc.env.config.geos}
    for i in range(days):
        day = lo + timedelta(days=i)
        for g in geo_ids:
            assert world[(day, g)] > 0, "the world itself must have KPI on dropout days"
            assert shop.get((day, g), 0) == 0, f"Shopify still reports {g} on {day}"
            assert ga4.get((day, names[g]), 0) == 0, f"GA4 still reports {g} on {day}"
    for (day, g), cents in shop.items():
        if g not in geo_ids and lo <= day <= hi:
            assert cents == world[(day, g)], f"Shopify {g} {day} doesn't match the world"


# experiment and delivery cases ------------------------------------------------------
@check
def exclusion_leak(
    sc: SimClient,
    platform: str,
    geo_ids: list[str],
    leak_fraction: float,
    delay_days: int,
    observe_days: int,
) -> None:
    start = sc.env.clock.today
    cf = twin(sc)
    exclude(sc, platform, geo_ids)
    for s in (sc, cf):
        s.env.clock.advance(observe_days)
    end = start + timedelta(days=observe_days - 1)
    got = daily_geo(sc.env, platform, pull(sc, platform, start, end))
    base = daily_geo(cf.env, platform, pull(cf, platform, start, end))
    for i in range(observe_days):
        day = start + timedelta(days=i)
        r = ratio(sum(got[(day, g)] for g in geo_ids), sum(base[(day, g)] for g in geo_ids))
        want = 0.0 if i < delay_days else leak_fraction
        assert abs(r - want) <= 0.01, f"day {i}: excluded-geo delivery ratio {r:.3f}, want {want}"


@check
def automated_leak(
    sc: SimClient, platform: str, geo_ids: list[str], leak_fraction: float, observe_days: int
) -> None:
    start = sc.env.clock.today
    cf = twin(sc)
    exclude(sc, platform, geo_ids)
    for s in (sc, cf):
        s.env.clock.advance(observe_days)
    end = start + timedelta(days=observe_days - 1)
    core = sc.env.platform(platform)
    for c in core.visible_campaigns():
        got = daily_geo(sc.env, platform, pull(sc, platform, start, end), {c.id})
        base = daily_geo(cf.env, platform, pull(cf, platform, start, end), {c.id})
        r = ratio(
            sum(v for (_, g), v in got.items() if g in geo_ids),
            sum(v for (_, g), v in base.items() if g in geo_ids),
        )
        want = leak_fraction if c.automated else 0.0
        assert abs(r - want) <= 0.01, f"{c.name}: excluded-geo ratio {r:.3f}, want {want}"
    labels = {i.label for i in sc.env.backend.interventions}
    assert labels == {f"{platform}:exclusions"}, labels


@check
def new_campaign_mid_test(
    sc: SimClient,
    platform: str,
    geo_ids: list[str],
    created_on: str,
    share: float,
    observe_until: str,
) -> None:
    core = sc.env.platform(platform)
    created, until = d(created_on), d(observe_until)
    start = sc.env.clock.today
    before = {c.id for c in core.visible_campaigns()}
    cf = twin(sc)
    exclude(sc, platform, geo_ids)
    for s in (sc, cf):
        s.env.clock.set(until + timedelta(days=1))
    tok = core.tokens.issue().access_token
    r = sc.http.get(
        sc.url("meta", f"/v25.0/act_{core.account.id}/campaigns"),
        params={"access_token": tok, "fields": "name,created_time", "limit": "100"},
    ).json()
    new = [c for c in r["data"] if c["id"] not in before]
    assert len(new) == 1, f"expected one new campaign, got {new}"
    assert new[0]["created_time"].startswith(created.isoformat())
    adset = sc.http.get(
        sc.url("meta", f"/v25.0/{int(new[0]['id']) * 10 + 1}"),
        params={"access_token": tok, "fields": "targeting"},
    ).json()
    assert "excluded_geo_locations" not in adset["targeting"], "new campaign must lack exclusions"
    got = daily_geo(sc.env, platform, pull(sc, platform, start, until))
    base = daily_geo(cf.env, platform, pull(cf, platform, start, until))
    for i in range((until - start).days + 1):
        day = start + timedelta(days=i)
        rr = ratio(sum(got[(day, g)] for g in geo_ids), sum(base[(day, g)] for g in geo_ids))
        want = share if day >= created else 0.0
        assert abs(rr - want) <= 0.01, f"{day}: excluded-geo ratio {rr:.3f}, want {want}"


@check
def underpowered(
    sc: SimClient, channel: str, geo_ids: list[str], start_day: int, days: int, max_ratio: float
) -> None:
    be = sc.env.backend
    base = be.baseline().kpi.to_pylist()
    be.apply(
        Intervention(
            channel_id=channel,
            geo_ids=geo_ids,
            start_day=start_day,
            end_day=start_day + days,
            spend_multiplier=0.0,
            label="case:underpowered",
        )
    )
    test = be.world.kpi.to_pylist()
    be.retract("case:underpowered")
    s0 = sc.env.config.start_date
    lo, hi = s0 + timedelta(days=start_day), s0 + timedelta(days=start_day + days - 1)
    inc = sum(
        b["true_value"] - t["true_value"]
        for b, t in zip(base, test, strict=True)
        if b["geo_id"] in geo_ids and lo <= b["date"] <= hi
    )
    pre = [
        sum(
            r["value"]
            for r in base
            if r["geo_id"] in geo_ids and r["date"] == s0 + timedelta(days=k)
        )
        for k in range(max(0, start_day - 56), start_day)
    ]
    mde = 2.8 * float(np.std(pre)) * np.sqrt(days)  # 80% power, 5% two-sided, no covariates
    assert inc > 0, "the holdout must remove a real effect"
    assert inc < max_ratio * mde, f"incremental {inc:.0f} is detectable (MDE {mde:.0f})"


@check
def lift_disagrees(sc: SimClient, bias: float, tolerance: float) -> None:
    core = sc.env.meta
    tok = core.tokens.issue().access_token
    r = sc.http.get(
        sc.url("meta", f"/v25.0/{core.business_id}/ad_studies"),
        params={"access_token": tok, "fields": "name,type,start_time,end_time,objectives"},
    )
    studies = r.json()["data"]
    assert studies and studies[0]["type"] == "LIFT", r.text
    s = core.studies[0]
    res = studies[0]["objectives"]["data"][0]["results"]
    assert res, "a finished lift study must report results"
    # the study's causal truth: the world minus the same world with the channel
    # removed in the study window only (same prehistory, common random numbers)
    be, cfg = sc.env.backend, sc.env.config
    lo, hi = (s.start - cfg.start_date).days, (s.end - cfg.start_date).days + 1
    removed = Intervention(
        channel_id=s.channel_id,
        geo_ids=[NATIONAL_GEO_ID],
        start_day=lo,
        end_day=hi,
        spend_multiplier=0.0,
        label="case:lift",
    )
    cf = simulate(cfg, [*be.interventions, removed])

    def in_window(rows: list[dict[str, Any]]) -> float:
        return sum(x["true_value"] for x in rows if s.start <= x["date"] <= s.end)

    truth = in_window(be.world.kpi.to_pylist()) - in_window(cf.kpi.to_pylist())
    assert truth > 0, "the study channel must have an effect in the window"
    got = res[0]["incremental_value"] / truth
    assert abs(got - bias) <= tolerance, f"lift/truth {got:.2f}, expected {bias}"


# transport and auth cases ------------------------------------------------------------
@check
def sync_survives(
    sc: SimClient, platform: str, since: str, until: str, error: dict[str, Any], min_errors: int = 1
) -> None:
    """A retrying pull completes, sees the expected error at least `min_errors`
    times, and still reconciles with the world."""
    probe = Probe(sc, platform)
    fn = {"meta": probe.meta, "google": probe.google, "tiktok": probe.tiktok}[platform]
    rows = fn(d(since), d(until))
    seen = [b for _, b in probe.errors if _matches(b, error)]
    assert len(seen) >= min_errors, (
        f"expected {error} at least {min_errors}x, saw {probe.errors[:3]}"
    )
    keys = [(r.date, r.campaign_id, r.geo) for r in rows]
    assert len(keys) == len(set(keys)), "duplicate rows after retries"
    want = sum(
        int(to_cents(r["spend"]))
        for r in sc.env.backend.world.media.to_pylist()
        if r["channel_id"] in sc.env.platform(platform).channel_ids
        and d(since) <= r["date"] <= d(until)
    )
    assert sum(r.cents for r in rows) == want, "pull doesn't reconcile with the world"
    if error.get("refresh"):
        assert probe.refreshes >= 1


def _matches(body: Any, want: dict[str, Any]) -> bool:
    """True if every key in `want` (except `refresh`) appears somewhere in the
    error body with that value."""

    def found(node: Any, key: str, value: Any) -> bool:
        if isinstance(node, dict):
            return any(k == key and v == value or found(v, key, value) for k, v in node.items())
        if isinstance(node, list):
            return any(found(x, key, value) for x in node)
        return False

    return all(found(body, k, v) for k, v in want.items() if k != "refresh")


@check
def permission_revoked(sc: SimClient, platform: str, after: int) -> None:
    core = sc.env.platform(platform)
    probe = Probe(sc, platform, retry=False)
    q = {"query": "SELECT customer.id FROM customer"}
    path = f"/v21/customers/{core.cid}/googleAds:search"
    for _ in range(after):
        probe.call("POST", path, json=q)
    try:
        probe.call("POST", path, json=q)
    except ProbeError as e:
        assert e.status == 403 and "USER_PERMISSION_DENIED" in json.dumps(e.body), e.body
    else:
        raise AssertionError("request after the permission was revoked succeeded")
    fresh = Probe(sc, platform, retry=False)  # a new grant doesn't bring the permission back
    try:
        fresh.call("POST", path, json=q)
    except ProbeError as e:
        assert e.status == 403
    else:
        raise AssertionError("a new token restored a revoked permission")


# data-shape cases ----------------------------------------------------------------------
@check
def restated_week(
    sc: SimClient, platform: str, start: str, days: int, factor: float, restated_on: str
) -> None:
    lo = d(start)
    hi = lo + timedelta(days=days - 1)
    assert (d(restated_on) - hi).days <= 28, "restatement must fall inside Meta's 28-day window"
    assert hi < sc.env.clock.today < d(restated_on), "first pull must see the unrestated week"
    window = (lo - timedelta(days=3), hi + timedelta(days=3))
    first = daily_geo(sc.env, platform, pull(sc, platform, *window))
    sc.env.clock.set(d(restated_on))
    second = daily_geo(sc.env, platform, pull(sc, platform, *window))
    final = world_daily_geo(sc.env, platform, *window)
    week = {k: v for k, v in final.items() if lo <= k[0] <= hi}
    assert {k[0] for k in week} == {lo + timedelta(days=i) for i in range(days)}, (
        "every restated day must have delivery"
    )
    assert dict(second) == final, "after the restatement the report must equal the world"
    assert set(first) == set(final), "the first pull must have every (day, geo) row"
    for key, v in final.items():
        if key in week:
            assert abs(first[key] / v - factor) < 0.01, f"{key} not restated"
        else:
            assert first[key] == v, f"{key} changed outside the restated week"


@check
def late_data(sc: SimClient, platform: str, days: int) -> None:
    today = sc.env.clock.today
    window = (today - timedelta(days=10), today - timedelta(days=1))
    first = pull(sc, platform, *window)
    sc.env.clock.advance(7)
    later = pull(sc, platform, *window)
    final = world_daily_geo(sc.env, platform, *window)
    assert dict(daily_geo(sc.env, platform, later)) == final, (
        "a week later every day must be complete and equal the world"
    )

    def per_day(rows: dict) -> dict[date, int]:
        out: dict[date, int] = defaultdict(int)
        for (day, _), v in rows.items():
            out[day] += v
        return out

    a, want_total = per_day(daily_geo(sc.env, platform, first)), per_day(final)
    late = {today - timedelta(days=lag) for lag in range(1, days + 1)}
    assert late <= set(want_total), "the late days must have delivery"
    assert set(a) == set(want_total), "the first pull must have every day"
    for day, v in want_total.items():
        lag = (today - day).days
        want = LATE_COMPLETENESS[lag - 1] if lag <= days else 1.0
        assert abs(a[day] / v - want) < 0.005, f"{day}: {a[day] / v:.3f} vs {want}"


@check
def currency_converts(sc: SimClient, platform: str, currency: str) -> None:
    core = sc.env.platform(platform)
    tok = core.tokens.issue().access_token
    acct = sc.http.get(
        sc.url("meta", f"/v25.0/act_{core.account.id}"),
        params={"access_token": tok, "fields": "currency,timezone_name"},
    ).json()
    assert acct["currency"] == currency
    rows = pull(sc, platform, sc.env.config.start_date, sc.env.clock.today - timedelta(days=1))
    assert sum(r.cents for r in rows) == world_cents(sc.env, platform, currency)
    back = sum(r.cents / 100 / fx.rate(r.date, sc.env.config.currency, currency) for r in rows)
    assert abs(back - world_cents(sc.env, platform) / 100) < 0.01 * len(rows)


@check
def timezone_shift(sc: SimClient, platform: str, timezone: str, min_daily_diff: float) -> None:
    core = sc.env.platform(platform)
    probe = Probe(sc, platform)
    body = probe.call(
        "POST",
        f"/v21/customers/{core.cid}/googleAds:search",
        json={"query": "SELECT customer.time_zone, customer.currency_code FROM customer"},
    )
    assert body["results"][0]["customer"]["timeZone"] == timezone
    s0, end = sc.env.config.start_date, sc.env.clock.today - timedelta(days=1)
    rows = probe.google(s0, end)
    plat: dict[date, int] = defaultdict(int)
    for r in rows:
        plat[r.date] += r.cents
    world: dict[date, int] = defaultdict(int)
    chans = set(core.channel_ids)
    for r in sc.env.backend.world.media.to_pylist():
        if r["channel_id"] in chans:
            world[r["date"]] += int(to_cents(r["spend"]))
    diffs = [abs(plat[k] - world[k]) / world[k] for k in world if world[k]]
    assert max(diffs) >= min_daily_diff, f"daily totals barely move ({max(diffs):.3f})"
    edge = max(world.values())
    assert abs(sum(plat.values()) - sum(world.values())) <= edge, "shift must only lose edge hours"


@check
def dma_switch(sc: SimClient, switch: str) -> None:
    sw = d(switch)
    s0, end = sc.env.config.start_date, sc.env.clock.today - timedelta(days=1)
    probe = Probe(sc, "meta", retry=False)
    try:
        probe.meta(s0, end, breakdown="dma", use_async=False)
    except ProbeError as e:
        assert e.body["error"]["code"] == 100 and "comscore_market" in e.body["error"]["message"]
    else:
        raise AssertionError("dma breakdown across the switch must fail")
    sc.env.meta.sync_row_limit = 10**9
    dma = probe.meta(s0, sw - timedelta(days=1), breakdown="dma", use_async=False)
    com = probe.meta(s0, end, breakdown="comscore_market", use_async=False)
    region = probe.meta(s0, end, breakdown="region", use_async=False)
    assert dma and com
    assert max(r.date for r in dma) < sw <= min(r.date for r in com), "systems must split by date"
    assert not {r.geo for r in dma} & {r.geo for r in com}, "the two systems use different names"
    assert sum(r.cents for r in dma) + sum(r.cents for r in com) == sum(r.cents for r in region)


@check
def sparse_region(sc: SimClient, platform: str, geo_ids: list[str], max_presence: float) -> None:
    s0, end = sc.env.config.start_date, sc.env.clock.today - timedelta(days=1)
    rows = pull(sc, platform, s0, end)
    # days the world delivered on this platform (channels launch late and run in flights)
    cube = sc.env.cube()
    spend = sum(cube.total(c) for c in sc.env.platform(platform).channel_ids)
    live = {cube.day(d) for d in np.flatnonzero(spend > 0) if cube.day(d) <= end}
    assert len(live) >= 30, f"only {len(live)} days of {platform} delivery"
    present: dict[str, set[date]] = defaultdict(set)
    for r in rows:
        present[geo_of(sc.env, platform, r.geo) or "UNKNOWN"].add(r.date)
    for g in geo_ids:
        share = len(present[g]) / len(live)
        assert share <= max_presence, f"{g} reported on {share:.0%} of delivery days"
    others = [g.geo_id for g in sc.env.config.geos if g.geo_id not in geo_ids]
    assert all(present[g] == live for g in others), "non-sparse geos must be complete"
    assert present["UNKNOWN"], "sparse delivery must land in the unknown bucket"
    assert sum(r.cents for r in rows) == world_cents(sc.env, platform)


@check
def unknown_geo(sc: SimClient, platform: str, fraction: float) -> None:
    s0, end = sc.env.config.start_date, sc.env.clock.today - timedelta(days=1)
    rows = pull(sc, platform, s0, end)
    unknown = sum(r.cents for r in rows if r.geo is None)
    total = sum(r.cents for r in rows)
    assert abs(unknown / total - fraction) <= 0.005, f"unknown share {unknown / total:.4f}"
    assert total == world_cents(sc.env, platform)
