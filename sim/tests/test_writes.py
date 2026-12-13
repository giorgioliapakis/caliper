"""Geo exclusion writes change delivery through the world."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pytest

from caliper_sim.cases.checks import daily_geo, exclude, pull, twin
from caliper_sim.chaos import Chaos

TODAY = date(2025, 3, 1)
HOLDOUT = ["US-OR", "US-NV"]


def excluded_ratio(sc, cf, platform, campaign, days=14):
    end = TODAY + timedelta(days=days - 1)
    got = daily_geo(sc.env, platform, pull(sc, platform, TODAY, end), {campaign.id})
    base = daily_geo(cf.env, platform, pull(cf, platform, TODAY, end), {campaign.id})
    num = sum(v for (_, g), v in got.items() if g in HOLDOUT)
    den = sum(v for (_, g), v in base.items() if g in HOLDOUT)
    other = sum(v for (_, g), v in got.items() if g not in HOLDOUT)
    other_cf = sum(v for (_, g), v in base.items() if g not in HOLDOUT)
    return num / den, other / other_cf


@pytest.mark.parametrize("platform", ["meta", "google", "tiktok"])
def test_exclusions_change_delivery(make_client, platform: str) -> None:
    # us_dtc's TikTok launches on day 100; the adversarial brand runs it from day 0
    brand = "adversarial" if platform == "tiktok" else "us_dtc"
    sc = make_client(brand, today=TODAY, chaos={platform: Chaos(automated_leak_fraction=0.25)})
    cf = twin(sc)
    exclude(sc, platform, HOLDOUT)
    for s in (sc, cf):
        s.env.clock.advance(14)
    for c in sc.env.platform(platform).campaigns:
        held, rest = excluded_ratio(sc, cf, platform, c)
        assert held == pytest.approx(0.25 if c.automated else 0.0, abs=0.005), c.name
        assert rest == 1.0, "delivery outside the holdout is unchanged"


def test_exclusion_is_a_holdout_intervention(make_client) -> None:
    sc = make_client(today=TODAY)
    exclude(sc, "meta", HOLDOUT)
    (iv,) = sc.env.backend.interventions
    assert iv.label == "meta:exclusions"
    assert iv.channel_id == "meta" and sorted(iv.geo_ids) == sorted(HOLDOUT)
    assert iv.spend_multiplier == 0.0 and iv.leak_fraction == 0.0
    assert iv.start_day == (TODAY - sc.env.config.start_date).days
    assert iv.end_day == sc.env.config.n_days


def test_world_echoes_exactly_the_applied_interventions(make_client) -> None:
    sc = make_client(today=TODAY, chaos={"meta": Chaos(automated_leak_fraction=0.3)})
    assert sc.env.backend.world.interventions == []
    exclude(sc, "meta", HOLDOUT)
    exclude(sc, "google", ["US-OR"])
    applied = list(sc.env.backend.interventions)
    assert {iv.label for iv in applied} == {"meta:exclusions", "google:exclusions"}
    assert sc.env.backend.world.interventions == applied
    # re-planning retracts the platform's old set before applying the new one
    exclude(sc, "meta", ["US-NV"])
    applied = list(sc.env.backend.interventions)
    meta = [iv for iv in applied if iv.label == "meta:exclusions"]
    assert meta and all(iv.geo_ids == ["US-NV"] for iv in meta)
    assert sc.env.backend.world.interventions == applied


def test_partial_exclusion_scales_delivery(make_client) -> None:
    sc = make_client(today=TODAY)
    core = sc.env.meta
    c = core.campaigns[1]
    tok = sc.token("meta")
    key = sc.env.crosswalk.by_geo["US-OR"].meta_region_key
    r = sc.http.post(
        sc.url("meta", f"/v25.0/{core.adset_id(c)}"),
        data={
            "access_token": tok,
            "targeting": json.dumps({"excluded_geo_locations": {"regions": [{"key": key}]}}),
        },
    )
    assert r.json() == {"success": True}
    (iv,) = sc.env.backend.interventions
    assert 0 < iv.spend_multiplier < 1 and iv.geo_ids == ["US-OR"]
    adset = sc.http.get(
        sc.url("meta", f"/v25.0/{core.adset_id(c)}"),
        params={"access_token": tok, "fields": "targeting"},
    ).json()
    assert adset["targeting"]["excluded_geo_locations"]["regions"][0]["key"] == key


def test_meta_rejects_unknown_location_key(make_client) -> None:
    sc = make_client(today=TODAY)
    c = sc.env.meta.campaigns[0]
    r = sc.http.post(
        sc.url("meta", f"/v25.0/{sc.env.meta.adset_id(c)}"),
        data={
            "access_token": sc.token("meta"),
            "targeting": json.dumps({"excluded_geo_locations": {"regions": [{"key": "999999"}]}}),
        },
    )
    assert r.status_code == 400 and r.json()["error"]["error_subcode"] == 1487756
    assert sc.env.backend.interventions == []


def test_removing_an_exclusion_restores_delivery(make_client) -> None:
    sc = make_client(today=TODAY)
    exclude(sc, "tiktok", HOLDOUT)
    sc.env.clock.advance(7)
    exclude(sc, "tiktok", [])
    (iv,) = sc.env.backend.interventions
    assert iv.end_day - iv.start_day == 7


def test_google_criteria_round_trip(make_client) -> None:
    sc = make_client(today=TODAY)
    core = sc.env.google
    c = core.campaigns[0]
    headers = {
        "Authorization": f"Bearer {sc.token('google')}",
        "developer-token": core.developer_token,
    }
    geo = sc.env.crosswalk.by_geo["US-OR"]
    op = {
        "create": {
            "campaign": f"customers/{core.cid}/campaigns/{c.id}",
            "negative": True,
            "location": {"geoTargetConstant": geo.google_resource},
        }
    }
    url = sc.url("google", f"/v21/customers/{core.cid}/campaignCriteria:mutate")
    r = sc.http.post(url, headers=headers, json={"operations": [op], "validateOnly": True})
    assert r.status_code == 200 and sc.env.backend.interventions == []
    rn = sc.http.post(url, headers=headers, json={"operations": [op]}).json()["results"][0][
        "resourceName"
    ]
    assert rn == f"customers/{core.cid}/campaignCriteria/{c.id}~{geo.google_criterion_id}"
    dup = sc.http.post(url, headers=headers, json={"operations": [op]})
    assert dup.status_code == 400
    q = (
        "SELECT campaign.id, campaign_criterion.criterion_id, campaign_criterion.negative, "
        "campaign_criterion.location.geo_target_constant FROM campaign_criterion "
        f"WHERE campaign_criterion.negative = TRUE AND campaign.id = {c.id}"
    )
    s = sc.http.post(
        sc.url("google", f"/v21/customers/{core.cid}/googleAds:search"),
        headers=headers,
        json={"query": q},
    ).json()
    assert [r["campaignCriterion"]["location"]["geoTargetConstant"] for r in s["results"]] == [
        geo.google_resource
    ]
    sc.http.post(url, headers=headers, json={"operations": [{"remove": rn}]})
    assert core.excluded_geos(c.id) == []


def test_tiktok_adgroup_exclusions_visible(make_client) -> None:
    sc = make_client(today=TODAY)
    exclude(sc, "tiktok", HOLDOUT)
    r = sc.http.get(
        sc.url("tiktok", "/open_api/v1.3/adgroup/get/"),
        headers={"Access-Token": sc.token("tiktok")},
        params={"advertiser_id": sc.env.tiktok.account.id, "page_size": "100"},
    ).json()
    want = sorted(sc.env.crosswalk.by_geo[g].tiktok_location_id for g in HOLDOUT)
    assert all(sorted(a["excluded_location_ids"]) == want for a in r["data"]["list"])


def test_automated_campaign_types_are_labelled(make_client) -> None:
    sc = make_client()
    meta = sc.http.get(
        sc.url("meta", f"/v25.0/act_{sc.env.meta.account.id}/campaigns"),
        params={"access_token": sc.token("meta"), "fields": "name,smart_promotion_type"},
    ).json()["data"]
    assert sum(c["smart_promotion_type"] == "AUTOMATED_SHOPPING_ADS" for c in meta) == 1
    core = sc.env.google
    g = sc.http.post(
        sc.url("google", f"/v21/customers/{core.cid}/googleAds:search"),
        headers={
            "Authorization": f"Bearer {sc.token('google')}",
            "developer-token": core.developer_token,
        },
        json={"query": "SELECT campaign.id, campaign.advertising_channel_type FROM campaign"},
    ).json()["results"]
    types = [r["campaign"]["advertisingChannelType"] for r in g]
    assert types.count("PERFORMANCE_MAX") == 1 and "SEARCH" in types
    t = sc.http.get(
        sc.url("tiktok", "/open_api/v1.3/campaign/get/"),
        headers={"Access-Token": sc.token("tiktok")},
        params={"advertiser_id": sc.env.tiktok.account.id},
    ).json()["data"]["list"]
    assert sum(c["is_smart_performance_campaign"] for c in t) == 1


def _dense(core, field: str) -> np.ndarray:
    d = core.delivery()
    cfg = core.env.config
    out = np.zeros((cfg.n_days, len(cfg.geos), len(core.campaigns)), dtype=np.int64)
    ok = d.geo >= 0
    np.add.at(out, (d.day[ok], d.geo[ok], d.campaign[ok]), getattr(d, field)[ok])
    return out


def test_timezone_shift_happens_after_the_campaign_split(make_client) -> None:
    """Review M1 #5: each world day is split into campaigns first, then campaign
    amounts move into account days, so exclusion, restore and new-campaign
    boundaries don't move delivery between campaigns."""
    from caliper_sim.chaos import NewCampaign

    new = [NewCampaign(channel_id="meta", created_on=date(2025, 3, 8), share=0.2)]
    la = make_client(
        today=TODAY,
        chaos={"meta": Chaos(account_timezone="America/Los_Angeles", new_campaigns=new)},
    )
    ny = make_client(today=TODAY, chaos={"meta": Chaos(new_campaigns=new)})
    assert la.env.meta.delta_hours == -3 and ny.env.meta.delta_hours == 0
    for sc in (la, ny):
        core = sc.env.meta
        c0 = core.campaigns[0]
        core.set_exclusions(c0.id, {"US-OR"})  # 1 March
        sc.env.clock.advance(14)
        core.set_exclusions(c0.id, set())  # restored 15 March
        sc.env.clock.set(sc.env.config.start_date + timedelta(days=sc.env.config.n_days))
    for field in ("spend_cents", "impressions", "clicks"):
        world_days = _dense(ny.env.meta, field)
        moved = np.floor(world_days * 3 / 24 + 0.5).astype(np.int64)
        want = world_days - moved
        want[:-1] += moved[1:]  # early world hours belong to the previous LA day
        got = _dense(la.env.meta, field)
        bad = np.argwhere(got != want)
        assert not len(bad), f"{field}: first mismatch (day, geo, campaign) {bad[:3].tolist()}"
