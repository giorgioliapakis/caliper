"""Pagination is real: cursors and tokens, enforced page sizes, stable order."""

from __future__ import annotations

import json
from datetime import date

from caliper_sim.probes import Probe

TR = json.dumps({"since": "2025-03-01", "until": "2025-03-14"})


def meta_insights(sc, tok, **params):
    act = f"act_{sc.env.meta.account.id}"
    base = {
        "access_token": tok,
        "level": "campaign",
        "time_increment": "1",
        "breakdowns": "region",
        "fields": "campaign_id,spend",
        "time_range": TR,
    }
    return sc.http.get(sc.url("meta", f"/v25.0/{act}/insights"), params={**base, **params})


def test_meta_cursor_paging(make_client) -> None:
    sc = make_client()
    tok = sc.token("meta")
    big = meta_insights(sc, tok, limit="5000").json()
    assert len(big["data"]) == 500, "limit is capped at 500"
    first = meta_insights(sc, tok, limit="100").json()
    assert set(first["paging"]["cursors"]) == {"before", "after"}
    nxt = sc.http.get(first["paging"]["next"]).json()  # the next URL works as given
    assert nxt["data"][0] != first["data"][0]
    assert (
        nxt["data"]
        == meta_insights(sc, tok, limit="100", after=first["paging"]["cursors"]["after"]).json()[
            "data"
        ]
    )
    prev = sc.http.get(nxt["paging"]["previous"]).json()
    assert prev["data"] == first["data"]
    other = meta_insights(sc, tok, limit="100", breakdowns="country").json()
    bad = meta_insights(
        sc, tok, limit="100", after=other["paging"]["cursors"]["after"], breakdowns="region"
    )
    assert bad.status_code == 400 and bad.json()["error"]["code"] == 100

    # walk all pages: the last page has no `next`; page size doesn't change the rows
    def walk(body: dict) -> list[tuple]:
        rows = []
        while True:
            rows += [(r["date_start"], r["campaign_id"], r["region"]) for r in body["data"]]
            url = body["paging"].get("next")
            if not url:
                return rows
            body = sc.http.get(url).json()

    keys = walk(first)
    assert len(keys) == len(set(keys)) > 1000  # 51 geos x 14 days x campaigns: many pages
    assert keys == walk(meta_insights(sc, tok, limit="500").json())


def test_meta_large_sync_request_must_go_async(make_client) -> None:
    sc = make_client()
    sc.env.meta.sync_row_limit = 100
    r = meta_insights(sc, sc.token("meta"))
    err = r.json()["error"]
    assert (err["code"], err["error_subcode"]) == (1, 1487534)
    rows = Probe(sc, "meta").meta(date(2025, 3, 1), date(2025, 3, 14), use_async=True)
    assert len(rows) > 100


def test_meta_async_progress(make_client) -> None:
    sc = make_client()
    sc.env.meta.chaos.async_polls_to_complete = 3
    tok = sc.token("meta")
    act = f"act_{sc.env.meta.account.id}"
    run = sc.http.post(
        sc.url("meta", f"/v25.0/{act}/insights"), data={"access_token": tok, "time_range": TR}
    ).json()["report_run_id"]
    early = sc.http.get(sc.url("meta", f"/v25.0/{run}/insights"), params={"access_token": tok})
    assert early.status_code == 400
    seen = [
        sc.http.get(sc.url("meta", f"/v25.0/{run}"), params={"access_token": tok}).json()
        for _ in range(3)
    ]
    assert [s["async_status"] for s in seen] == ["Job Running", "Job Running", "Job Completed"]
    assert [s["async_percent_completion"] for s in seen] == [33, 66, 100]


def test_google_page_tokens(make_client) -> None:
    sc = make_client()
    core = sc.env.google
    core.page_size = 100
    headers = {
        "Authorization": f"Bearer {sc.token('google')}",
        "developer-token": core.developer_token,
    }
    url = sc.url("google", f"/v21/customers/{core.cid}/googleAds:search")
    q = (
        "SELECT campaign.id, segments.date, segments.geo_target_region, metrics.cost_micros "
        "FROM user_location_view WHERE segments.date BETWEEN '2025-03-01' AND '2025-03-14'"
    )
    r = sc.http.post(url, headers=headers, json={"query": q, "pageSize": 100})
    assert r.status_code == 400
    assert r.json()["error"]["details"][0]["errors"][0]["errorCode"] == {
        "requestError": "PAGE_SIZE_NOT_SUPPORTED"
    }
    pages, body = [], {"query": q, "searchSettings": {"returnTotalResultsCount": True}}
    while True:
        resp = sc.http.post(url, headers=headers, json=body).json()
        pages.append(resp["results"])
        if "nextPageToken" not in resp:
            break
        body = {"query": q, "pageToken": resp["nextPageToken"]}
    assert len(pages) > 2 and all(len(p) == 100 for p in pages[:-1]) and len(pages[-1]) <= 100
    flat = [r for p in pages for r in p]
    stream = sc.http.post(
        sc.url("google", f"/v21/customers/{core.cid}/googleAds:searchStream"),
        headers=headers,
        json={"query": q},
    ).json()
    assert flat == [r for b in stream for r in b["results"]]
    bad = sc.http.post(url, headers=headers, json={"query": q, "pageToken": "garbage"})
    assert bad.json()["error"]["details"][0]["errors"][0]["errorCode"] == {
        "requestError": "INVALID_PAGE_TOKEN"
    }


def test_google_gaql_errors(make_client) -> None:
    sc = make_client()
    core = sc.env.google
    headers = {
        "Authorization": f"Bearer {sc.token('google')}",
        "developer-token": core.developer_token,
    }
    url = sc.url("google", f"/v21/customers/{core.cid}/googleAds:search")

    def code(q: str) -> dict:
        return sc.http.post(url, headers=headers, json={"query": q}).json()["error"]["details"][0][
            "errors"
        ][0]["errorCode"]

    assert code("SELECT campaign.nope FROM campaign") == {"queryError": "UNRECOGNIZED_FIELD"}
    assert code("SELECT campaign.id FROM nope") == {
        "queryError": "BAD_RESOURCE_TYPE_IN_FROM_CLAUSE"
    }
    assert code("SELECT segments.date, metrics.clicks FROM campaign") == {
        "queryError": "EXPECTED_FILTERS_ON_DATE_RANGE"
    }
    assert code("SELECT campaign.id") == {"queryError": "MISSING_FROM_CLAUSE"}


def test_google_gaql_filters_and_order(make_client) -> None:
    sc = make_client(today=date(2025, 3, 15))
    core = sc.env.google
    headers = {
        "Authorization": f"Bearer {sc.token('google')}",
        "developer-token": core.developer_token,
    }
    url = sc.url("google", f"/v21/customers/{core.cid}/googleAds:search")
    q = (
        "SELECT campaign.id, segments.date, metrics.cost_micros FROM campaign "
        "WHERE segments.date DURING LAST_7_DAYS AND campaign.advertising_channel_type != 'PERFORMANCE_MAX' "
        "ORDER BY metrics.cost_micros DESC LIMIT 5"
    )
    res = sc.http.post(url, headers=headers, json={"query": q}).json()["results"]
    assert len(res) == 5
    costs = [int(r["metrics"]["costMicros"]) for r in res]
    assert costs == sorted(costs, reverse=True)
    assert all("2025-03-08" <= r["segments"]["date"] <= "2025-03-14" for r in res)


def test_tiktok_paging(make_client) -> None:
    sc = make_client()
    tok = sc.token("tiktok")

    def get(**p):
        base = {
            "advertiser_id": sc.env.tiktok.account.id,
            "report_type": "AUDIENCE",
            "data_level": "AUCTION_CAMPAIGN",
            "dimensions": json.dumps(["campaign_id", "stat_time_day", "province_id"]),
            "metrics": json.dumps(["spend"]),
            "start_date": "2025-03-01",
            "end_date": "2025-03-14",
        }
        return sc.http.get(
            sc.url("tiktok", "/open_api/v1.3/report/integrated/get/"),
            headers={"Access-Token": tok},
            params={**base, **p},
        ).json()

    assert get(page_size="1001")["code"] == 40002
    assert get(start_date="2025-01-01", end_date="2025-03-01")["code"] == 40002  # > 30 days daily
    p1 = get(page="1", page_size="200")["data"]
    info = p1["page_info"]
    assert info["total_page"] == -(-info["total_number"] // 200)
    rows = [
        r
        for page in range(1, info["total_page"] + 1)
        for r in get(page=str(page), page_size="200")["data"]["list"]
    ]
    assert (
        len(rows)
        == info["total_number"]
        == len({json.dumps(r["dimensions"], sort_keys=True) for r in rows})
    )
    assert get(page=str(info["total_page"] + 1), page_size="200")["data"]["list"] == []


def test_shopify_cursor_paging(make_client) -> None:
    sc = make_client()
    tok = sc.token("shopify")

    def q(first: int, after: str | None = None):
        gql = 'query($f:Int!,$a:String){ orders(first:$f, after:$a, query:"created_at:>=2025-03-01 created_at:<2025-03-03") { edges { cursor node { id } } pageInfo { hasNextPage endCursor } } }'
        return sc.http.post(
            sc.url("shopify", "/admin/api/2026-10/graphql.json"),
            headers={"X-Shopify-Access-Token": tok},
            json={"query": gql, "variables": {"f": first, "a": after}},
        ).json()

    assert "errors" in q(251)
    ids, after = [], None
    while True:
        conn = q(97, after)["data"]["orders"]
        ids += [e["node"]["id"] for e in conn["edges"]]
        if not conn["pageInfo"]["hasNextPage"]:
            break
        after = conn["pageInfo"]["endCursor"]
    assert len(ids) == len(set(ids)) > 97
    again, after = [], None
    while True:
        conn = q(250, after)["data"]["orders"]
        again += [e["node"]["id"] for e in conn["edges"]]
        if not conn["pageInfo"]["hasNextPage"]:
            break
        after = conn["pageInfo"]["endCursor"]
    assert again == ids


def test_stripe_paging_newest_first(make_client) -> None:
    sc = make_client()
    h = {"Authorization": f"Bearer {sc.token('stripe')}"}
    url = sc.url("stripe", "/v1/charges")
    assert sc.http.get(url, headers=h, params={"limit": 101}).status_code == 400
    lo, hi = 1740787200, 1740960000  # 2025-03-01 .. 2025-03-03 UTC
    seen, after = [], None
    while True:
        p = {"limit": 100, "created[gte]": lo, "created[lt]": hi}
        if after:
            p["starting_after"] = after
        body = sc.http.get(url, headers=h, params=p).json()
        seen += body["data"]
        if not body["has_more"]:
            break
        after = body["data"][-1]["id"]
    created = [c["created"] for c in seen]
    assert created == sorted(created, reverse=True) and all(lo <= c < hi for c in created)
    assert len({c["id"] for c in seen}) == len(seen) > 100


def test_ga4_limit_offset(make_client) -> None:
    sc = make_client()
    h = {"Authorization": f"Bearer {sc.token('ga4')}"}
    url = sc.url("ga4", f"/v1beta/properties/{sc.env.ga4.property_id}:runReport")
    body = {
        "dateRanges": [{"startDate": "2025-03-01", "endDate": "2025-03-07"}],
        "dimensions": [{"name": "date"}, {"name": "region"}],
        "metrics": [{"name": "purchaseRevenue"}],
    }
    assert sc.http.post(url, headers=h, json={**body, "limit": 250_001}).status_code == 400
    full = sc.http.post(url, headers=h, json=body).json()
    parts = [
        sc.http.post(url, headers=h, json={**body, "limit": 30, "offset": o}).json()
        for o in range(0, full["rowCount"], 30)
    ]
    assert [r for p in parts for r in p["rows"]] == full["rows"]
    assert all(p["rowCount"] == full["rowCount"] for p in parts)


def test_campaign_and_adset_insights_only_cover_that_node(make_client) -> None:
    """Review M1 #3: a campaign/ad set node's insights are that node's delivery,
    whatever fields are requested."""
    sc = make_client("us_dtc", n_days=120)
    core = sc.env.meta
    tok = sc.token("meta")
    tr = json.dumps({"since": "2025-02-01", "until": "2025-02-01"})

    def total(node: str, fields: str, **kw) -> tuple[int, int]:
        body = sc.http.get(
            sc.url("meta", f"/v25.0/{node}/insights"),
            params={"access_token": tok, "fields": fields, "time_range": tr, "limit": "500", **kw},
        ).json()
        return len(body["data"]), round(sum(float(r["spend"]) for r in body["data"]) * 100)

    account = total(core.act, "spend", level="campaign")[1]
    per_campaign = 0
    for c in core.campaigns:
        bare = total(c.id, "spend")
        assert bare == total(c.id, "campaign_id,spend")
        assert bare == total(c.id, "campaign_id,campaign_name,account_id,spend")
        assert bare[0] == 1, "one row for one campaign and day"
        assert total(core.adset_id(c), "spend") == total(core.adset_id(c), "adset_id,spend")
        assert total(core.adset_id(c), "spend")[1] == bare[1]
        for bd in ("region", "country"):
            assert total(c.id, "spend", breakdowns=bd)[1] == bare[1]
        per_campaign += bare[1]
    assert per_campaign == account
