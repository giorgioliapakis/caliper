"""Reference clients that pull the simulators the way a connector would:
follow every page, wait for async jobs, retry rate limits and outages, refresh
expired tokens. Tests and edge-case checks use them to prove the simulators
behave; they are deliberately simple and are not the production connectors
(those are M2, in `caliper`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from caliper_sim.testing import SimClient


class ProbeError(Exception):
    def __init__(self, status: int, body: Any) -> None:
        super().__init__(f"{status}: {body}")
        self.status, self.body = status, body


@dataclass
class Row:
    date: date
    campaign_id: str
    geo: str | None  # platform geo label/key; None for unknown
    cents: int
    impressions: int
    clicks: int


@dataclass
class Probe:
    sc: SimClient
    platform: str
    retry: bool = True
    max_attempts: int = 200
    errors: list[tuple[int, Any]] = field(default_factory=list)
    requests: int = 0
    refreshes: int = 0

    def __post_init__(self) -> None:
        tok = self.core.tokens.issue()
        self.access, self.refresh_token = tok.access_token, tok.refresh_token

    @property
    def core(self) -> Any:
        return self.sc.env.platform(self.platform)

    # transport --------------------------------------------------------------
    def call(self, method: str, path: str, **kw: Any) -> Any:
        for _ in range(self.max_attempts):
            self.requests += 1
            r = self.sc.http.request(method, self.sc.url(self.platform, path), **self.auth(kw))
            body = r.json()
            verdict = self.classify(r.status_code, body)
            if verdict == "ok":
                return body
            self.errors.append((r.status_code, body))
            if verdict == "refresh" and self.retry:
                self.do_refresh()
                continue
            if verdict == "retry" and self.retry:
                continue
            raise ProbeError(r.status_code, body)
        raise ProbeError(0, "too many attempts")

    def auth(self, kw: dict[str, Any]) -> dict[str, Any]:
        kw = dict(kw)
        headers = dict(kw.pop("headers", {}) or {})
        if self.platform == "meta":
            params = dict(kw.pop("params", {}) or {})
            params["access_token"] = self.access
            kw["params"] = params
        elif self.platform == "google":
            headers["Authorization"] = f"Bearer {self.access}"
            headers["developer-token"] = self.sc.env.google.developer_token
        elif self.platform == "tiktok":
            headers["Access-Token"] = self.access
        elif self.platform == "shopify":
            headers["X-Shopify-Access-Token"] = self.access
        else:
            headers["Authorization"] = f"Bearer {self.access}"
        kw["headers"] = headers
        return kw

    def classify(self, status: int, body: Any) -> str:
        if self.platform == "meta":
            if status == 200:
                return "ok"
            err = body.get("error", {})
            if err.get("code") == 190 and err.get("error_subcode") == 463:
                return "refresh"
            if err.get("code") in (1, 2, 4, 17, 613, 80000, 80004) or status >= 500:
                return "retry"
            return "fail"
        if self.platform == "google":
            if status == 200:
                return "ok"
            if status in (429, 500, 503):
                return "retry"
            codes = [
                e.get("errorCode", {})
                for d in body.get("error", {}).get("details", [])
                for e in d.get("errors", [])
            ]
            if {"authenticationError": "OAUTH_TOKEN_EXPIRED"} in codes:
                return "refresh"
            return "fail"
        if self.platform == "tiktok":
            code = body.get("code")
            if code == 0:
                return "ok"
            if code in (40100, 50000, 60001):
                return "retry"
            if code == 40102:
                return "refresh"
            return "fail"
        if self.platform == "shopify":
            if status == 200 and not any(
                e.get("extensions", {}).get("code") == "THROTTLED" for e in body.get("errors", [])
            ):
                if body.get("errors"):
                    return "fail"
                return "ok"
            return "retry" if status in (200, 500, 503) else "fail"
        return "ok" if status == 200 else ("retry" if status in (429, 500, 503) else "fail")

    def do_refresh(self) -> None:
        self.refreshes += 1
        t = self.core.tokens
        if self.platform == "google":
            r = self.sc.http.post(
                self.sc.url("google", "/oauth/token"),
                data={
                    "grant_type": "refresh_token",
                    "client_id": t.client_id,
                    "client_secret": t.client_secret,
                    "refresh_token": self.refresh_token,
                },
            )
            body = r.json()
            if r.status_code != 200:
                raise ProbeError(r.status_code, body)
            self.access = body["access_token"]
        elif self.platform == "meta":
            r = self.sc.http.get(
                self.sc.url("meta", "/v25.0/oauth/access_token"),
                params={
                    "grant_type": "refresh_token",
                    "client_id": t.client_id,
                    "client_secret": t.client_secret,
                    "refresh_token": self.refresh_token,
                },
            )
            if r.status_code != 200:
                raise ProbeError(r.status_code, r.json())
            self.access = r.json()["access_token"]
        elif self.platform == "tiktok":
            r = self.sc.http.post(
                self.sc.url("tiktok", "/open_api/v1.3/oauth2/refresh_token/"),
                json={
                    "app_id": t.client_id,
                    "secret": t.client_secret,
                    "refresh_token": self.refresh_token,
                },
            )
            body = r.json()
            if body.get("code") != 0:
                raise ProbeError(r.status_code, body)
            self.access = body["data"]["access_token"]
        else:
            raise ProbeError(401, "no refresh for this platform")

    # Meta ---------------------------------------------------------------------
    def meta(
        self,
        since: date,
        until: date,
        breakdown: str = "region",
        use_async: bool = True,
        limit: int = 500,
    ) -> list[Row]:
        act = f"act_{self.sc.env.meta.account.id}"
        params = {
            "level": "campaign",
            "time_increment": "1",
            "breakdowns": breakdown,
            "fields": "campaign_id,spend,impressions,clicks",
            "time_range": json.dumps({"since": since.isoformat(), "until": until.isoformat()}),
        }
        if use_async:
            run = self.call("POST", f"/v25.0/{act}/insights", data=params)["report_run_id"]
            for _ in range(50):
                status = self.call("GET", f"/v25.0/{run}")
                if status["async_status"] == "Job Completed":
                    break
                if status["async_status"] == "Job Failed":
                    raise ProbeError(200, status)
            path, query = f"/v25.0/{run}/insights", {"limit": str(limit)}
        else:
            path, query = f"/v25.0/{act}/insights", {**params, "limit": str(limit)}
        rows: list[Row] = []
        while True:
            body = self.call("GET", path, params=query)
            for r in body["data"]:
                label = r.get(breakdown)
                rows.append(
                    Row(
                        date.fromisoformat(r["date_start"]),
                        r["campaign_id"],
                        None if label == "Unknown" else label,
                        round(float(r["spend"]) * 100),
                        int(r["impressions"]),
                        int(r["clicks"]),
                    )
                )
            after = body.get("paging", {}).get("cursors", {}).get("after")
            if "next" not in body.get("paging", {}):
                return rows
            query = {**query, "after": after}

    # Google Ads -----------------------------------------------------------------
    def google(self, since: date, until: date, stream: bool = False) -> list[Row]:
        cid = self.sc.env.google.cid
        q = (
            "SELECT campaign.id, segments.date, segments.geo_target_region, "
            "metrics.cost_micros, metrics.impressions, metrics.clicks FROM user_location_view "
            f"WHERE segments.date BETWEEN '{since.isoformat()}' AND '{until.isoformat()}'"
        )
        rows: list[Row] = []

        def add(results: list[dict[str, Any]]) -> None:
            for r in results:
                micros = int(r["metrics"]["costMicros"])
                assert micros % 10_000 == 0, "cost_micros must be whole cents in the simulator"
                rows.append(
                    Row(
                        date.fromisoformat(r["segments"]["date"]),
                        r["campaign"]["id"],
                        r["segments"].get("geoTargetRegion"),
                        micros // 10_000,
                        int(r["metrics"].get("impressions", 0)),
                        int(r["metrics"].get("clicks", 0)),
                    )
                )

        if stream:
            for batch in self.call(
                "POST", f"/v21/customers/{cid}/googleAds:searchStream", json={"query": q}
            ):
                add(batch.get("results", []))
            return rows
        body_in: dict[str, Any] = {"query": q}
        while True:
            body = self.call("POST", f"/v21/customers/{cid}/googleAds:search", json=body_in)
            add(body.get("results", []))
            if "nextPageToken" not in body:
                return rows
            body_in = {"query": q, "pageToken": body["nextPageToken"]}

    # TikTok -----------------------------------------------------------------------
    def tiktok(self, since: date, until: date, page_size: int = 1000) -> list[Row]:
        adv = self.sc.env.tiktok.account.id
        rows: list[Row] = []
        start = since
        while start <= until:
            end = min(until, start + timedelta(days=29))
            page = 1
            while True:
                body = self.call(
                    "GET",
                    "/open_api/v1.3/report/integrated/get/",
                    params={
                        "advertiser_id": adv,
                        "report_type": "AUDIENCE",
                        "data_level": "AUCTION_CAMPAIGN",
                        "dimensions": json.dumps(["campaign_id", "stat_time_day", "province_id"]),
                        "metrics": json.dumps(["spend", "impressions", "clicks"]),
                        "start_date": start.isoformat(),
                        "end_date": end.isoformat(),
                        "page": str(page),
                        "page_size": str(page_size),
                    },
                )
                for r in body["data"]["list"]:
                    d, m = r["dimensions"], r["metrics"]
                    rows.append(
                        Row(
                            date.fromisoformat(d["stat_time_day"][:10]),
                            d["campaign_id"],
                            None if d["province_id"] == "-" else d["province_id"],
                            round(float(m["spend"]) * 100),
                            int(m["impressions"]),
                            int(m["clicks"]),
                        )
                    )
                info = body["data"]["page_info"]
                if page >= info["total_page"]:
                    break
                page += 1
            start = end + timedelta(days=1)
        return rows

    # KPI sources ------------------------------------------------------------------
    def shopify_daily(
        self, since: date, until: date, first: int = 250
    ) -> dict[tuple[date, str], int]:
        """Order cents by (shop-local day, province code)."""
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(self.sc.env.brand.timezone)
        q = f"created_at:>={since.isoformat()} created_at:<{(until + timedelta(days=1)).isoformat()}"
        gql = """query($first:Int!,$after:String,$q:String){ orders(first:$first, after:$after, query:$q,
                 sortKey: CREATED_AT) { edges { cursor node { createdAt totalPriceSet { shopMoney { amount } }
                 shippingAddress { provinceCode countryCodeV2 } } } pageInfo { hasNextPage endCursor } } }"""
        out: dict[tuple[date, str], int] = {}
        after = None
        while True:
            body = self.call(
                "POST",
                "/admin/api/2026-10/graphql.json",
                json={"query": gql, "variables": {"first": first, "after": after, "q": q}},
            )
            conn = body["data"]["orders"]
            for e in conn["edges"]:
                n = e["node"]
                local = (
                    datetime.fromisoformat(n["createdAt"].replace("Z", "+00:00"))
                    .astimezone(tz)
                    .date()
                )
                a = n["shippingAddress"]
                k = (local, f"{a['countryCodeV2']}-{a['provinceCode']}")
                out[k] = out.get(k, 0) + round(
                    float(n["totalPriceSet"]["shopMoney"]["amount"]) * 100
                )
            if not conn["pageInfo"]["hasNextPage"]:
                return out
            after = conn["pageInfo"]["endCursor"]

    def ga4_daily(
        self, since: date, until: date, limit: int = 10_000
    ) -> dict[tuple[date, str], int]:
        """purchaseRevenue cents by (date, region name)."""
        pid = self.sc.env.ga4.property_id
        out: dict[tuple[date, str], int] = {}
        offset = 0
        while True:
            body = self.call(
                "POST",
                f"/v1beta/properties/{pid}:runReport",
                json={
                    "dateRanges": [{"startDate": since.isoformat(), "endDate": until.isoformat()}],
                    "dimensions": [{"name": "date"}, {"name": "region"}],
                    "metrics": [{"name": "purchaseRevenue"}],
                    "limit": limit,
                    "offset": offset,
                },
            )
            rows = body.get("rows", [])
            for r in rows:
                d = datetime.strptime(r["dimensionValues"][0]["value"], "%Y%m%d").date()
                out[(d, r["dimensionValues"][1]["value"])] = round(
                    float(r["metricValues"][0]["value"]) * 100
                )
            offset += len(rows)
            if offset >= body["rowCount"] or not rows:
                return out
