"""Read-only ad-platform clients behind one interface (D411, D412).

Each client turns a platform's API into the same few things: the account's currency
and timezone, the campaigns on a channel with their excluded regions and settings,
daily delivery by region, the platform's own experiments, and (Meta) lift studies.
Regions are always the data's geo ids: each client maps them through the platform's
own location list, by name and country, so nothing here is tailored to one brand.

A client checks its token first and refuses one that can write (H_CREDENTIAL_TOO_BROAD):
the guard never holds a credential that could change an ad account.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from pydantic import SecretStr

from caliper.config import PlatformConnection
from caliper.guard.errors import GuardError
from caliper.guard.transport import Transport

PLATFORMS = ("meta", "google", "tiktok")


@dataclass
class Account:
    id: str
    currency: str | None
    timezone: str | None


@dataclass
class CampaignInfo:
    id: str
    name: str
    channel: str | None  # the data's channel id, or None if it maps to none
    automated: bool
    type_label: str  # e.g. PERFORMANCE_MAX, ADVANTAGE_PLUS, SMART_PLUS, SEARCH
    created_on: date | None
    excluded: set[str] = field(default_factory=set)  # the data's geo ids, on every ad set
    excluded_any: set[str] | None = None  # on any ad set (None: the same as `excluded`)
    presence: str | None = None  # Google: PRESENCE or PRESENCE_OR_INTEREST
    budget_id: str | None = None
    budget_shared: bool = False
    bid_strategy_id: str | None = None  # a portfolio strategy shared across campaigns
    settings: dict[str, Any] = field(default_factory=dict)  # what an edit would change


@dataclass
class DeliveryRow:
    day: date
    campaign_id: str
    geo: str | None  # the data's geo id; None: unknown or national
    spend: float
    impressions: float


@dataclass
class PlatformTest:
    id: str
    name: str
    kind: str
    start: date | None
    end: date | None
    campaigns: list[str] = field(default_factory=list)


@dataclass
class LiftStudy:
    id: str
    name: str
    start: date
    end: date
    campaigns: list[str]
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    ci_level: float | None
    objective: str = ""  # the outcome the platform measured, e.g. "purchase"
    measure: str | None = None  # "count" or "value"; None when the platform didn't say
    currency: str | None = None  # for a value measure


VALUE_OBJECTIVES = {"CONVERSION_VALUE", "VALUE", "PURCHASE_VALUE"}
COUNT_OBJECTIVES = {"CONVERSIONS", "CONVERSION", "PURCHASES"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


class GeoMap:
    """The data's geos <-> a platform's location keys, matched by name and country."""

    def __init__(self, geo_names: dict[str, dict[str, Any]]) -> None:
        self.by_name: dict[tuple[str, str | None], str] = {}
        for gid, g in geo_names.items():
            name = g.get("name") or gid
            self.by_name[(_norm(name), (g.get("country") or "").upper() or None)] = gid
            self.by_name.setdefault((_norm(name), None), gid)
        self.key_to_geo: dict[str, str] = {}
        self.geo_to_key: dict[str, str] = {}

    def add(self, key: str, name: str, country: str | None) -> None:
        gid = self.by_name.get((_norm(name), (country or "").upper() or None)) or self.by_name.get(
            (_norm(name), None)
        )
        if gid is not None and gid not in self.geo_to_key:
            self.key_to_geo[str(key)] = gid
            self.geo_to_key[gid] = str(key)

    def geo(self, key: Any) -> str | None:
        return None if key is None else self.key_to_geo.get(str(key))

    def by_label(self, name: str | None) -> str | None:
        """A geo from a report's region name (Meta's insights give names, not keys)."""
        if not name:
            return None
        gid = self.by_name.get((_norm(name), None))
        return gid if gid in self.geo_to_key else None


class PlatformClient(ABC):
    platform: str = ""
    read_scope: str = ""
    write_scopes: frozenset[str] = frozenset()

    def __init__(self, conn: PlatformConnection, geo_names: dict[str, dict[str, Any]]) -> None:
        self.conn = conn
        token = os.environ.get(conn.token_env, "")
        if not token:
            raise GuardError(
                "H_GUARD_NO_TOKEN",
                f"No {self.platform} token: {conn.token_env} is not set.",
                hint=f"A person issues a read-only {self.platform} token and sets "
                f"{conn.token_env}. It is never written to caliper.toml.",
            )
        self.token = SecretStr(token)
        dev = os.environ.get(conn.developer_token_env or "", "") if conn.developer_token_env else ""
        self.developer_token = SecretStr(dev)
        self.http = Transport(conn.base_url, [self.token, self.developer_token])
        self.geos = GeoMap(geo_names)
        self._geo_loaded = False
        self.channels = list(conn.channels)
        # a campaign is on a channel when its name says so; set patterns for other names
        self.patterns = {
            ch: re.compile(conn.channel_patterns.get(ch) or rf"\b{re.escape(ch)}\b", re.I)
            for ch in self.channels
        }

    def __repr__(self) -> str:  # never the token
        return f"<{type(self).__name__} {self.conn.base_url}>"

    # what every client does ---------------------------------------------------------
    def channel_of(self, campaign_name: str) -> str | None:
        for ch, pat in self.patterns.items():
            if pat.search(campaign_name):
                return ch
        return self.channels[0] if len(self.channels) == 1 else None

    def check_credentials(self) -> list[str]:
        """The token's scopes; refuses a missing read scope or any write scope."""
        scopes = set(self.scopes())
        if self.read_scope not in scopes:
            raise GuardError(
                "H_PLATFORM_PERMISSION",
                f"The {self.platform} token can't read reports (no {self.read_scope}).",
                hint=f"Issue a token with only {self.read_scope}.",
            )
        broad = sorted(scopes & self.write_scopes)
        if broad:
            raise GuardError(
                "H_CREDENTIAL_TOO_BROAD",
                f"The {self.platform} token can change the ad account ({', '.join(broad)}). "
                "The guard only reads, so it refuses to hold a token that can write.",
                hint=f"Issue a {self.platform} token with only {self.read_scope} and set it in "
                f"{self.conn.token_env}.",
            )
        return sorted(scopes)

    def ensure_geos(self) -> None:
        if not self._geo_loaded:
            self.load_geos()
            self._geo_loaded = True

    @abstractmethod
    def scopes(self) -> list[str]: ...

    @abstractmethod
    def account(self) -> Account: ...

    @abstractmethod
    def load_geos(self) -> None: ...

    @abstractmethod
    def campaigns(self) -> list[CampaignInfo]: ...

    @abstractmethod
    def delivery(self, since: date, until: date) -> list[DeliveryRow]: ...

    def experiments(self) -> list[PlatformTest] | None:
        """The platform's own tests; None when this client can't read them."""
        return None

    def lift_studies(self) -> list[LiftStudy]:
        return []


# --- Meta ------------------------------------------------------------------------------

META_V = "/v25.0"


def _meta_classify(status: int, body: Any) -> str:
    if status == 200 and not (isinstance(body, dict) and "error" in body):
        return "ok"
    err = body.get("error", {}) if isinstance(body, dict) else {}
    if err.get("code") == 190:
        return "auth"
    if err.get("is_transient") or err.get("code") in (4, 17, 613, 80000, 80004) or status >= 500:
        return "retry"
    return "fail"


class MetaClient(PlatformClient):
    platform = "meta"
    read_scope = "ads_read"
    write_scopes = frozenset({"ads_management", "business_management"})

    def _get(self, path: str, **params: Any) -> Any:
        return self.http.request(
            "GET",
            f"{META_V}{path}",
            classify=_meta_classify,
            params=params,
            headers={"Authorization": f"Bearer {self.token.get_secret_value()}"},
        )

    def _all(self, path: str, **params: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        params = {"limit": "500", **params}
        while True:
            body = self._get(path, **params)
            out.extend(body.get("data", []))
            paging = body.get("paging", {})
            if "next" not in paging:
                return out
            params = {**params, "after": paging["cursors"]["after"]}

    def scopes(self) -> list[str]:
        perms = self._get("/me/permissions").get("data", [])
        return [p["permission"] for p in perms if p.get("status") == "granted"]

    @property
    def act(self) -> str:
        if self.conn.account_id:
            a = self.conn.account_id
            return a if a.startswith("act_") else f"act_{a}"
        accounts = self._all("/me/adaccounts", fields="id,account_id")
        if len(accounts) != 1:
            raise GuardError(
                "E_GUARD_ACCOUNT",
                f"The Meta token reaches {len(accounts)} ad accounts.",
                hint="Set `account_id` for meta in [guard.platforms.meta].",
            )
        self.conn.account_id = accounts[0]["id"]
        return self.conn.account_id

    def account(self) -> Account:
        a = self._get(f"/{self.act}", fields="account_id,currency,timezone_name")
        return Account(
            str(a.get("account_id") or self.act), a.get("currency"), a.get("timezone_name")
        )

    def load_geos(self) -> None:
        for r in self._all("/search", type="adgeolocation", location_types='["region"]'):
            self.geos.add(r["key"], r["name"], r.get("country_code"))

    def campaigns(self) -> list[CampaignInfo]:
        self.ensure_geos()
        camps = self._all(
            f"/{self.act}/campaigns",
            fields="id,name,smart_promotion_type,created_time,daily_budget,bid_strategy",
        )
        excluded: dict[str, set[str]] = {}
        anywhere: dict[str, set[str]] = {}
        for a in self._all(f"/{self.act}/adsets", fields="id,campaign_id,targeting"):
            regions = ((a.get("targeting") or {}).get("excluded_geo_locations") or {}).get(
                "regions", []
            )
            geos = {g for r in regions if (g := self.geos.geo(r.get("key"))) is not None}
            # a region is excluded from a campaign only if every ad set excludes it
            prev = excluded.get(a["campaign_id"])
            excluded[a["campaign_id"]] = geos if prev is None else prev & geos
            anywhere.setdefault(a["campaign_id"], set()).update(geos)
        out = []
        for c in camps:
            automated = c.get("smart_promotion_type") == "AUTOMATED_SHOPPING_ADS"
            out.append(
                CampaignInfo(
                    id=c["id"],
                    name=c.get("name", ""),
                    channel=self.channel_of(c.get("name", "")),
                    automated=automated,
                    type_label="ADVANTAGE_PLUS" if automated else "MANUAL",
                    created_on=_day(c.get("created_time")),
                    excluded=excluded.get(c["id"], set()),
                    excluded_any=anywhere.get(c["id"], set()),
                    settings={
                        "daily_budget": int(c["daily_budget"]) / 100
                        if c.get("daily_budget")
                        else None,
                        "bid_strategy": c.get("bid_strategy"),
                    },
                )
            )
        return out

    def delivery(self, since: date, until: date) -> list[DeliveryRow]:
        """Daily spend by campaign and region, a week per request (Meta caps how many
        rows a synchronous insights call returns)."""
        self.ensure_geos()
        out: list[DeliveryRow] = []
        start = since
        while start <= until:
            end = min(until, start + timedelta(days=6))
            rows = self._all(
                f"/{self.act}/insights",
                level="campaign",
                time_increment="1",
                breakdowns="region",
                fields="campaign_id,spend,impressions",
                time_range=json.dumps({"since": start.isoformat(), "until": end.isoformat()}),
            )
            out.extend(
                DeliveryRow(
                    day=date.fromisoformat(r["date_start"]),
                    campaign_id=r["campaign_id"],
                    geo=self.geos.by_label(r.get("region")),
                    spend=float(r.get("spend", 0)),
                    impressions=float(r.get("impressions", 0)),
                )
                for r in rows
            )
            start = end + timedelta(days=1)
        return out

    def _studies(self) -> list[dict[str, Any]]:
        out = []
        for b in self._all("/me/businesses"):
            out.extend(
                self._all(
                    f"/{b['id']}/ad_studies",
                    fields="id,name,type,start_time,end_time,cells,objectives",
                )
            )
        return out

    def experiments(self) -> list[PlatformTest]:
        return [
            PlatformTest(
                id=s["id"],
                name=s.get("name", ""),
                kind=s.get("type", "LIFT"),
                start=_day(s.get("start_time")),
                end=_day(s.get("end_time")),
                campaigns=[
                    c
                    for cell in (s.get("cells") or {}).get("data", [])
                    for c in cell.get("campaigns", [])
                ],
            )
            for s in self._studies()
        ]

    def lift_studies(self) -> list[LiftStudy]:
        out = []
        for s in self._studies():
            if s.get("type") != "LIFT":
                continue
            for o in (s.get("objectives") or {}).get("data", []):
                kind = str(o.get("type") or "").upper()
                measure = (
                    "value"
                    if kind in VALUE_OBJECTIVES
                    else "count"
                    if kind in COUNT_OBJECTIVES
                    else None
                )
                for r in o.get("results") or []:
                    out.append(
                        LiftStudy(
                            id=s["id"],
                            name=s.get("name", ""),
                            start=_day(s["start_time"]),  # type: ignore[arg-type]
                            end=_day(s["end_time"]),  # type: ignore[arg-type]
                            campaigns=[
                                c
                                for cell in (s.get("cells") or {}).get("data", [])
                                for c in cell.get("campaigns", [])
                            ],
                            estimate=r.get("incremental_value"),
                            ci_low=r.get("incremental_value_lower"),
                            ci_high=r.get("incremental_value_upper"),
                            ci_level=r.get("confidence"),
                            objective=str(o.get("name") or ""),
                            measure=measure,
                            currency=r.get("currency") or o.get("currency"),
                        )
                    )
        return out


# --- Google Ads ------------------------------------------------------------------------

GOOGLE_V = "/v21"
AUTOMATED_GOOGLE = {"PERFORMANCE_MAX", "SMART", "DEMAND_GEN"}


def _google_classify(status: int, body: Any) -> str:
    if status == 200:
        return "ok"
    if status in (429, 500, 503):
        return "retry"
    if status == 401:
        return "auth"
    return "fail"


class GoogleClient(PlatformClient):
    platform = "google"
    read_scope = "read"
    write_scopes = frozenset({"write"})

    def _headers(self) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self.token.get_secret_value()}"}
        if self.developer_token.get_secret_value():
            h["developer-token"] = self.developer_token.get_secret_value()
        return h

    def scopes(self) -> list[str]:
        body = self.http.request(
            "GET", "/oauth2/v3/tokeninfo", classify=_google_classify, headers=self._headers()
        )
        return str(body.get("scope", "")).split()

    @property
    def cid(self) -> str:
        if self.conn.account_id:
            return self.conn.account_id.replace("-", "")
        body = self.http.request(
            "GET",
            f"{GOOGLE_V}/customers:listAccessibleCustomers",
            classify=_google_classify,
            headers=self._headers(),
        )
        names = body.get("resourceNames", [])
        if len(names) != 1:
            raise GuardError(
                "E_GUARD_ACCOUNT",
                f"The Google Ads token reaches {len(names)} customers.",
                hint="Set `account_id` for google in [guard.platforms.google].",
            )
        self.conn.account_id = names[0].split("/")[-1]
        return self.conn.account_id

    def search(self, query: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        body_in: dict[str, Any] = {"query": query}
        while True:
            body = self.http.request(
                "POST",
                f"{GOOGLE_V}/customers/{self.cid}/googleAds:search",
                classify=_google_classify,
                headers=self._headers(),
                json=body_in,
            )
            out.extend(body.get("results", []))
            if "nextPageToken" not in body:
                return out
            body_in = {"query": query, "pageToken": body["nextPageToken"]}

    def account(self) -> Account:
        r = self.search(
            "SELECT customer.id, customer.currency_code, customer.time_zone FROM customer"
        )
        c = r[0]["customer"] if r else {}
        return Account(str(c.get("id", self.cid)), c.get("currencyCode"), c.get("timeZone"))

    def load_geos(self) -> None:
        for r in self.search(
            "SELECT geo_target_constant.id, geo_target_constant.name, "
            "geo_target_constant.country_code, geo_target_constant.target_type "
            "FROM geo_target_constant"
        ):
            g = r["geoTargetConstant"]
            if g.get("targetType") == "Country":
                continue
            self.geos.add(f"geoTargetConstants/{g['id']}", g["name"], g.get("countryCode"))

    def campaigns(self) -> list[CampaignInfo]:
        self.ensure_geos()
        rows = self.search(
            "SELECT campaign.id, campaign.name, campaign.advertising_channel_type, "
            "campaign.start_date, campaign.geo_target_type_setting.positive_geo_target_type, "
            "campaign.campaign_budget, campaign.bidding_strategy, campaign.bidding_strategy_type "
            "FROM campaign"
        )
        budgets = {
            b["campaignBudget"]["resourceName"]: b["campaignBudget"]
            for b in self.search(
                "SELECT campaign_budget.resource_name, campaign_budget.amount_micros, "
                "campaign_budget.explicitly_shared FROM campaign_budget"
            )
        }
        excluded: dict[str, set[str]] = {}
        for r in self.search(
            "SELECT campaign.id, campaign_criterion.negative, "
            "campaign_criterion.location.geo_target_constant FROM campaign_criterion "
            "WHERE campaign_criterion.type = 'LOCATION'"
        ):
            cc = r["campaignCriterion"]
            if cc.get("negative"):
                g = self.geos.geo(cc.get("location", {}).get("geoTargetConstant"))
                if g is not None:
                    excluded.setdefault(str(r["campaign"]["id"]), set()).add(g)
        out = []
        for r in rows:
            c = r["campaign"]
            kind = c.get("advertisingChannelType", "")
            budget = budgets.get(c.get("campaignBudget", ""), {})
            out.append(
                CampaignInfo(
                    id=str(c["id"]),
                    name=c.get("name", ""),
                    channel=self.channel_of(c.get("name", "")),
                    automated=kind in AUTOMATED_GOOGLE,
                    type_label=kind,
                    created_on=_day(c.get("startDate")),
                    excluded=excluded.get(str(c["id"]), set()),
                    presence=(c.get("geoTargetTypeSetting") or {}).get("positiveGeoTargetType"),
                    budget_id=c.get("campaignBudget"),
                    budget_shared=bool(budget.get("explicitlyShared")),
                    bid_strategy_id=c.get("biddingStrategy"),
                    settings={
                        "daily_budget": int(budget["amountMicros"]) / 1e6
                        if budget.get("amountMicros")
                        else None,
                        "bid_strategy": c.get("biddingStrategyType"),
                    },
                )
            )
        return out

    def delivery(self, since: date, until: date) -> list[DeliveryRow]:
        self.ensure_geos()
        rows = self.search(
            "SELECT campaign.id, segments.date, segments.geo_target_region, "
            "metrics.cost_micros, metrics.impressions FROM user_location_view "
            f"WHERE segments.date BETWEEN '{since.isoformat()}' AND '{until.isoformat()}'"
        )
        return [
            DeliveryRow(
                day=date.fromisoformat(r["segments"]["date"]),
                campaign_id=str(r["campaign"]["id"]),
                geo=self.geos.geo(r["segments"].get("geoTargetRegion")),
                spend=int(r["metrics"].get("costMicros", 0)) / 1e6,
                impressions=float(r["metrics"].get("impressions", 0)),
            )
            for r in rows
        ]

    def experiments(self) -> list[PlatformTest]:
        exps = self.search(
            "SELECT experiment.resource_name, experiment.name, experiment.type, "
            "experiment.status, experiment.start_date, experiment.end_date FROM experiment"
        )
        arms: dict[str, list[str]] = {}
        for a in self.search(
            "SELECT experiment_arm.experiment, experiment_arm.campaigns FROM experiment_arm"
        ):
            arm = a["experimentArm"]
            arms.setdefault(arm["experiment"], []).extend(
                c.split("/")[-1] for c in arm.get("campaigns", [])
            )
        return [
            PlatformTest(
                id=e["experiment"]["resourceName"],
                name=e["experiment"].get("name", ""),
                kind=e["experiment"].get("type", "EXPERIMENT"),
                start=_day(e["experiment"].get("startDate")),
                end=_day(e["experiment"].get("endDate")),
                campaigns=arms.get(e["experiment"]["resourceName"], []),
            )
            for e in exps
            if e["experiment"].get("status") not in ("REMOVED", "HALTED", "PROMOTED")
        ]


# --- TikTok ----------------------------------------------------------------------------

TIKTOK_API = "/open_api/v1.3"


def _tiktok_classify(status: int, body: Any) -> str:
    code = body.get("code") if isinstance(body, dict) else None
    if code == 0:
        return "ok"
    if code in (40100, 50000, 60001) or status >= 500:
        return "retry"
    if code in (40102, 40104, 40105):
        return "auth"
    return "fail"


class TikTokClient(PlatformClient):
    platform = "tiktok"
    read_scope = "reporting"
    write_scopes = frozenset({"ad_management"})

    def _get(self, path: str, **params: Any) -> Any:
        return self.http.request(
            "GET",
            f"{TIKTOK_API}{path}",
            classify=_tiktok_classify,
            params=params,
            headers={"Access-Token": self.token.get_secret_value()},
        )["data"]

    def _pages(self, path: str, key: str = "list", **params: Any) -> list[dict[str, Any]]:
        out, page = [], 1
        while True:
            data = self._get(path, page=str(page), page_size="1000", **params)
            out.extend(data.get(key, []))
            info = data.get("page_info") or {}
            if page >= int(info.get("total_page", 1)):
                return out
            page += 1

    def scopes(self) -> list[str]:
        scope = self._get("/tt_user/token_info/get/").get("scope", [])
        return scope.split(",") if isinstance(scope, str) else list(scope)

    @property
    def advertiser(self) -> str:
        if self.conn.account_id:
            return self.conn.account_id
        advs = self._get("/oauth2/advertiser/get/").get("list", [])
        if len(advs) != 1:
            raise GuardError(
                "E_GUARD_ACCOUNT",
                f"The TikTok token reaches {len(advs)} advertisers.",
                hint="Set `account_id` for tiktok in [guard.platforms.tiktok].",
            )
        self.conn.account_id = str(advs[0]["advertiser_id"])
        return self.conn.account_id

    def account(self) -> Account:
        info = self._get("/advertiser/info/", advertiser_ids=json.dumps([self.advertiser]))
        a = (info.get("list") or [{}])[0]
        return Account(self.advertiser, a.get("currency"), a.get("timezone"))

    def load_geos(self) -> None:
        for r in self._get("/tool/region/", advertiser_id=self.advertiser).get("region_info", []):
            country = (r.get("region_code") or "").split("-")[0] or None
            self.geos.add(r["location_id"], r["name"], country)

    def campaigns(self) -> list[CampaignInfo]:
        self.ensure_geos()
        camps = self._pages("/campaign/get/", advertiser_id=self.advertiser)
        excluded: dict[str, set[str]] = {}
        anywhere: dict[str, set[str]] = {}
        for a in self._pages("/adgroup/get/", advertiser_id=self.advertiser):
            geos = {g for k in a.get("excluded_location_ids") or [] if (g := self.geos.geo(k))}
            # a region is excluded from a campaign only if every ad group excludes it
            prev = excluded.get(str(a["campaign_id"]))
            excluded[str(a["campaign_id"])] = geos if prev is None else prev & geos
            anywhere.setdefault(str(a["campaign_id"]), set()).update(geos)
        return [
            CampaignInfo(
                id=str(c["campaign_id"]),
                name=c.get("campaign_name", ""),
                channel=self.channel_of(c.get("campaign_name", "")),
                automated=bool(c.get("is_smart_performance_campaign")),
                type_label="SMART_PLUS" if c.get("is_smart_performance_campaign") else "REGULAR",
                created_on=_day(c.get("create_time")),
                excluded=excluded.get(str(c["campaign_id"]), set()),
                excluded_any=anywhere.get(str(c["campaign_id"]), set()),
                settings={"daily_budget": c.get("budget"), "bid_strategy": c.get("bid_type")},
            )
            for c in camps
        ]

    def delivery(self, since: date, until: date) -> list[DeliveryRow]:
        self.ensure_geos()
        out: list[DeliveryRow] = []
        start = since
        while start <= until:
            end = min(until, start + timedelta(days=29))
            for r in self._pages(
                "/report/integrated/get/",
                advertiser_id=self.advertiser,
                report_type="AUDIENCE",
                data_level="AUCTION_CAMPAIGN",
                dimensions=json.dumps(["campaign_id", "stat_time_day", "province_id"]),
                metrics=json.dumps(["spend", "impressions"]),
                start_date=start.isoformat(),
                end_date=end.isoformat(),
            ):
                d, m = r["dimensions"], r["metrics"]
                out.append(
                    DeliveryRow(
                        day=date.fromisoformat(d["stat_time_day"][:10]),
                        campaign_id=str(d["campaign_id"]),
                        geo=self.geos.geo(d.get("province_id")),
                        spend=float(m.get("spend", 0)),
                        impressions=float(m.get("impressions", 0)),
                    )
                )
            start = end + timedelta(days=1)
        return out


def _day(v: Any) -> date | None:
    if not v:
        return None
    s = str(v)
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).date()
        except ValueError:
            return None


CLIENTS: dict[str, type[PlatformClient]] = {
    "meta": MetaClient,
    "google": GoogleClient,
    "tiktok": TikTokClient,
}


def client_for(
    platform: str, conn: PlatformConnection, geo_names: dict[str, dict[str, Any]]
) -> PlatformClient:
    cls = CLIENTS.get(platform)
    if cls is None:
        raise GuardError(
            "E_GUARD_PLATFORM_UNKNOWN",
            f"No guard client for {platform!r}.",
            hint=f"Configure one of {', '.join(PLATFORMS)}.",
        )
    return cls(conn, geo_names)
