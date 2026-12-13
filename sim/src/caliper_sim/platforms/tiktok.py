"""Simulated TikTok API for Business (v1.3).

Built from the TikTok Business API docs and the public SDK reference. Paths
relative to the mount prefix:

- `POST /open_api/v1.3/oauth2/access_token/`, `POST /open_api/v1.3/oauth2/refresh_token/`
- `GET  /open_api/v1.3/oauth2/advertiser/get/`, `GET /open_api/v1.3/advertiser/info/`
- `GET  /open_api/v1.3/campaign/get/`, `GET /open_api/v1.3/adgroup/get/`
- `POST /open_api/v1.3/adgroup/update/` — `excluded_location_ids` geo exclusions
- `GET  /open_api/v1.3/report/integrated/get/` — `report_type` BASIC or AUDIENCE,
  `dimensions` (`stat_time_day`, `campaign_id`, `adgroup_id`, `province_id`),
  `page` / `page_size` (max 1000), 30-day cap when `stat_time_day` is used
- `GET  /open_api/v1.3/tool/region/` — location IDs for the crosswalk

Responses always use the `{"code", "message", "request_id", "data"}` envelope;
errors come back as HTTP 200 with a non-zero `code` (40001 permission, 40002
bad parameter, 40100 rate limit, 40102 expired token, 40104 empty token,
40105 invalid or revoked token, 50000 system error), as TikTok does.
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from caliper_sim.chaos import int_hash
from caliper_sim.delivery import NATIONAL_ROW, Campaign
from caliper_sim.platforms.base import Denial, PlatformCore, Refusal
from caliper_sim.platforms.common import form_or_json

API = "/open_api/v1.3"
MAX_PAGE_SIZE = 1000
MAX_DAILY_SPAN_DAYS = 30
UNKNOWN_PROVINCE = "-"
COUNTRY_LOCATION_IDS = {"US": "6252001", "AU": "2077456", "GB": "2635167", "CA": "6251999"}
DATA_LEVELS = {
    "AUCTION_ADVERTISER": None,
    "AUCTION_CAMPAIGN": "campaign_id",
    "AUCTION_ADGROUP": "adgroup_id",
    "AUCTION_AD": "ad_id",
}
DIMENSIONS = {"stat_time_day", "advertiser_id", "campaign_id", "adgroup_id", "ad_id", "province_id"}
METRICS = {"spend", "impressions", "clicks", "ctr", "cpm", "cpc", "currency"}


class TikTokError(Exception):
    def __init__(self, code: int, message: str, http: int = 200) -> None:
        self.code, self.message, self.http = code, message, http


class TikTokCore(PlatformCore):
    platform = "tiktok"
    read_scope = "reporting"
    write_scope = "ad_management"

    def make_account_id(self) -> str:
        return str(7 * 10**18 + int_hash(self.env.config.world_id, "tiktok", "adv", mod=10**17))

    @staticmethod
    def adgroup_id(c: Campaign) -> str:
        return str(int(c.id) * 10 + 1)

    @staticmethod
    def ad_id(c: Campaign) -> str:
        return str(int(c.id) * 10 + 2)

    def by_adgroup(self, adgroup_id: str) -> Campaign | None:
        return next((c for c in self.visible_campaigns() if self.adgroup_id(c) == adgroup_id), None)

    def country_ids(self) -> list[str]:
        return sorted(
            {
                COUNTRY_LOCATION_IDS.get(g.country_code, g.country_code)
                for g in self.env.crosswalk.geos
            }
        )


def ok(core: TikTokCore, data: Any) -> dict[str, Any]:
    return {"code": 0, "message": "OK", "request_id": core.request_id(), "data": data}


def create_app(core: TikTokCore) -> FastAPI:
    app = FastAPI(title="Simulated TikTok API for Business", docs_url=None, redoc_url=None)

    @app.exception_handler(TikTokError)
    async def _err(_: Request, exc: TikTokError) -> JSONResponse:
        return JSONResponse(
            {"code": exc.code, "message": exc.message, "request_id": core.request_id(), "data": {}},
            status_code=exc.http,
        )

    def refusal_error(r: Refusal) -> TikTokError:
        match r.denial:
            case Denial.TOKEN_MISSING:
                return TikTokError(40104, "Access token is empty.")
            case Denial.TOKEN_INVALID | Denial.TOKEN_REVOKED:
                return TikTokError(40105, "Access token is incorrect or has been revoked.")
            case Denial.TOKEN_EXPIRED:
                return TikTokError(40102, "Access token has expired. Please refresh it.")
            case Denial.PERMISSION:
                return TikTokError(
                    40001,
                    f"No permission to operate this resource: the app lacks the {r.permission} scope.",
                )
            case Denial.RATE_LIMIT:
                return TikTokError(
                    40100, "Too many requests. Requests are being throttled; please retry later."
                )
            case _:
                if r.status == 503:
                    return TikTokError(60001, "Service is under maintenance. Please retry later.")
                return TikTokError(50000, "System error. Please retry later.")

    def auth(request: Request, *, write: bool = False, report: bool = False) -> None:
        _, refusal = core.guard(
            request.headers.get("access-token"),
            scope=core.write_scope if write else core.read_scope,
            is_report=report,
        )
        if refusal is not None:
            raise refusal_error(refusal)

    def check_advertiser(adv: str | None) -> None:
        if adv != core.account.id:
            raise TikTokError(40001, f"No permission to access advertiser {adv}.")

    def json_param(q: Any, name: str, default: Any) -> Any:
        raw = q.get(name)
        if raw is None:
            return default
        try:
            return json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            raise TikTokError(40002, f"{name}: Not a valid JSON.") from None

    def paging(q: Any, default_size: int = 10) -> tuple[int, int]:
        try:
            page, size = int(q.get("page", 1)), int(q.get("page_size", default_size))
        except ValueError:
            raise TikTokError(40002, "page/page_size: Not a valid integer.") from None
        if page < 1:
            raise TikTokError(40002, "page: Must be greater than or equal to 1.")
        if not 1 <= size <= MAX_PAGE_SIZE:
            raise TikTokError(40002, f"page_size: Must be between 1 and {MAX_PAGE_SIZE}.")
        return page, size

    def paged(items: list[Any], page: int, size: int) -> dict[str, Any]:
        total = len(items)
        return {
            "list": items[(page - 1) * size : page * size],
            "page_info": {
                "page": page,
                "page_size": size,
                "total_number": total,
                "total_page": math.ceil(total / size) if total else 0,
            },
        }

    # OAuth -------------------------------------------------------------------
    @app.post(f"{API}/oauth2/access_token/")
    async def access_token(request: Request) -> dict[str, Any]:
        body = await form_or_json(request)
        if not core.tokens.check_client(body.get("app_id"), body.get("secret")):
            raise TikTokError(40001, "app_id or secret is invalid.")
        tok = core.tokens.exchange_code(str(body.get("auth_code", "")))
        if tok is None:
            raise TikTokError(40002, "auth_code is invalid or has expired.")
        return ok(
            core,
            {
                "access_token": tok.access_token,
                "refresh_token": tok.refresh_token,
                "access_token_expire_in": int(tok.expires_at - core.tokens.now()),
                "advertiser_ids": [core.account.id],
                "scope": sorted(tok.scopes),
            },
        )

    @app.post(f"{API}/oauth2/refresh_token/")
    async def refresh_token(request: Request) -> dict[str, Any]:
        body = await form_or_json(request)
        if not core.tokens.check_client(body.get("app_id"), body.get("secret")):
            raise TikTokError(40001, "app_id or secret is invalid.")
        tok = core.tokens.refresh(str(body.get("refresh_token", "")))
        if tok is None:
            raise TikTokError(40105, "Refresh token is incorrect or has been revoked.")
        return ok(
            core,
            {
                "access_token": tok.access_token,
                "refresh_token": tok.refresh_token,
                "access_token_expire_in": int(tok.expires_at - core.tokens.now()),
            },
        )

    @app.get(f"{API}/tt_user/token_info/get/")
    def token_info(request: Request) -> dict[str, Any]:
        """The scopes a token was granted; any valid token may ask."""
        tok, problem = core.tokens.lookup(request.headers.get("access-token"))
        if problem is not None or tok is None:
            raise TikTokError(40105, "Access token is incorrect or has been revoked.")
        return ok(core, {"scope": sorted(tok.scopes), "app_id": core.tokens.client_id})

    # Structure ---------------------------------------------------------------
    @app.get(f"{API}/oauth2/advertiser/get/")
    def advertisers(request: Request) -> dict[str, Any]:
        auth(request)
        return ok(
            core,
            {"list": [{"advertiser_id": core.account.id, "advertiser_name": core.account.name}]},
        )

    @app.get(f"{API}/advertiser/info/")
    def advertiser_info(request: Request) -> dict[str, Any]:
        auth(request)
        ids = json_param(request.query_params, "advertiser_ids", [])
        out = []
        for adv in ids:
            check_advertiser(str(adv))
            out.append(
                {
                    "advertiser_id": core.account.id,
                    "name": core.account.name,
                    "currency": core.account.currency,
                    "timezone": core.account.timezone,
                    "display_timezone": core.account.timezone,
                    "status": "STATUS_ENABLE",
                    "country": core.env.crosswalk.geos[0].country_code,
                }
            )
        return ok(core, {"list": out})

    def campaign_obj(c: Campaign) -> dict[str, Any]:
        return {
            "advertiser_id": core.account.id,
            "campaign_id": c.id,
            "campaign_name": c.name,
            "campaign_type": "REGULAR_CAMPAIGN",
            "objective_type": "WEB_CONVERSIONS",
            "operation_status": "ENABLE",
            "secondary_status": "CAMPAIGN_STATUS_ENABLE",
            "is_smart_performance_campaign": c.automated,
            "budget_mode": "BUDGET_MODE_DAY",
            "budget": core.settings(c)["daily_budget"],
            "bid_type": str(core.settings(c)["bid_strategy"]),
            "create_time": f"{c.created_on.isoformat()} 00:00:00",
        }

    def adgroup_obj(c: Campaign) -> dict[str, Any]:
        return {
            "advertiser_id": core.account.id,
            "campaign_id": c.id,
            "adgroup_id": core.adgroup_id(c),
            "adgroup_name": f"{c.name} | Ad group",
            "operation_status": "ENABLE",
            "location_ids": core.country_ids(),
            "excluded_location_ids": [
                core.env.crosswalk.by_geo[g].tiktok_location_id for g in core.excluded_geos(c.id)
            ],
            "create_time": f"{c.created_on.isoformat()} 00:00:00",
        }

    @app.get(f"{API}/campaign/get/")
    def campaigns(request: Request) -> dict[str, Any]:
        auth(request)
        q = request.query_params
        check_advertiser(q.get("advertiser_id"))
        page, size = paging(q, 10)
        flt = json_param(q, "filtering", {}) or {}
        ids = set(map(str, flt.get("campaign_ids", []))) or None
        items = [campaign_obj(c) for c in core.visible_campaigns() if ids is None or c.id in ids]
        return ok(core, paged(items, page, size))

    @app.get(f"{API}/adgroup/get/")
    def adgroups(request: Request) -> dict[str, Any]:
        auth(request)
        q = request.query_params
        check_advertiser(q.get("advertiser_id"))
        page, size = paging(q, 10)
        flt = json_param(q, "filtering", {}) or {}
        cids = set(map(str, flt.get("campaign_ids", []))) or None
        aids = set(map(str, flt.get("adgroup_ids", []))) or None
        items = [
            adgroup_obj(c)
            for c in core.visible_campaigns()
            if (cids is None or c.id in cids) and (aids is None or core.adgroup_id(c) in aids)
        ]
        return ok(core, paged(items, page, size))

    @app.post(f"{API}/adgroup/update/")
    async def adgroup_update(request: Request) -> dict[str, Any]:
        auth(request, write=True)
        body = await form_or_json(request)
        check_advertiser(str(body.get("advertiser_id")))
        c = core.by_adgroup(str(body.get("adgroup_id")))
        if c is None:
            raise TikTokError(
                40002, f"adgroup_id: Ad group {body.get('adgroup_id')} does not exist."
            )
        if "excluded_location_ids" in body:
            raw = body["excluded_location_ids"]
            ids = json.loads(raw) if isinstance(raw, str) else raw
            geos = set()
            for lid in ids or []:
                pg = core.env.crosswalk.lookup("tiktok_location_id", str(lid))
                if pg is None:
                    raise TikTokError(40002, f"excluded_location_ids: Invalid location ID {lid}.")
                geos.add(pg.geo_id)
            core.set_exclusions(c.id, geos)
        return ok(core, {"adgroup_id": core.adgroup_id(c), **adgroup_obj(c)})

    @app.get(f"{API}/tool/region/")
    def regions(request: Request) -> dict[str, Any]:
        auth(request)
        check_advertiser(request.query_params.get("advertiser_id"))
        info = [
            {
                "location_id": g.tiktok_location_id,
                "name": g.name,
                "region_level": "PROVINCE",
                "parent_id": COUNTRY_LOCATION_IDS.get(g.country_code, g.country_code),
                "region_code": f"{g.country_code}-{g.region_code}",
                "area_type": "ADMIN",
            }
            for g in core.env.crosswalk.geos
        ]
        return ok(core, {"region_info": info})

    # Reporting ---------------------------------------------------------------
    @app.get(f"{API}/report/integrated/get/")
    def report(request: Request) -> dict[str, Any]:
        auth(request, report=True)
        q = request.query_params
        check_advertiser(q.get("advertiser_id"))
        rtype = q.get("report_type")
        if rtype not in ("BASIC", "AUDIENCE"):
            raise TikTokError(40002, "report_type: Must be one of BASIC, AUDIENCE.")
        level = q.get("data_level", "AUCTION_ADVERTISER")
        if level not in DATA_LEVELS:
            raise TikTokError(40002, f"data_level: Must be one of {', '.join(DATA_LEVELS)}.")
        dims = json_param(q, "dimensions", None)
        metrics = json_param(q, "metrics", ["spend", "impressions", "clicks"])
        if not dims:
            raise TikTokError(40002, "dimensions: Missing data for required field.")
        bad = [d for d in dims if d not in DIMENSIONS] + [m for m in metrics if m not in METRICS]
        if bad:
            raise TikTokError(40002, f"Invalid dimension or metric: {bad[0]}.")
        id_dim = DATA_LEVELS[level]
        if id_dim is None:
            id_dim = "advertiser_id"
        if id_dim not in dims:
            raise TikTokError(40002, f"dimensions: {id_dim} is required for data_level {level}.")
        page, size = paging(q, 10)
        try:
            start, end = date.fromisoformat(q["start_date"]), date.fromisoformat(q["end_date"])
        except (KeyError, ValueError):
            raise TikTokError(
                40002, "start_date/end_date: Missing or not in YYYY-MM-DD format."
            ) from None
        if end < start:
            raise TikTokError(40002, "end_date must be later than or equal to start_date.")
        if "stat_time_day" in dims and (end - start).days + 1 > MAX_DAILY_SPAN_DAYS:
            raise TikTokError(
                40002,
                f"The time span between start_date and end_date cannot exceed "
                f"{MAX_DAILY_SPAN_DAYS} days when stat_time_day is used.",
            )
        rows = rows_for(dims, metrics, start, end)
        return ok(core, paged(rows, page, size))

    def rows_for(
        dims: list[str], metrics: list[str], start: date, end: date
    ) -> list[dict[str, Any]]:
        d = core.delivery()
        s0 = core.env.config.start_date
        sel = d.select((d.day >= (start - s0).days) & (d.day <= (end - s0).days))
        geo_ids = core.env.cube().geo_ids
        home = core.env.crosswalk.home_country
        national_location = COUNTRY_LOCATION_IDS.get(home, home)  # country-level row
        groups: dict[tuple, list[int]] = {}
        for i in range(len(sel)):
            c = core.campaigns[int(sel.campaign[i])]
            g = int(sel.geo[i])
            vals = {
                "stat_time_day": f"{(s0 + timedelta(days=int(sel.day[i]))).isoformat()} 00:00:00",
                "advertiser_id": core.account.id,
                "campaign_id": c.id,
                "adgroup_id": core.adgroup_id(c),
                "ad_id": core.ad_id(c),
                "province_id": (
                    core.env.crosswalk.by_geo[geo_ids[g]].tiktok_location_id
                    if g >= 0
                    else national_location
                    if g == NATIONAL_ROW
                    else UNKNOWN_PROVINCE
                ),
            }
            k = tuple(vals[x] for x in dims)
            acc = groups.setdefault(k, [0, 0, 0])
            acc[0] += int(sel.spend_cents[i])
            acc[1] += int(sel.impressions[i])
            acc[2] += int(sel.clicks[i])
        out = []
        for k in sorted(groups):
            cents, imps, clicks = groups[k]
            mv = {
                "spend": f"{cents / 100:.2f}",
                "impressions": str(imps),
                "clicks": str(clicks),
                "ctr": f"{clicks / imps * 100:.2f}" if imps else "0.00",
                "cpm": f"{cents / 100 / imps * 1000:.2f}" if imps else "0.00",
                "cpc": f"{cents / 100 / clicks:.2f}" if clicks else "0.00",
                "currency": core.account.currency,
            }
            out.append(
                {
                    "dimensions": dict(zip(dims, k, strict=True)),
                    "metrics": {m: mv[m] for m in metrics},
                }
            )
        return out

    return app
