"""Simulated Meta Marketing API (Graph API shape).

Built from the Marketing API docs (Insights, async report runs, ad sets,
targeting search, ad studies, error handling and rate limiting). Paths are
relative to the mount prefix and versioned like the real API (`/v25.0/...`):

- `GET  /{v}/me/adaccounts`, `GET /{v}/me/businesses`
- `GET  /{v}/act_{id}` and `/campaigns`, `/adsets`, `/ads`, `/insights`
- `POST /{v}/act_{id}/insights` → `{"report_run_id"}`; `GET /{v}/{run_id}` for
  `async_status` / `async_percent_completion`; `GET /{v}/{run_id}/insights`
- `GET  /{v}/{adset_id}`; `POST /{v}/{adset_id}` with `targeting` (JSON) to set
  `excluded_geo_locations` (regions, geo_markets, comscore_markets)
- `GET  /{v}/search?type=adgeolocation&location_types=["region"]`
- `GET  /{v}/{business_id}/ad_studies`, `GET /{v}/{study_id}` (conversion lift)
- `GET  /{v}/oauth/access_token` (code exchange, fb_exchange_token, refresh)

Insights rows are strings, as on Meta (`"spend": "12.34"`). Errors use
`{"error": {"message", "type", "code", "error_subcode", "fbtrace_id"}}`.
"""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from caliper.contracts import Intervention
from caliper_sim.chaos import int_hash, unit_hash
from caliper_sim.delivery import NATIONAL_ROW, Campaign
from caliper_sim.platforms.base import Denial, PlatformCore, Refusal
from caliper_sim.platforms.common import (
    bearer,
    decode_cursor,
    encode_cursor,
    fingerprint,
    form_or_json,
)
from caliper_sim.worlds import NATIONAL_GEO_ID, simulate

VERSION_RE = re.compile(r"^v\d+\.\d+$")
DEFAULT_LIMIT = 25
MAX_LIMIT = 500
RESTATEMENT_WINDOW_DAYS = 28
INSIGHT_FIELDS = {
    "account_id",
    "account_name",
    "account_currency",
    "campaign_id",
    "campaign_name",
    "adset_id",
    "adset_name",
    "ad_id",
    "ad_name",
    "objective",
    "spend",
    "impressions",
    "clicks",
    "cpm",
    "ctr",
    "date_start",
    "date_stop",
}
BREAKDOWNS = {"region", "dma", "comscore_market", "country"}
LEVELS = ("account", "campaign", "adset", "ad")


class MetaError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        code: int,
        subcode: int | None = None,
        type_: str = "OAuthException",
        transient: bool = False,
        headers: dict[str, str] | None = None,
        user_msg: str | None = None,
    ) -> None:
        self.status, self.message, self.code, self.subcode = status, message, code, subcode
        self.type, self.transient, self.headers, self.user_msg = type_, transient, headers, user_msg

    def response(self) -> JSONResponse:
        err: dict[str, Any] = {"message": self.message, "type": self.type, "code": self.code}
        if self.subcode is not None:
            err["error_subcode"] = self.subcode
        if self.transient:
            err["is_transient"] = True
        if self.user_msg:
            err["error_user_title"] = "Invalid parameter"
            err["error_user_msg"] = self.user_msg
        err["fbtrace_id"] = secrets.token_urlsafe(8)
        return JSONResponse({"error": err}, status_code=self.status, headers=self.headers)


def param_error(message: str, user_msg: str | None = None) -> MetaError:
    return MetaError(400, f"(#100) {message}", 100, user_msg=user_msg)


@dataclass
class ReportRun:
    id: str
    account_id: str
    params: dict[str, str]
    rows: list[dict[str, Any]]
    date_start: str
    date_stop: str
    polls: int = 0
    failed: bool = False
    created: datetime = field(default_factory=datetime.now)


@dataclass
class LiftStudy:
    id: str
    name: str
    channel_id: str
    start: date
    end: date  # inclusive
    holdout_pct: float = 10.0
    kind: str = "LIFT"  # or SPLIT_TEST (chaos.experiments): no lift results


class MetaCore(PlatformCore):
    platform = "meta"
    read_scope = "ads_read"
    write_scope = "ads_management"
    sync_row_limit = 5000  # bigger sync insights requests must go async

    def __init__(self, env, chaos=None) -> None:  # noqa: ANN001
        super().__init__(env, chaos)
        self.business_id = str(
            10**14 + int_hash(env.config.world_id, "meta", "business", mod=10**14)
        )
        self.runs: dict[str, ReportRun] = {}
        self.studies: list[LiftStudy] = []
        self._lift_truth: dict[tuple, float] = {}
        cfg = env.config
        meta_channels = [c for c in cfg.channels if c.platform == "meta"]
        if meta_channels and cfg.n_days >= 60:
            # one study, on the account's biggest Meta channel
            ch = max(meta_channels, key=lambda c: c.mean_daily_spend)
            end = cfg.start_date + timedelta(days=cfg.n_days - 15)
            self.add_lift_study(end - timedelta(days=27), end, channel_id=ch.channel_id)
        for e in self.chaos.experiments:
            if e.channel_id in self.channel_ids:
                s = self.add_lift_study(e.start, e.end, e.channel_id, e.name or "Split test")
                s.kind = "SPLIT_TEST"
        self._agg_cache: dict[tuple, list[dict[str, Any]]] = {}

    # ids -----------------------------------------------------------------
    @property
    def act(self) -> str:
        return f"act_{self.account.id}"

    @staticmethod
    def adset_id(c: Campaign) -> str:
        return str(int(c.id) * 10 + 1)

    @staticmethod
    def ad_id(c: Campaign) -> str:
        return str(int(c.id) * 10 + 2)

    def by_adset(self, adset_id: str) -> Campaign | None:
        for c in self.visible_campaigns():
            if self.adset_id(c) == adset_id:
                return c
        return None

    def add_lift_study(
        self, start: date, end: date, channel_id: str, name: str | None = None
    ) -> LiftStudy:
        """A conversion lift study on one Meta channel (all its campaigns)."""
        if channel_id not in self.channel_ids:
            raise ValueError(
                f"{channel_id!r} is not a Meta channel in this world; choose from "
                f"{sorted(self.channel_ids)}"
            )
        # the default study's id is unchanged; a named one (a split test) adds its name
        parts = (start, end) if name is None else (start, end, channel_id, name)
        sid = str(10**15 + int_hash(self.env.config.world_id, "study", *parts, mod=10**15))
        s = LiftStudy(sid, name or f"Conversion lift {start:%b %Y}", channel_id, start, end)
        self.studies.append(s)
        return s

    # geo labels ------------------------------------------------------------
    def geo_label(self, breakdown: str, geo: int) -> str:
        if geo == NATIONAL_ROW:  # a national campaign: a country-level row
            return self.env.crosswalk.home_country if breakdown == "country" else "Unknown"
        if geo < 0:
            return "Unknown"
        g = self.env.crosswalk.by_geo[self.env.cube().geo_ids[geo]]
        return {
            "region": g.name,
            "dma": g.meta_dma_name,
            "comscore_market": g.meta_comscore_name,
            "country": g.country_code,
        }[breakdown]

    def geo_from_key(self, kind: str, key: str) -> str | None:
        attr = {
            "regions": "meta_region_key",
            "geo_markets": "meta_dma_key",
            "comscore_markets": "meta_comscore_key",
        }[kind]
        if kind == "geo_markets":
            key = key.removeprefix("DMA:")
        g = self.env.crosswalk.lookup(attr, key)
        return g.geo_id if g else None

    def excluded_locations(self, c: Campaign) -> dict[str, list[dict[str, str]]]:
        out: dict[str, list[dict[str, str]]] = {}
        for gid in self.excluded_geos(c.id):
            g = self.env.crosswalk.by_geo[gid]
            out.setdefault("regions", []).append(
                {"key": g.meta_region_key, "name": g.name, "country": g.country_code}
            )
        return out

    def targeting(self, c: Campaign) -> dict[str, Any]:
        countries = sorted({g.country_code for g in self.env.crosswalk.geos})
        t: dict[str, Any] = {
            "geo_locations": {"countries": countries, "location_types": ["home", "recent"]},
            "age_min": 18,
            "age_max": 65,
        }
        if c.automated:
            t["targeting_automation"] = {"advantage_audience": 1}
        excl = self.excluded_locations(c)
        if excl:
            t["excluded_geo_locations"] = excl
        return t

    # insights ------------------------------------------------------------
    def date_range(self, params: dict[str, str]) -> tuple[date, date]:
        today = self.env.clock.today
        if tr := params.get("time_range"):
            try:
                obj = json.loads(tr)
                return date.fromisoformat(obj["since"]), date.fromisoformat(obj["until"])
            except (ValueError, KeyError, TypeError):
                raise param_error("Param time_range is not a valid JSON object") from None
        preset = params.get("date_preset", "last_30d")
        if preset == "today":
            return today, today
        if preset == "yesterday":
            return today - timedelta(days=1), today - timedelta(days=1)
        if preset == "maximum":
            return today - timedelta(days=37 * 30), today - timedelta(days=1)
        m = re.fullmatch(r"last_(\d+)d", preset)
        if m:
            n = int(m.group(1))
            return today - timedelta(days=n), today - timedelta(days=1)
        raise param_error(f"date_preset must be one of the following values: {preset}")

    def insights(
        self, node_level: str, params: dict[str, str], campaign_ids: frozenset[str] | None = None
    ) -> list[dict[str, Any]]:
        """Insights rows for a node. `campaign_ids` restricts delivery to the node's
        campaigns before aggregation (None: the whole account)."""
        level = params.get("level", node_level)
        if level not in LEVELS:
            raise param_error(f"Param level must be one of {{{', '.join(LEVELS)}}}")
        fields = [f for f in params.get("fields", "spend,impressions").split(",") if f]
        bad = [f for f in fields if f not in INSIGHT_FIELDS]
        if bad:
            raise param_error(
                f"{bad[0]} is not valid for fields param. please check "
                "https://developers.facebook.com/docs/marketing-api/reference/ads-insights/ "
                "for all valid values"
            )
        breakdowns = [b for b in params.get("breakdowns", "").split(",") if b]
        bad = [b for b in breakdowns if b not in BREAKDOWNS]
        if bad or len(breakdowns) > 1:
            raise param_error(
                f"Current combination of data breakdown columns ({','.join(breakdowns)}) is invalid"
            )
        since, until = self.date_range(params)
        if until < since:
            raise param_error("Param time_range has since later than until")
        inc = params.get("time_increment", "all_days")
        if inc not in ("1", "all_days"):
            raise param_error("Param time_increment must be 1 or all_days in this simulator")
        bd = breakdowns[0] if breakdowns else None
        switch = self.chaos.dma_comscore_switch
        if bd == "dma" and switch is not None and until >= switch:
            raise param_error(
                "breakdowns=dma is no longer supported from "
                f"{switch.isoformat()}. Use breakdowns=comscore_market instead."
            )
        key = (self.delivery_key(), level, tuple(fields), bd, since, until, inc, campaign_ids)
        if key not in self._agg_cache:
            self._agg_cache = {
                key: self._aggregate(level, fields, bd, since, until, inc, campaign_ids)
            }
        return self._agg_cache[key]

    def delivery_key(self) -> tuple:
        return (
            self.env.backend.version,
            tuple((s.campaign_id, s.geo_id, s.start_day, s.end_day) for s in self.spans),
            self.env.clock.today,
        )

    def _aggregate(
        self,
        level: str,
        fields: list[str],
        bd: str | None,
        since: date,
        until: date,
        inc: str,
        campaign_ids: frozenset[str] | None = None,
    ) -> list[dict[str, Any]]:
        d = self.delivery()
        start = self.env.config.start_date
        lo, hi = (since - start).days, (until - start).days
        mask = (d.day >= lo) & (d.day <= hi)
        switch = self.chaos.dma_comscore_switch
        if bd == "comscore_market" and switch is not None:
            mask &= d.day >= (switch - start).days
        if campaign_ids is not None:
            idx = [i for i, c in enumerate(self.campaigns) if c.id in campaign_ids]
            mask &= np.isin(d.campaign, idx)
        sel = d.select(mask)
        groups: dict[tuple, np.ndarray] = {}
        for i in range(len(sel)):
            day = int(sel.day[i])
            bucket = day if inc == "1" else -1
            camp = self.campaigns[int(sel.campaign[i])]
            entity = "" if level == "account" else camp.id
            geo = self.geo_label(bd, int(sel.geo[i])) if bd else ""
            k = (bucket, entity, geo)
            acc = groups.setdefault(k, np.zeros(3, dtype=np.int64))
            acc += (sel.spend_cents[i], sel.impressions[i], sel.clicks[i])
        out = []
        by_id = {c.id: c for c in self.campaigns}
        for (bucket, entity, geo), (cents, imps, clicks) in sorted(groups.items()):
            ds = start + timedelta(days=bucket) if bucket >= 0 else since
            de = ds if bucket >= 0 else until
            c = by_id.get(entity)
            row: dict[str, Any] = {}
            values = {
                "account_id": self.account.id,
                "account_name": self.account.name,
                "account_currency": self.account.currency,
                "spend": f"{cents / 100:.2f}",
                "impressions": str(int(imps)),
                "clicks": str(int(clicks)),
                "cpm": f"{(cents / 100) / imps * 1000:.6f}" if imps else "0",
                "ctr": f"{clicks / imps * 100:.6f}" if imps else "0",
            }
            if c is not None:
                values.update(
                    campaign_id=c.id,
                    campaign_name=c.name,
                    objective="OUTCOME_SALES",
                )
                if level in ("adset", "ad"):
                    values.update(adset_id=self.adset_id(c), adset_name=f"{c.name} | Ad set")
                if level == "ad":
                    values.update(ad_id=self.ad_id(c), ad_name=f"{c.name} | Ad")
            for f in fields:
                if f in values:
                    row[f] = values[f]
            row["date_start"], row["date_stop"] = ds.isoformat(), de.isoformat()
            if bd:
                row[bd] = geo
            out.append(row)
        return out

    def lift_truth(self, s: LiftStudy) -> float:
        """The study's causal effect: KPI in the study window minus the same world
        with the channel's delivery removed in that window only (every geo; same
        config, prehistory and interventions, so common random numbers make the
        difference exactly the treatment's effect). The holdout cell is scaled up
        to the whole population: this is the effect of all the channel's delivery
        in the window on in-window conversions, excluding carryover from before."""
        be = self.env.backend
        key = (be.version, s.id)
        if key not in self._lift_truth:
            cfg = self.env.config
            lo = max(0, (s.start - cfg.start_date).days)
            hi = min(cfg.n_days, (s.end - cfg.start_date).days + 1)
            if lo >= hi:
                return 0.0
            removal = Intervention(
                channel_id=s.channel_id,
                geo_ids=[NATIONAL_GEO_ID],  # every geo
                start_day=lo,
                end_day=hi,
                spend_multiplier=0.0,
                label=f"meta:lift:{s.id}",
            )
            now = be.world
            cf = simulate(cfg, [*be.interventions, removal])

            def window(t: pa.Table) -> float:
                d = pc.days_between(pa.scalar(cfg.start_date, pa.date32()), t["date"])
                m = pc.and_(pc.greater_equal(d, lo), pc.less(d, hi))
                return float(pc.sum(t.filter(m)["true_value"]).as_py() or 0.0)

            self._lift_truth = {key: window(now.kpi) - window(cf.kpi)}
        return self._lift_truth[key]

    def lift_results(self, s: LiftStudy) -> list[dict[str, Any]]:
        if self.env.clock.today <= s.end or s.kind != "LIFT":
            return []
        w = self.env.backend.world
        inc = self.lift_truth(s)
        kpi = sum(r["value"] for r in w.kpi.to_pylist() if s.start <= r["date"] <= s.end)
        z = (unit_hash(self.chaos.seed, "lift", s.id) - 0.5) * 0.1
        est = inc * self.chaos.lift_bias * (1 + z)
        se = abs(est) * 0.18 + 1e-9
        base = max(kpi - inc, 1e-9)
        return [
            {
                "cell_id": f"{s.id}1",
                "metric": "incremental_value",
                "incremental_value": round(est, 2),
                "incremental_value_lower": round(est - 1.645 * se, 2),
                "incremental_value_upper": round(est + 1.645 * se, 2),
                "lift_percent": round(est / base * 100, 4),
                "confidence": 0.9,
                "test_group_value": round(kpi * (1 - s.holdout_pct / 100), 2),
            }
        ]


def _select(obj: dict[str, Any], fields: str | None) -> dict[str, Any]:
    if not fields:
        return {k: obj[k] for k in ("id", "name") if k in obj}
    want = [f.split("{")[0].strip() for f in re.split(r",(?![^{]*})", fields) if f.strip()]
    return {"id": obj["id"], **{f: obj[f] for f in want if f in obj}}


def create_app(core: MetaCore) -> FastAPI:
    app = FastAPI(title="Simulated Meta Marketing API", docs_url=None, redoc_url=None)

    @app.exception_handler(MetaError)
    async def _meta_error(_: Request, exc: MetaError) -> JSONResponse:
        return exc.response()

    def refusal_error(r: Refusal, is_report: bool) -> MetaError:
        now = datetime.now()
        if r.denial == Denial.TOKEN_MISSING:
            return MetaError(400, "An access token is required to request this resource.", 104)
        if r.denial == Denial.TOKEN_INVALID:
            return MetaError(400, "Invalid OAuth access token - Cannot parse access token", 190)
        if r.denial == Denial.TOKEN_EXPIRED:
            return MetaError(
                400,
                f"Error validating access token: Session has expired on {now:%A, %d-%b-%y %H:%M:%S}."
                f" The current time is {now:%A, %d-%b-%y %H:%M:%S}.",
                190,
                463,
            )
        if r.denial == Denial.TOKEN_REVOKED:
            return MetaError(
                400,
                "Error validating access token: The user has not authorized application.",
                190,
                458,
            )
        if r.denial == Denial.PERMISSION:
            return MetaError(
                403,
                f"(#200) Requires {r.permission} permission to manage the object",
                200,
                type_="OAuthException",
            )
        if r.denial == Denial.RATE_LIMIT:
            rl = core.chaos.rate_limit
            wait = rl.retry_after_seconds if rl else 60
            usage = {
                core.account.id: [
                    {
                        "type": "ads_insights" if is_report else "ads_management",
                        "call_count": 100,
                        "total_cputime": 34,
                        "total_time": 41,
                        "estimated_time_to_regain_access": max(1, wait // 60),
                    }
                ]
            }
            headers = {"X-Business-Use-Case-Usage": json.dumps(usage)}
            if is_report:
                return MetaError(
                    400,
                    "There have been too many calls from this ad-account. Wait a bit and try again.",
                    80000,
                    2446079,
                    transient=True,
                    headers=headers,
                )
            return MetaError(400, "User request limit reached", 17, 2446079, headers=headers)
        if r.status == 500:
            return MetaError(500, "An unknown error occurred", 1, 99, transient=True)
        return MetaError(
            503,
            "An unexpected error has occurred. Please retry your request later.",
            2,
            transient=True,
        )

    def auth(
        request: Request,
        *,
        write: bool = False,
        is_report: bool = False,
        body: dict[str, Any] | None = None,
    ) -> None:
        token = (
            request.query_params.get("access_token")
            or (body or {}).get("access_token")
            or bearer(request)
        )
        _, refusal = core.guard(
            token, scope=core.write_scope if write else core.read_scope, is_report=is_report
        )
        if refusal is not None:
            raise refusal_error(refusal, is_report)

    def page(request: Request, items: list[dict[str, Any]], fp: str) -> dict[str, Any]:
        q = request.query_params
        try:
            limit = int(q.get("limit", DEFAULT_LIMIT))
        except ValueError:
            raise param_error("Param limit must be an integer") from None
        if limit < 1:
            raise param_error("Param limit must be a positive integer")
        limit = min(limit, MAX_LIMIT)
        offset = 0
        if after := q.get("after"):
            o = decode_cursor(after, fp)
            if o is None:
                raise param_error("Invalid cursor: the after cursor is not valid for this query")
            offset = o
        elif before := q.get("before"):
            o = decode_cursor(before, fp)
            if o is None:
                raise param_error("Invalid cursor: the before cursor is not valid for this query")
            offset = max(0, o - limit)
        chunk = items[offset : offset + limit]
        body: dict[str, Any] = {"data": chunk}
        if chunk:
            paging: dict[str, Any] = {
                "cursors": {
                    "before": encode_cursor(offset, fp),
                    "after": encode_cursor(offset + len(chunk), fp),
                }
            }
            if offset + len(chunk) < len(items):
                params = dict(q)
                params.pop("before", None)
                params["after"] = paging["cursors"]["after"]
                params["limit"] = str(limit)
                paging["next"] = f"{str(request.url).split('?')[0]}?{urlencode(params)}"
            if offset > 0:
                params = dict(q)
                params.pop("after", None)
                params["before"] = paging["cursors"]["before"]
                paging["previous"] = f"{str(request.url).split('?')[0]}?{urlencode(params)}"
            body["paging"] = paging
        return body

    # OAuth -----------------------------------------------------------------
    @app.get("/oauth/authorize")
    def authorize(client_id: str, redirect_uri: str | None = None, state: str | None = None) -> Any:
        if client_id != core.tokens.client_id:
            raise MetaError(400, "Invalid app ID", 101)
        code = core.tokens.authorization_code()
        if redirect_uri:
            sep = "&" if "?" in redirect_uri else "?"
            extra = f"&state={state}" if state else ""
            return RedirectResponse(f"{redirect_uri}{sep}code={code}{extra}", status_code=302)
        return {"code": code}

    @app.get("/{version}/oauth/access_token")
    def access_token(version: str, request: Request) -> dict[str, Any]:
        q = request.query_params
        if not core.tokens.check_client(q.get("client_id"), q.get("client_secret")):
            raise MetaError(400, "Error validating client secret.", 1, 463371)
        grant = q.get("grant_type")
        if grant == "fb_exchange_token":
            old, problem = core.tokens.lookup(q.get("fb_exchange_token"))
            if old is None or problem is not None:
                raise MetaError(400, "Error validating access token", 190)
            tok = core.tokens.issue(old.scopes, ttl_seconds=60 * 24 * 3600)
        elif grant == "refresh_token":
            tok = core.tokens.refresh(q.get("refresh_token", ""))
            if tok is None:
                raise MetaError(400, "Error validating refresh token", 190, 458)
        else:
            tok = core.tokens.exchange_code(q.get("code", ""))
            if tok is None:
                raise MetaError(400, "This authorization code has been used.", 100, 36009)
        return {
            "access_token": tok.access_token,
            "token_type": "bearer",
            "expires_in": int(tok.expires_at - core.tokens.now()),
            "refresh_token": tok.refresh_token,
        }

    # Graph -----------------------------------------------------------------
    def check_version(version: str) -> None:
        if not VERSION_RE.match(version):
            raise MetaError(400, f"Unknown path components: /{version}", 2500)

    def account_obj() -> dict[str, Any]:
        tz = core.account.timezone
        from caliper_sim.fx import utc_offset_hours

        return {
            "id": core.act,
            "account_id": core.account.id,
            "name": core.account.name,
            "currency": core.account.currency,
            "timezone_name": tz,
            "timezone_offset_hours_utc": utc_offset_hours(tz, core.env.clock.today),
            "account_status": 1,
            "business": {"id": core.business_id, "name": core.env.brand.name},
        }

    def campaign_obj(c: Campaign) -> dict[str, Any]:
        st = core.settings(c)
        created = datetime.combine(c.created_on, datetime.min.time()).strftime(
            "%Y-%m-%dT%H:%M:%S+0000"
        )
        return {
            "id": c.id,
            "account_id": core.account.id,
            "name": c.name,
            "objective": "OUTCOME_SALES",
            "status": "ACTIVE",
            "effective_status": "ACTIVE",
            "buying_type": "AUCTION",
            "smart_promotion_type": "AUTOMATED_SHOPPING_ADS" if c.automated else "GUIDED_CREATION",
            "created_time": created,
            "start_time": created,
            # in the account currency's minor units, as Meta reports budgets
            "daily_budget": str(round(float(st["daily_budget"]) * 100)),
            "bid_strategy": {
                "LOWEST_COST": "LOWEST_COST_WITHOUT_CAP",
                "MAXIMIZE_CONVERSIONS": "LOWEST_COST_WITHOUT_CAP",
            }.get(str(st["bid_strategy"]), str(st["bid_strategy"])),
        }

    def adset_obj(c: Campaign) -> dict[str, Any]:
        return {
            "id": core.adset_id(c),
            "account_id": core.account.id,
            "campaign_id": c.id,
            "name": f"{c.name} | Ad set",
            "status": "ACTIVE",
            "effective_status": "ACTIVE",
            "billing_event": "IMPRESSIONS",
            "optimization_goal": "OFFSITE_CONVERSIONS",
            "targeting": core.targeting(c),
            "created_time": campaign_obj(c)["created_time"],
        }

    def study_obj(s: LiftStudy) -> dict[str, Any]:
        cells = [
            {
                "id": f"{s.id}1",
                "name": "Test",
                "treatment_percentage": 100 - s.holdout_pct,
                "control_percentage": s.holdout_pct,
                "campaigns": [c.id for c in core.campaigns if c.channel_id == s.channel_id],
            }
        ]
        return {
            "id": s.id,
            "name": s.name,
            "type": s.kind,
            "start_time": f"{s.start.isoformat()}T00:00:00+0000",
            "end_time": f"{s.end.isoformat()}T23:59:59+0000",
            "cells": {"data": cells},
            "objectives": {
                "data": [
                    {
                        "id": f"{s.id}9",
                        # the study measures the world's KPI: its count, or its value
                        # in the account currency
                        "name": core.env.config.kpi_name,
                        "type": "CONVERSIONS" if core.env.count_kpi else "CONVERSION_VALUE",
                        **({} if core.env.count_kpi else {"currency": core.account.currency}),
                        "is_primary": True,
                        "results": core.lift_results(s),
                    }
                ]
            },
        }

    def run_obj(r: ReportRun) -> dict[str, Any]:
        need = core.chaos.async_polls_to_complete
        if r.failed:
            status, pct = "Job Failed", min(99, 100 * r.polls // max(need, 1))
        elif r.polls >= need:
            status, pct = "Job Completed", 100
        elif r.polls == 0:
            status, pct = "Job Not Started", 0
        else:
            status, pct = "Job Running", 100 * r.polls // need
        return {
            "id": r.id,
            "account_id": r.account_id,
            "async_status": status,
            "async_percent_completion": pct,
            "date_start": r.date_start,
            "date_stop": r.date_stop,
            "time_ref": int(r.created.timestamp()),
            "is_running": status in ("Job Not Started", "Job Running"),
        }

    @app.get("/{version}/search")
    def search(version: str, request: Request) -> dict[str, Any]:
        check_version(version)
        auth(request)
        q = request.query_params
        if q.get("type") != "adgeolocation":
            raise param_error("Param type must be one of {adgeolocation, ...}")
        try:
            types = json.loads(q.get("location_types", '["region"]'))
        except ValueError:
            raise param_error("Param location_types must be a JSON array") from None
        text = q.get("q", "").lower()
        out = []
        for g in core.env.crosswalk.geos:
            for t in types:
                if t == "region":
                    item = {"key": g.meta_region_key, "name": g.name, "type": "region"}
                elif t == "geo_market":
                    item = {
                        "key": f"DMA:{g.meta_dma_key}",
                        "name": g.meta_dma_name,
                        "type": "geo_market",
                    }
                elif t == "comscore_market":
                    item = {
                        "key": g.meta_comscore_key,
                        "name": g.meta_comscore_name,
                        "type": "comscore_market",
                    }
                else:
                    continue
                if text and text not in item["name"].lower():
                    continue
                item.update(country_code=g.country_code, supports_region=True, supports_city=True)
                out.append(item)
        return page(request, out, fingerprint("search", dict(q)))

    @app.get("/{version}/me/adaccounts")
    def me_adaccounts(version: str, request: Request) -> dict[str, Any]:
        check_version(version)
        auth(request)
        return page(
            request, [_select(account_obj(), request.query_params.get("fields"))], "adaccounts"
        )

    @app.get("/{version}/me/permissions")
    def me_permissions(version: str, request: Request) -> dict[str, Any]:
        """The token's permissions (Graph `/me/permissions`): any valid token may ask."""
        check_version(version)
        tok, problem = core.tokens.lookup(
            request.query_params.get("access_token") or bearer(request)
        )
        if problem is not None or tok is None:
            raise MetaError(400, "Invalid OAuth access token - Cannot parse access token", 190)
        perms = sorted(tok.scopes | {"public_profile"})
        return {"data": [{"permission": p, "status": "granted"} for p in perms]}

    @app.get("/{version}/me/businesses")
    def me_businesses(version: str, request: Request) -> dict[str, Any]:
        check_version(version)
        auth(request)
        return page(request, [{"id": core.business_id, "name": core.env.brand.name}], "biz")

    @app.get("/{version}/{node}/{edge}")
    def get_edge(version: str, node: str, edge: str, request: Request) -> dict[str, Any]:
        check_version(version)
        q = dict(request.query_params)
        fields = q.get("fields")
        if edge == "insights":
            auth(request, is_report=True)
            if node in core.runs:
                r = core.runs[node]
                if run_obj(r)["async_status"] != "Job Completed":
                    raise param_error(
                        "Report is not ready yet. Poll async_status until Job Completed."
                    )
                return page(request, r.rows, fingerprint("run", r.id))
            level = insights_node_level(node)
            params = {k: v for k, v in q.items() if k not in ("after", "before", "limit")}
            if level != "account":
                params.setdefault("level", level)
            rows = core.insights(level, params, node_campaigns(node))
            if len(rows) > core.sync_row_limit:
                raise MetaError(
                    400,
                    "Please reduce the amount of data you're asking for, then retry your request",
                    1,
                    1487534,
                )
            return page(request, rows, fingerprint("insights", node, params, core.delivery_key()))
        auth(request)
        if node == core.act:
            if edge == "campaigns":
                items = [_select(campaign_obj(c), fields) for c in core.visible_campaigns()]
            elif edge == "adsets":
                items = [_select(adset_obj(c), fields) for c in core.visible_campaigns()]
            elif edge == "ads":
                items = [
                    _select(
                        {
                            "id": core.ad_id(c),
                            "name": f"{c.name} | Ad",
                            "adset_id": core.adset_id(c),
                            "campaign_id": c.id,
                            "status": "ACTIVE",
                        },
                        fields,
                    )
                    for c in core.visible_campaigns()
                ]
            else:
                raise MetaError(400, f"(#100) Tried accessing nonexisting field ({edge})", 100)
            return page(request, items, fingerprint(edge, fields, core.env.clock.today))
        if node == core.business_id and edge == "ad_studies":
            items = [_select(study_obj(s), fields) for s in core.studies]
            return page(request, items, fingerprint("studies", fields))
        c = core.campaign(node)
        if c is not None and edge == "adsets":
            return page(request, [_select(adset_obj(c), fields)], fingerprint("cadsets", node))
        raise unsupported(node)

    def insights_node_level(node: str) -> str:
        if node == core.act:
            return "account"
        if core.campaign(node):
            return "campaign"
        if core.by_adset(node):
            return "adset"
        raise unsupported(node)

    def node_campaigns(node: str) -> frozenset[str] | None:
        """The campaigns a node's insights cover (one ad set per campaign)."""
        if node == core.act:
            return None
        c = core.campaign(node) or core.by_adset(node)
        if c is None:
            raise unsupported(node)
        return frozenset({c.id})

    def unsupported(node: str) -> MetaError:
        return MetaError(
            400,
            f"Unsupported get request. Object with ID '{node}' does not exist, cannot be loaded "
            "due to missing permissions, or does not support this operation.",
            100,
            33,
            type_="GraphMethodException",
        )

    @app.post("/{version}/{node}/insights")
    async def post_insights(version: str, node: str, request: Request) -> dict[str, Any]:
        check_version(version)
        params = {**dict(request.query_params), **(await form_or_json(request))}
        auth(request, is_report=True, body=params)
        if node != core.act:
            raise unsupported(node)
        params = {k: str(v) for k, v in params.items() if k != "access_token"}
        rows = core.insights("account", params)
        since, until = core.date_range(params)
        rid = str(10**15 + int_hash(core.chaos.seed, "run", len(core.runs), mod=10**15))
        failed = bool(core.chaos.outage and core.chaos.outage.fail_async_jobs)
        core.runs[rid] = ReportRun(
            rid, core.act, params, rows, since.isoformat(), until.isoformat(), failed=failed
        )
        return {"report_run_id": rid}

    @app.get("/{version}/{node}")
    def get_node(version: str, node: str, request: Request) -> dict[str, Any]:
        check_version(version)
        auth(request)
        fields = request.query_params.get("fields")
        if node in core.runs:
            r = core.runs[node]
            r.polls += 1
            return run_obj(r)
        if node == core.act:
            return _select(account_obj(), fields or "name,account_id,currency,timezone_name")
        if c := core.campaign(node):
            return _select(campaign_obj(c), fields)
        if c := core.by_adset(node):
            return _select(adset_obj(c), fields)
        for s in core.studies:
            if s.id == node:
                return _select(study_obj(s), fields or "name,type,start_time,end_time")
        raise unsupported(node)

    @app.post("/{version}/{node}")
    async def post_node(version: str, node: str, request: Request) -> dict[str, Any]:
        check_version(version)
        body = {**dict(request.query_params), **(await form_or_json(request))}
        auth(request, write=True, body=body)
        c = core.by_adset(node)
        if c is None:
            raise unsupported(node)
        raw = body.get("targeting")
        if raw is None:
            return {"success": True}
        try:
            targeting = json.loads(raw) if isinstance(raw, str) else raw
            excl = targeting.get("excluded_geo_locations") or {}
        except (ValueError, AttributeError):
            raise param_error("Param targeting must be a JSON object") from None
        geos: set[str] = set()
        for kind in ("regions", "geo_markets", "comscore_markets"):
            for item in excl.get(kind, []):
                key = str(item.get("key", "")) if isinstance(item, dict) else str(item)
                gid = core.geo_from_key(kind, key)
                if gid is None:
                    raise MetaError(
                        400,
                        "Invalid parameter",
                        100,
                        1487756,
                        user_msg=f"The location key {key!r} in excluded_geo_locations.{kind} "
                        "is not valid.",
                    )
                geos.add(gid)
        core.set_exclusions(c.id, geos)
        return {"success": True}

    return app
