"""Simulated Google Ads API (REST interface).

Built from the Google Ads API REST docs (call structure, GAQL, paging,
`user_location_view` / `geographic_view`, `CampaignCriterion` mutates and
`GoogleAdsFailure` errors). Paths relative to the mount prefix:

- `GET  /{v}/customers:listAccessibleCustomers`
- `POST /{v}/customers/{cid}/googleAds:search` — `{"query", "pageToken"}`; fixed
  page size (setting `pageSize` is `PAGE_SIZE_NOT_SUPPORTED`, as since v19)
- `POST /{v}/customers/{cid}/googleAds:searchStream` — JSON array of batches
- `POST /{v}/customers/{cid}/campaignCriteria:mutate` — negative location criteria
- `POST /oauth/token` (refresh_token / authorization_code), `GET /oauth/authorize`

Every request needs `Authorization: Bearer`, plus `developer-token`. Int64 values
are JSON strings and money is `costMicros`, as in the real REST API.
"""

from __future__ import annotations

import secrets
from datetime import date, timedelta
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from caliper_sim.chaos import int_hash
from caliper_sim.delivery import Campaign
from caliper_sim.geo import ISO_NUMERIC
from caliper_sim.platforms.base import Denial, PlatformCore, Refusal
from caliper_sim.platforms.common import bearer, decode_cursor, encode_cursor, fingerprint
from caliper_sim.platforms.gaql import Condition, GaqlError, Query, camel, during, matches, parse

COUNTRIES = {
    "US": ("United States", 2840),
    "AU": ("Australia", 2036),
    "GB": ("United Kingdom", 2826),
    "CA": ("Canada", 2124),
    "NZ": ("New Zealand", 2554),
}
SCOPE = "https://www.googleapis.com/auth/adwords"


def country_criterion(cc: str) -> int:
    """Google's country criterion id: from `COUNTRIES`, else 2000 + ISO numeric
    (global lab worlds, D181), else 0."""
    if cc in COUNTRIES:
        return COUNTRIES[cc][1]
    return 2000 + ISO_NUMERIC[cc] if cc in ISO_NUMERIC else 0


CUSTOMER_FIELDS = {
    "customer.id",
    "customer.resource_name",
    "customer.descriptive_name",
    "customer.currency_code",
    "customer.time_zone",
    "customer.manager",
    "customer.test_account",
}
CAMPAIGN_FIELDS = {
    "campaign.id",
    "campaign.resource_name",
    "campaign.name",
    "campaign.status",
    "campaign.serving_status",
    "campaign.advertising_channel_type",
    "campaign.start_date",
    "campaign.geo_target_type_setting.positive_geo_target_type",
    "campaign.geo_target_type_setting.negative_geo_target_type",
    "campaign.campaign_budget",
    "campaign.bidding_strategy",
    "campaign.bidding_strategy_type",
}
BUDGET_FIELDS = {
    "campaign_budget.resource_name",
    "campaign_budget.id",
    "campaign_budget.name",
    "campaign_budget.amount_micros",
    "campaign_budget.explicitly_shared",
    "campaign_budget.reference_count",
}
EXPERIMENT_FIELDS = {
    "experiment.resource_name",
    "experiment.experiment_id",
    "experiment.name",
    "experiment.type",
    "experiment.status",
    "experiment.start_date",
    "experiment.end_date",
}
ARM_FIELDS = {
    "experiment_arm.resource_name",
    "experiment_arm.experiment",
    "experiment_arm.name",
    "experiment_arm.control",
    "experiment_arm.campaigns",
}
METRIC_FIELDS = {
    "metrics.cost_micros",
    "metrics.impressions",
    "metrics.clicks",
    "metrics.ctr",
    "metrics.average_cpc",
}
SEGMENT_FIELDS = {"segments.date", "segments.geo_target_region"}
VIEW_FIELDS = {
    "user_location_view": {
        "user_location_view.resource_name",
        "user_location_view.country_criterion_id",
        "user_location_view.targeting_location",
    },
    "geographic_view": {
        "geographic_view.resource_name",
        "geographic_view.country_criterion_id",
        "geographic_view.location_type",
    },
}
CRITERION_FIELDS = {
    "campaign_criterion.resource_name",
    "campaign_criterion.criterion_id",
    "campaign_criterion.type",
    "campaign_criterion.negative",
    "campaign_criterion.status",
    "campaign_criterion.location.geo_target_constant",
}
GEO_FIELDS = {
    "geo_target_constant.resource_name",
    "geo_target_constant.id",
    "geo_target_constant.name",
    "geo_target_constant.canonical_name",
    "geo_target_constant.country_code",
    "geo_target_constant.target_type",
    "geo_target_constant.status",
}
RESOURCES = {
    "customer": CUSTOMER_FIELDS,
    "campaign": CUSTOMER_FIELDS | CAMPAIGN_FIELDS | METRIC_FIELDS | {"segments.date"},
    "campaign_criterion": CUSTOMER_FIELDS | CAMPAIGN_FIELDS | CRITERION_FIELDS,
    "geo_target_constant": GEO_FIELDS,
    "campaign_budget": CUSTOMER_FIELDS | BUDGET_FIELDS,
    "experiment": CUSTOMER_FIELDS | EXPERIMENT_FIELDS,
    "experiment_arm": CUSTOMER_FIELDS | ARM_FIELDS,
    **{
        v: CUSTOMER_FIELDS | CAMPAIGN_FIELDS | METRIC_FIELDS | SEGMENT_FIELDS | f
        for v, f in VIEW_FIELDS.items()
    },
}


class AdsError(Exception):
    def __init__(
        self, http: int, status: str, kind: str, code: str, message: str, **details: Any
    ) -> None:
        self.http, self.status, self.kind, self.code, self.message = (
            http,
            status,
            kind,
            code,
            message,
        )
        self.details = details


class GoogleAdsCore(PlatformCore):
    platform = "google"
    read_scope = "read"
    write_scope = "write"
    page_size = 10_000  # fixed by the API since v19; tests lower it to exercise paging

    def __init__(self, env, chaos=None) -> None:  # noqa: ANN001
        super().__init__(env, chaos)
        self.developer_token = f"SIM-devtoken-{secrets.token_hex(8)}"
        self.positive: dict[str, list[int]] = {
            c.id: sorted({country_criterion(g.country_code) for g in env.crosswalk.geos})
            for c in self.campaigns
        }
        self._qcache: dict[tuple, list[dict[str, Any]]] = {}
        self.home_country = env.crosswalk.home_country
        if self.chaos.interest_targeting:  # Google's default: presence or interest
            for c in self.campaigns:
                c.extra["interest_spans"] = [(0, None)]

    def presence(self, c: Campaign) -> str:
        open_ = any(b is None for _, b in c.extra.get("interest_spans", []))  # type: ignore[union-attr]
        return "PRESENCE_OR_INTEREST" if open_ else "PRESENCE"

    def set_presence(self, c: Campaign, value: str) -> None:
        """From today, target people in (PRESENCE) or also interested in its locations."""
        spans = list(c.extra.get("interest_spans", []))  # type: ignore[arg-type]
        today = self.today_index()
        if value == "PRESENCE":
            spans = [(a, today if b is None else b) for a, b in spans]
        elif self.presence(c) == "PRESENCE":
            spans.append((today, None))
        c.extra["interest_spans"] = spans
        self.sync_interventions()

    def budget_of(self, c: Campaign) -> str:
        if c.channel_id in self.chaos.shared_budget_channels:
            return (
                f"customers/{self.cid}/campaignBudgets/9{int_hash(self.cid, 'shared', mod=10**8)}"
            )
        return f"customers/{self.cid}/campaignBudgets/{c.id}"

    def strategy_of(self, c: Campaign) -> str | None:
        if c.channel_id in self.chaos.portfolio_bidding_channels:
            return f"customers/{self.cid}/biddingStrategies/8{int_hash(self.cid, 'pf', mod=10**8)}"
        return None

    @property
    def cid(self) -> str:
        return self.account.id

    def channel_type(self, c: Campaign) -> str:
        if c.automated:
            return "PERFORMANCE_MAX"
        if "search" in c.channel_id:
            return "SEARCH"
        if "youtube" in c.channel_id or "video" in c.channel_id:
            return "VIDEO"
        return "DISPLAY"

    def customer_values(self) -> dict[str, Any]:
        return {
            "customer.id": int(self.cid),
            "customer.resource_name": f"customers/{self.cid}",
            "customer.descriptive_name": self.account.name,
            "customer.currency_code": self.account.currency,
            "customer.time_zone": self.account.timezone,
            "customer.manager": False,
            "customer.test_account": False,
        }

    def campaign_values(self, c: Campaign) -> dict[str, Any]:
        return {
            "campaign.id": int(c.id),
            "campaign.resource_name": f"customers/{self.cid}/campaigns/{c.id}",
            "campaign.name": c.name,
            "campaign.status": "ENABLED",
            "campaign.serving_status": "SERVING",
            "campaign.advertising_channel_type": self.channel_type(c),
            "campaign.start_date": c.created_on.isoformat(),
            "campaign.geo_target_type_setting.positive_geo_target_type": self.presence(c),
            "campaign.geo_target_type_setting.negative_geo_target_type": "PRESENCE",
            "campaign.campaign_budget": self.budget_of(c),
            "campaign.bidding_strategy": self.strategy_of(c),
            "campaign.bidding_strategy_type": (
                "TARGET_ROAS" if self.strategy_of(c) else str(self.settings(c)["bid_strategy"])
            ),
        }

    def budget_rows(self) -> list[dict[str, Any]]:
        by: dict[str, list[Campaign]] = {}
        for c in self.visible_campaigns():
            by.setdefault(self.budget_of(c), []).append(c)
        return [
            {
                "campaign_budget.resource_name": rn,
                "campaign_budget.id": int(rn.rsplit("/", 1)[1]),
                "campaign_budget.name": f"Shared {cs[0].channel_id}" if len(cs) > 1 else cs[0].name,
                "campaign_budget.amount_micros": round(
                    sum(float(self.settings(c)["daily_budget"]) for c in cs) * 1e6
                ),
                "campaign_budget.explicitly_shared": rn
                != f"customers/{self.cid}/campaignBudgets/{cs[0].id}",
                "campaign_budget.reference_count": len(cs),
            }
            for rn, cs in sorted(by.items())
        ]

    def experiment_rows(self, arms: bool) -> list[dict[str, Any]]:
        out = []
        for n, e in enumerate(self.chaos.experiments):
            if e.channel_id not in self.channel_ids:
                continue
            eid = 7 * 10**8 + n
            rn = f"customers/{self.cid}/experiments/{eid}"
            camps = [c for c in self.visible_campaigns() if c.channel_id == e.channel_id]
            if not arms:
                out.append(
                    {
                        "experiment.resource_name": rn,
                        "experiment.experiment_id": eid,
                        "experiment.name": e.name or f"Experiment {n + 1}",
                        "experiment.type": e.kind,
                        "experiment.status": "ENABLED",
                        "experiment.start_date": e.start.isoformat(),
                        "experiment.end_date": e.end.isoformat(),
                    }
                )
                continue
            for k, control in enumerate((True, False)):
                out.append(
                    {
                        "experiment_arm.resource_name": f"customers/{self.cid}/experimentArms/{eid}~{k + 1}",
                        "experiment_arm.experiment": rn,
                        "experiment_arm.name": "Control" if control else "Treatment",
                        "experiment_arm.control": control,
                        "experiment_arm.campaigns": [
                            f"customers/{self.cid}/campaigns/{c.id}" for c in camps
                        ],
                    }
                )
        return out

    # rows ------------------------------------------------------------------
    def base_rows(self, q: Query, date_conds: list[Condition]) -> list[dict[str, Any]]:
        cust = self.customer_values()
        res = q.resource
        if res == "customer":
            return [cust]
        if res == "campaign_budget":
            return [{**cust, **r} for r in self.budget_rows()]
        if res in ("experiment", "experiment_arm"):
            return [{**cust, **r} for r in self.experiment_rows(res == "experiment_arm")]
        if res == "geo_target_constant":
            rows = []
            for cc, (name, cid) in COUNTRIES.items():
                rows.append(self.geo_values(cid, name, name, cc, "Country"))
            for g in self.env.crosswalk.geos:
                country = COUNTRIES.get(g.country_code, (g.country_code, 0))[0]
                rows.append(
                    self.geo_values(
                        g.google_criterion_id,
                        g.name,
                        f"{g.name},{country}",
                        g.country_code,
                        "State",
                    )
                )
            return rows
        if res == "campaign_criterion":
            rows = []
            for c in self.visible_campaigns():
                crit = [(cid, False) for cid in self.positive.get(c.id, [])]
                crit += [
                    (self.env.crosswalk.by_geo[g].google_criterion_id, True)
                    for g in self.excluded_geos(c.id)
                ]
                for crit_id, negative in crit:
                    rows.append(
                        {
                            **cust,
                            **self.campaign_values(c),
                            "campaign_criterion.resource_name": (
                                f"customers/{self.cid}/campaignCriteria/{c.id}~{crit_id}"
                            ),
                            "campaign_criterion.criterion_id": crit_id,
                            "campaign_criterion.type": "LOCATION",
                            "campaign_criterion.negative": negative,
                            "campaign_criterion.status": "ENABLED",
                            "campaign_criterion.location.geo_target_constant": (
                                f"geoTargetConstants/{crit_id}"
                            ),
                        }
                    )
            return rows
        has_metrics = (
            any(f.startswith(("metrics.", "segments.")) for f in q.select) or res in VIEW_FIELDS
        )
        if res == "campaign" and not has_metrics:
            return [{**cust, **self.campaign_values(c)} for c in self.visible_campaigns()]
        # metric rows from delivery
        d = self.delivery()
        start = self.env.config.start_date
        lo, hi = 0, 10**9
        for cond in date_conds:
            a, b = self.date_bounds(cond)
            lo, hi = max(lo, (a - start).days), min(hi, (b - start).days)
        sel = d.select((d.day >= lo) & (d.day <= hi))
        geo_ids = self.env.cube().geo_ids
        camp_vals = {i: self.campaign_values(c) for i, c in enumerate(self.campaigns)}
        rows = []
        for i in range(len(sel)):
            g = int(sel.geo[i])
            pg = self.env.crosswalk.by_geo[geo_ids[g]] if g >= 0 else None
            cc = pg.country_code if pg else self.home_country
            country_id = country_criterion(cc)
            row = {
                **cust,
                **camp_vals[int(sel.campaign[i])],
                "segments.date": (start + timedelta(days=int(sel.day[i]))).isoformat(),
                "segments.geo_target_region": pg.google_resource if pg else None,
                "metrics.cost_micros": int(sel.spend_cents[i]) * 10_000,
                "metrics.impressions": int(sel.impressions[i]),
                "metrics.clicks": int(sel.clicks[i]),
                "user_location_view.country_criterion_id": country_id,
                "user_location_view.targeting_location": True,
                "user_location_view.resource_name": (
                    f"customers/{self.cid}/userLocationViews/{country_id}~true"
                ),
                "geographic_view.country_criterion_id": country_id,
                "geographic_view.location_type": "LOCATION_OF_PRESENCE",
                "geographic_view.resource_name": (
                    f"customers/{self.cid}/geographicViews/{country_id}~LOCATION_OF_PRESENCE"
                ),
            }
            rows.append(row)
        return rows

    def geo_values(self, cid: int, name: str, canonical: str, cc: str, kind: str) -> dict[str, Any]:
        return {
            "geo_target_constant.resource_name": f"geoTargetConstants/{cid}",
            "geo_target_constant.id": cid,
            "geo_target_constant.name": name,
            "geo_target_constant.canonical_name": canonical,
            "geo_target_constant.country_code": cc,
            "geo_target_constant.target_type": kind,
            "geo_target_constant.status": "ENABLED",
        }

    def date_bounds(self, cond: Condition) -> tuple[date, date]:
        today = self.env.clock.today
        try:
            if cond.op == "BETWEEN":
                return date.fromisoformat(cond.value[0]), date.fromisoformat(cond.value[1])
            if cond.op == "DURING":
                return during(cond.value, today)
            v = date.fromisoformat(str(cond.value))
        except (TypeError, ValueError):
            raise GaqlError(
                "INVALID_VALUE_WITH_DURING_OPERATOR", "Error in query: bad date."
            ) from None
        far = date(1970, 1, 1), date(2100, 1, 1)
        return {
            "=": (v, v),
            ">=": (v, far[1]),
            ">": (v + timedelta(days=1), far[1]),
            "<=": (far[0], v),
            "<": (far[0], v - timedelta(days=1)),
        }.get(cond.op, far)

    def run(self, query: str) -> tuple[Query, list[dict[str, Any]]]:
        q = parse(query)
        allowed = RESOURCES.get(q.resource)
        if allowed is None:
            raise GaqlError(
                "BAD_RESOURCE_TYPE_IN_FROM_CLAUSE",
                f"Error in query: '{q.resource}' is not a valid resource in the FROM clause.",
            )
        for f in q.select + [c.field for c in q.where] + [o[0] for o in q.order_by]:
            if f not in allowed:
                raise GaqlError("UNRECOGNIZED_FIELD", f"Unrecognized field in the query: '{f}'.")
        date_conds = [c for c in q.where if c.field == "segments.date"]
        if "segments.date" in q.select and not date_conds:
            raise GaqlError(
                "EXPECTED_FILTERS_ON_DATE_RANGE",
                "Filters on date range are expected when segments.date is selected.",
            )
        key = (query, self.delivery_key())
        if key in self._qcache:
            return q, self._qcache[key]
        rows = self.base_rows(q, date_conds)
        # date conditions were applied exactly when the rows were built
        attr_conds = [
            c for c in q.where if not c.field.startswith("metrics.") and c.field != "segments.date"
        ]
        rows = [r for r in rows if all(matches(r.get(c.field), c) for c in attr_conds)]
        metric_sel = [f for f in q.select if f.startswith("metrics.")]
        if metric_sel or q.resource in VIEW_FIELDS:
            rows = self.aggregate(q, rows)
        metric_conds = [c for c in q.where if c.field.startswith("metrics.")]
        rows = [r for r in rows if all(matches(r.get(c.field), c) for c in metric_conds)]
        for f, desc in reversed(q.order_by):
            rows.sort(key=lambda r, f=f: (r.get(f) is None, r.get(f)), reverse=desc)
        if q.limit is not None:
            rows = rows[: q.limit]
        self._qcache = {key: rows}
        return q, rows

    def delivery_key(self) -> tuple:
        return (
            self.env.backend.version,
            tuple((s.campaign_id, s.geo_id, s.start_day, s.end_day) for s in self.spans),
            self.env.clock.today,
            len(self.visible_campaigns()),
            self.targeting_key(),
            tuple(tuple(sorted(self.settings(c).items())) for c in self.visible_campaigns()),
        )

    def aggregate(self, q: Query, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        dims = [f for f in q.select if not f.startswith("metrics.")]
        identity = ["campaign.id"]
        if q.resource in VIEW_FIELDS:
            identity.append(f"{q.resource}.country_criterion_id")
        keys = list(dict.fromkeys(dims + identity))
        groups: dict[tuple, dict[str, Any]] = {}
        for r in rows:
            k = tuple(r.get(f) for f in keys)
            g = groups.get(k)
            if g is None:
                groups[k] = g = dict(r)
                g["metrics.cost_micros"] = g["metrics.impressions"] = g["metrics.clicks"] = 0
            g["metrics.cost_micros"] += r.get("metrics.cost_micros", 0)
            g["metrics.impressions"] += r.get("metrics.impressions", 0)
            g["metrics.clicks"] += r.get("metrics.clicks", 0)
        out = []
        for k in sorted(groups, key=lambda t: tuple((x is None, str(x)) for x in t)):
            g = groups[k]
            imps, clicks = g["metrics.impressions"], g["metrics.clicks"]
            g["metrics.ctr"] = clicks / imps if imps else 0.0
            g["metrics.average_cpc"] = g["metrics.cost_micros"] / clicks if clicks else 0.0
            out.append(g)
        return out


def nest(row: dict[str, Any], fields: list[str], resource: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    paths = list(dict.fromkeys(fields + [f"{resource}.resource_name"]))
    for f in paths:
        v = row.get(f)
        if v is None:
            continue  # unset fields are omitted, e.g. a row with no geo_target_region
        parts = camel(f).split(".")
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = str(v) if isinstance(v, int) and not isinstance(v, bool) else v
    return out


def create_app(core: GoogleAdsCore) -> FastAPI:
    app = FastAPI(title="Simulated Google Ads API", docs_url=None, redoc_url=None)

    @app.exception_handler(AdsError)
    async def _ads_error(request: Request, exc: AdsError) -> JSONResponse:
        version = request.path_params.get("version", "v21")
        err: dict[str, Any] = {"errorCode": {exc.kind: exc.code}, "message": exc.message}
        if exc.details:
            err["details"] = exc.details
        body = {
            "error": {
                "code": exc.http,
                "message": {
                    401: "Request had invalid authentication credentials. Expected OAuth 2 access "
                    "token, login cookie or other valid authentication credential.",
                    403: "The caller does not have permission",
                    429: "Resource has been exhausted (e.g. check quota).",
                    500: "Internal error encountered.",
                    503: "The service is currently unavailable.",
                }.get(exc.http, "Request contains an invalid argument."),
                "status": exc.status,
                "details": [
                    {
                        "@type": f"type.googleapis.com/google.ads.googleads.{version}.errors.GoogleAdsFailure",
                        "errors": [err],
                        "requestId": core.request_id(),
                    }
                ],
            }
        }
        headers = {}
        if exc.http == 429:
            rl = core.chaos.rate_limit
            headers["Retry-After"] = str(rl.retry_after_seconds if rl else 30)
        return JSONResponse(body, status_code=exc.http, headers=headers)

    def refusal_error(r: Refusal) -> AdsError:
        auth = {
            Denial.TOKEN_MISSING: "OAUTH_TOKEN_INVALID",
            Denial.TOKEN_INVALID: "OAUTH_TOKEN_INVALID",
            Denial.TOKEN_EXPIRED: "OAUTH_TOKEN_EXPIRED",
            Denial.TOKEN_REVOKED: "OAUTH_TOKEN_REVOKED",
        }
        if r.denial in auth:
            return AdsError(
                401,
                "UNAUTHENTICATED",
                "authenticationError",
                auth[r.denial],
                {
                    "OAUTH_TOKEN_EXPIRED": "Authentication of the request failed: the OAuth token expired.",
                    "OAUTH_TOKEN_REVOKED": "The OAuth access token has been revoked.",
                }.get(auth[r.denial], "The OAuth access token is invalid."),
            )
        if r.denial == Denial.PERMISSION:
            return AdsError(
                403,
                "PERMISSION_DENIED",
                "authorizationError",
                "USER_PERMISSION_DENIED",
                "User doesn't have permission to access customer. Note: If you're accessing a "
                "client customer, the manager's customer id must be set in the "
                "'login-customer-id' header.",
            )
        if r.denial == Denial.RATE_LIMIT:
            rl = core.chaos.rate_limit
            return AdsError(
                429,
                "RESOURCE_EXHAUSTED",
                "quotaError",
                "RESOURCE_TEMPORARILY_EXHAUSTED" if rl and rl.burst > 1 else "RESOURCE_EXHAUSTED",
                "Too many requests. Retry in 30 seconds.",
                quotaErrorDetails={
                    "rateScope": "ACCOUNT",
                    "rateName": "Number of operations for basic access",
                    "retryDelay": f"{rl.retry_after_seconds if rl else 30}s",
                },
            )
        if r.status == 500:
            return AdsError(
                500,
                "INTERNAL",
                "internalError",
                "INTERNAL_ERROR",
                "An internal error has occurred.",
            )
        return AdsError(
            503,
            "UNAVAILABLE",
            "internalError",
            "TRANSIENT_ERROR",
            "The service is currently unavailable. Retry the request.",
        )

    def auth(
        request: Request, cid: str | None, *, write: bool = False, report: bool = False
    ) -> None:
        dev = request.headers.get("developer-token")
        if dev != core.developer_token:
            raise AdsError(
                401,
                "UNAUTHENTICATED",
                "authenticationError",
                "DEVELOPER_TOKEN_INVALID" if dev else "DEVELOPER_TOKEN_PARAMETER_MISSING",
                "The developer token is not valid." if dev else "The developer token is missing.",
            )
        _, refusal = core.guard(
            bearer(request), scope=core.write_scope if write else core.read_scope, is_report=report
        )
        if refusal is not None:
            raise refusal_error(refusal)
        if cid is not None and cid != core.cid:
            raise refusal_error(Refusal(Denial.PERMISSION))

    def invalid(kind: str, code: str, message: str) -> AdsError:
        return AdsError(400, "INVALID_ARGUMENT", kind, code, message)

    # OAuth -----------------------------------------------------------------
    @app.get("/oauth/authorize")
    def authorize(client_id: str, redirect_uri: str | None = None, state: str | None = None) -> Any:
        if client_id != core.tokens.client_id:
            return JSONResponse({"error": "invalid_client"}, status_code=401)
        code = core.tokens.authorization_code()
        if redirect_uri:
            extra = f"&state={state}" if state else ""
            sep = "&" if "?" in redirect_uri else "?"
            return RedirectResponse(f"{redirect_uri}{sep}code={code}{extra}", status_code=302)
        return {"code": code}

    @app.post("/oauth/token")
    async def token(request: Request) -> JSONResponse:
        form = dict(await request.form())
        if not core.tokens.check_client(form.get("client_id"), form.get("client_secret")):
            return JSONResponse(
                {"error": "invalid_client", "error_description": "The OAuth client was not found."},
                status_code=401,
            )
        grant = form.get("grant_type")
        if grant == "refresh_token":
            tok = core.tokens.refresh(str(form.get("refresh_token", "")))
        elif grant == "authorization_code":
            tok = core.tokens.exchange_code(str(form.get("code", "")))
        else:
            return JSONResponse({"error": "unsupported_grant_type"}, status_code=400)
        if tok is None:
            return JSONResponse(
                {
                    "error": "invalid_grant",
                    "error_description": "Token has been expired or revoked.",
                },
                status_code=400,
            )
        body = {
            "access_token": tok.access_token,
            "expires_in": int(tok.expires_at - core.tokens.now()),
            "scope": SCOPE,
            "token_type": "Bearer",
        }
        if grant == "authorization_code":
            body["refresh_token"] = tok.refresh_token
        return JSONResponse(body)

    @app.get("/oauth2/v3/tokeninfo")
    def tokeninfo(request: Request) -> Any:
        """What a token may do (Google's tokeninfo). The simulator's scopes are `read`
        and `write`, as space-separated `scope`, with the Ads access role they mean."""
        tok, problem = core.tokens.lookup(
            request.query_params.get("access_token") or bearer(request)
        )
        if problem is not None or tok is None:
            return JSONResponse(
                {"error": "invalid_token", "error_description": "Invalid Value"}, status_code=400
            )
        return {
            "aud": core.tokens.client_id,
            "scope": " ".join(sorted(tok.scopes)),
            "access_role": "STANDARD" if core.write_scope in tok.scopes else "READ_ONLY",
            "expires_in": int(tok.expires_at - core.tokens.now()),
        }

    # API -------------------------------------------------------------------
    @app.get("/{version}/customers:listAccessibleCustomers")
    def list_accessible(version: str, request: Request) -> dict[str, Any]:
        auth(request, None)
        return {"resourceNames": [f"customers/{core.cid}"]}

    async def body_of(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except ValueError:
            raise invalid("requestError", "BAD_REQUEST", "Invalid JSON payload received.") from None
        if not isinstance(body, dict):
            raise invalid("requestError", "BAD_REQUEST", "Invalid JSON payload received.")
        return body

    def execute(body: dict[str, Any]) -> tuple[Query, list[dict[str, Any]]]:
        query = body.get("query")
        if not query:
            raise invalid("queryError", "UNEXPECTED_END_OF_QUERY", "Error in query: empty query.")
        try:
            return core.run(query)
        except GaqlError as e:
            raise invalid("queryError", e.code, e.message) from None

    @app.post("/{version}/customers/{cid}/googleAds:search")
    async def search(version: str, cid: str, request: Request) -> dict[str, Any]:
        body = await body_of(request)
        auth(request, cid, report=True)
        if "pageSize" in body or "page_size" in body:
            raise invalid(
                "requestError",
                "PAGE_SIZE_NOT_SUPPORTED",
                "Setting the page size is not supported. Search Responses will have fixed page "
                "size of '10000' rows.",
            )
        q, rows = execute(body)
        fp = fingerprint("search", body["query"], core.delivery_key())
        offset = 0
        if tok := body.get("pageToken"):
            o = decode_cursor(tok, fp)
            if o is None or o > len(rows):
                raise invalid("requestError", "INVALID_PAGE_TOKEN", "Page token is invalid.")
            offset = o
        chunk = rows[offset : offset + core.page_size]
        out: dict[str, Any] = {
            "results": [nest(r, q.select, q.resource) for r in chunk],
            "fieldMask": ",".join(camel(f) for f in q.select),
            "requestId": core.request_id(),
        }
        if offset + len(chunk) < len(rows):
            out["nextPageToken"] = encode_cursor(offset + len(chunk), fp)
        settings = body.get("searchSettings") or {}
        if body.get("returnTotalResultsCount") or settings.get("returnTotalResultsCount"):
            out["totalResultsCount"] = str(len(rows))
        if not out["results"]:
            del out["results"]  # the REST API omits empty repeated fields
        return out

    @app.post("/{version}/customers/{cid}/googleAds:searchStream")
    async def search_stream(version: str, cid: str, request: Request) -> list[dict[str, Any]]:
        body = await body_of(request)
        auth(request, cid, report=True)
        q, rows = execute(body)
        rid = core.request_id()
        batches = []
        for i in range(0, max(len(rows), 1), core.page_size):
            b: dict[str, Any] = {
                "fieldMask": ",".join(camel(f) for f in q.select),
                "requestId": rid,
            }
            chunk = rows[i : i + core.page_size]
            if chunk:
                b["results"] = [nest(r, q.select, q.resource) for r in chunk]
            batches.append(b)
        return batches

    @app.post("/{version}/customers/{cid}/campaignCriteria:mutate")
    async def mutate_criteria(version: str, cid: str, request: Request) -> dict[str, Any]:
        body = await body_of(request)
        auth(request, cid, write=True)
        ops = body.get("operations") or []
        if not ops:
            raise invalid("mutateError", "MUTATE_NOT_ALLOWED", "No operations in the request.")
        planned: dict[str, set[str]] = {}
        results = []
        prefix = f"customers/{cid}/"
        for n, op in enumerate(ops):
            if "create" in op:
                c = op["create"]
                camp_rn = str(c.get("campaign", ""))
                camp_id = camp_rn.removeprefix(f"{prefix}campaigns/")
                camp = core.campaign(camp_id) if camp_rn.startswith(prefix) else None
                geo_rn = str((c.get("location") or {}).get("geoTargetConstant", ""))
                pg = core.env.crosswalk.lookup("google_resource", geo_rn)
                if camp is None or (pg is None and geo_rn not in _country_resources()):
                    raise invalid(
                        "mutateError",
                        "RESOURCE_NOT_FOUND",
                        f"The resource was not found (operations[{n}]).",
                    )
                if not c.get("negative"):
                    crit_id = int(geo_rn.rsplit("/", 1)[1])
                    core.positive.setdefault(camp.id, [])
                    if crit_id not in core.positive[camp.id]:
                        core.positive[camp.id].append(crit_id)
                    results.append(
                        {"resourceName": f"{prefix}campaignCriteria/{camp.id}~{crit_id}"}
                    )
                    continue
                if pg is None:
                    raise invalid(
                        "criterionError",
                        "CANNOT_TARGET_AND_EXCLUDE",
                        "A country can't be excluded in this simulator; exclude its regions.",
                    )
                cur = planned.setdefault(camp.id, set(core.excluded_geos(camp.id)))
                if pg.geo_id in cur:
                    raise invalid(
                        "mutateError",
                        "RESOURCE_ALREADY_EXISTS",
                        f"The resource already exists (operations[{n}]).",
                    )
                cur.add(pg.geo_id)
                results.append(
                    {"resourceName": f"{prefix}campaignCriteria/{camp.id}~{pg.google_criterion_id}"}
                )
            elif "remove" in op:
                rn = str(op["remove"])
                tail = rn.removeprefix(f"{prefix}campaignCriteria/")
                camp_id, _, crit = tail.partition("~")
                camp = core.campaign(camp_id) if rn.startswith(prefix) else None
                pg = (
                    core.env.crosswalk.lookup("google_criterion_id", int(crit))
                    if crit.isdigit()
                    else None
                )
                cur = (
                    planned.setdefault(camp_id, set(core.excluded_geos(camp_id))) if camp else set()
                )
                if camp is None or pg is None or pg.geo_id not in cur:
                    raise invalid(
                        "mutateError",
                        "RESOURCE_NOT_FOUND",
                        f"The resource was not found (operations[{n}]).",
                    )
                cur.discard(pg.geo_id)
                results.append({"resourceName": rn})
            else:
                raise invalid("mutateError", "MUTATE_NOT_ALLOWED", f"Unsupported operation {n}.")
        if not body.get("validateOnly"):
            for camp_id, geos in planned.items():
                core.set_exclusions(camp_id, geos)
        return {"results": results}

    @app.post("/{version}/customers/{cid}/campaigns:mutate")
    async def mutate_campaigns(version: str, cid: str, request: Request) -> dict[str, Any]:
        """Updates to `geo_target_type_setting` (location options); nothing else."""
        body = await body_of(request)
        auth(request, cid, write=True)
        ops = body.get("operations") or []
        if not ops:
            raise invalid("mutateError", "MUTATE_NOT_ALLOWED", "No operations in the request.")
        planned = []
        for n, op in enumerate(ops):
            upd = op.get("update") or {}
            mask = str(op.get("updateMask", ""))
            camp_id = str(upd.get("resourceName", "")).removeprefix(f"customers/{cid}/campaigns/")
            camp = core.campaign(camp_id)
            if camp is None:
                raise invalid(
                    "mutateError",
                    "RESOURCE_NOT_FOUND",
                    f"The resource was not found (operations[{n}]).",
                )
            value = (upd.get("geoTargetTypeSetting") or {}).get("positiveGeoTargetType")
            if mask != "geo_target_type_setting.positive_geo_target_type" or value not in (
                "PRESENCE",
                "PRESENCE_OR_INTEREST",
            ):
                raise invalid(
                    "fieldError",
                    "IMMUTABLE_FIELD",
                    "Only geo_target_type_setting.positive_geo_target_type can be updated here.",
                )
            planned.append((camp, value))
        if not body.get("validateOnly"):
            for camp, value in planned:
                core.set_presence(camp, value)
        return {
            "results": [{"resourceName": f"customers/{cid}/campaigns/{c.id}"} for c, _ in planned]
        }

    return app


def _country_resources() -> set[str]:
    return {f"geoTargetConstants/{cid}" for _, cid in COUNTRIES.values()}
