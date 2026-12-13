"""Simulated GA4 Data API `runReport`.

`POST /v1beta/properties/{property_id}:runReport` with a Bearer token.
Dimensions: `date` (YYYYMMDD in the property timezone), `region`, `country`,
`countryId`. Metrics: `purchaseRevenue`, `totalRevenue` (reported KPI),
`conversions`, `keyEvents`, `transactions`, `ecommercePurchases` (orders).
`limit` (max 250,000) and `offset` page the rows; `rowCount` is the total.
Errors use the Google API shape `{"error": {"code", "message", "status"}}`.

A world with a count KPI (signups, installs, leads; D185) reports it as the
count metrics, exactly the world's KPI per day and region, and zero revenue.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from caliper_sim.brands.kpi import KpiCore
from caliper_sim.delivery import to_cents
from caliper_sim.geo import split_geo_id
from caliper_sim.platforms.base import Denial
from caliper_sim.platforms.common import bearer

MAX_LIMIT = 250_000
DIMENSIONS = {"date", "region", "country", "countryId"}
REVENUE = {"purchaseRevenue", "totalRevenue"}
COUNTS = {"conversions", "keyEvents", "transactions", "ecommercePurchases"}
COUNTRY_NAMES = {"US": "United States", "AU": "Australia", "GB": "United Kingdom", "CA": "Canada"}


class ApiError(Exception):
    def __init__(self, code: int, status: str, message: str) -> None:
        self.code, self.status, self.message = code, status, message


def parse_date(s: str, today: date) -> date:
    if s == "today":
        return today
    if s == "yesterday":
        return today - timedelta(days=1)
    if m := re.fullmatch(r"(\d+)daysAgo", s):
        return today - timedelta(days=int(m.group(1)))
    try:
        return date.fromisoformat(s)
    except ValueError:
        raise ApiError(400, "INVALID_ARGUMENT", f"Invalid date: {s}") from None


def create_app(core: KpiCore) -> FastAPI:
    app = FastAPI(title="Simulated GA4 Data API", docs_url=None, redoc_url=None)

    @app.exception_handler(ApiError)
    async def _err(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": exc.code, "message": exc.message, "status": exc.status}},
            status_code=exc.code,
        )

    @app.post("/oauth/token")
    async def token(request: Request) -> JSONResponse:
        form = dict(await request.form())
        if not core.tokens.check_client(form.get("client_id"), form.get("client_secret")):
            return JSONResponse({"error": "invalid_client"}, 401)
        if form.get("grant_type") == "refresh_token":
            tok = core.tokens.refresh(str(form.get("refresh_token", "")))
        else:
            tok = core.tokens.exchange_code(str(form.get("code", "")))
        if tok is None:
            return JSONResponse(
                {
                    "error": "invalid_grant",
                    "error_description": "Token has been expired or revoked.",
                },
                400,
            )
        return JSONResponse(
            {
                "access_token": tok.access_token,
                "expires_in": int(tok.expires_at - core.tokens.now()),
                "refresh_token": tok.refresh_token,
                "token_type": "Bearer",
                "scope": core.read_scope,
            }
        )

    @app.post("/v1beta/properties/{prop}")
    async def run_report(prop: str, request: Request) -> dict[str, Any]:
        pid, _, method = prop.partition(":")
        if method != "runReport":
            raise ApiError(404, "NOT_FOUND", f"Method {method} not found.")
        _, refusal = core.guard(bearer(request), is_report=True)
        if refusal is not None:
            match refusal.denial:
                case (
                    Denial.TOKEN_MISSING
                    | Denial.TOKEN_INVALID
                    | Denial.TOKEN_EXPIRED
                    | Denial.TOKEN_REVOKED
                ):
                    raise ApiError(
                        401,
                        "UNAUTHENTICATED",
                        "Request had invalid authentication credentials. Expected OAuth 2 access "
                        "token, login cookie or other valid authentication credential.",
                    )
                case Denial.PERMISSION:
                    raise ApiError(
                        403,
                        "PERMISSION_DENIED",
                        "User does not have sufficient permissions for this property.",
                    )
                case Denial.RATE_LIMIT:
                    raise ApiError(
                        429,
                        "RESOURCE_EXHAUSTED",
                        "Exhausted concurrent requests quota or property tokens per hour quota.",
                    )
                case _:
                    raise ApiError(
                        refusal.status or 503,
                        "UNAVAILABLE",
                        "The service is currently unavailable.",
                    )
        if pid != core.property_id:
            raise ApiError(
                403,
                "PERMISSION_DENIED",
                "User does not have sufficient permissions for this property.",
            )
        body = await request.json()
        dims = [d["name"] for d in body.get("dimensions", [])]
        mets = [m["name"] for m in body.get("metrics", [])]
        for d in dims:
            if d not in DIMENSIONS:
                raise ApiError(400, "INVALID_ARGUMENT", f"Field {d} is not a valid dimension.")
        for m in mets:
            if m not in REVENUE | COUNTS:
                raise ApiError(400, "INVALID_ARGUMENT", f"Field {m} is not a valid metric.")
        if not mets:
            raise ApiError(400, "INVALID_ARGUMENT", "At least one metric is required.")
        limit = int(body.get("limit", 10_000))
        offset = int(body.get("offset", 0))
        if not 1 <= limit <= MAX_LIMIT:
            raise ApiError(400, "INVALID_ARGUMENT", f"limit must be between 1 and {MAX_LIMIT}.")
        today = core.env.clock.today
        ranges = body.get("dateRanges") or [{"startDate": "28daysAgo", "endDate": "yesterday"}]
        vals = core.values()
        cfg = core.env.config
        # A count KPI (D185): the KPI itself is the conversions count; no revenue tracked.
        count_kpi = core.env.count_kpi
        arrived = core.observed()  # gaps and unsettled days: no row at all
        groups: dict[tuple, list[int]] = {}
        for r in ranges:
            a, b = parse_date(r["startDate"], today), parse_date(r["endDate"], today)
            lo = max(0, core.day_of(a))
            hi = min(core.available_days() - 1, core.day_of(b))
            for day in range(lo, hi + 1):
                if count_kpi:
                    counts = np.rint(np.maximum(vals[day], 0.0)).astype(np.int64)
                else:
                    counts = np.bincount([o.geo for o in core.orders(day)], minlength=len(cfg.geos))
                d = cfg.start_date + timedelta(days=day)
                for g, geo in enumerate(cfg.geos):
                    if not arrived[day, g]:
                        continue
                    cents = 0 if count_kpi else int(to_cents(vals[day, g]))
                    empty = counts[g] <= 0 if count_kpi else cents <= 0
                    if empty and not body.get("keepEmptyRows"):
                        continue
                    cc, _ = split_geo_id(geo.geo_id)
                    dv = {
                        "date": d.strftime("%Y%m%d"),
                        "region": geo.name,
                        "country": COUNTRY_NAMES.get(cc, cc),
                        "countryId": cc,
                    }
                    k = tuple(dv[x] for x in dims)
                    acc = groups.setdefault(k, [0, 0])
                    acc[0] += cents
                    acc[1] += int(counts[g])
        rows = []
        for k in sorted(groups):
            cents, n = groups[k]
            mv = [f"{cents / 100:.2f}" if m in REVENUE else str(n) for m in mets]
            rows.append(
                {
                    "dimensionValues": [{"value": v} for v in k],
                    "metricValues": [{"value": v} for v in mv],
                }
            )
        out: dict[str, Any] = {
            "dimensionHeaders": [{"name": d} for d in dims],
            "metricHeaders": [
                {"name": m, "type": "TYPE_CURRENCY" if m in REVENUE else "TYPE_INTEGER"}
                for m in mets
            ],
            "rows": rows[offset : offset + limit],
            "rowCount": len(rows),
            "metadata": {"currencyCode": core.currency, "timeZone": core.env.brand.timezone},
            "kind": "analyticsData#runReport",
        }
        if not out["rows"]:
            del out["rows"]
        return out

    return app
