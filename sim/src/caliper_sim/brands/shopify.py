"""Simulated Shopify Admin GraphQL API (orders).

`POST /admin/api/{version}/graphql.json` with `X-Shopify-Access-Token`. The
schema is a faithful subset: `shop` and `orders(first, after, query, sortKey,
reverse)` returning an `OrderConnection` with `edges { cursor node }`,
`nodes` and `pageInfo { hasNextPage endCursor ... }`. `first` is capped at 250.
`query` supports `created_at` / `processed_at` comparisons (date-only values
are in the shop's timezone). Throttling returns `THROTTLED` errors with the
`extensions.cost` block. `POST /admin/oauth/access_token` exchanges a code.
"""

from __future__ import annotations

import base64
import re
from datetime import UTC, date, datetime, time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from graphql import GraphQLError, build_schema, graphql_sync

from caliper_sim.brands.kpi import KpiCore, Order
from caliper_sim.platforms.base import Denial
from caliper_sim.platforms.common import form_or_json

MAX_FIRST = 250

SDL = """
scalar DateTime
scalar Decimal
scalar CurrencyCode
scalar CountryCode

enum OrderSortKeys { CREATED_AT PROCESSED_AT ID }
enum OrderDisplayFinancialStatus { PAID PENDING REFUNDED PARTIALLY_REFUNDED AUTHORIZED VOIDED }

type Query {
  shop: Shop!
  orders(first: Int, after: String, last: Int, before: String, query: String,
         sortKey: OrderSortKeys = PROCESSED_AT, reverse: Boolean = false): OrderConnection!
}
type Shop { id: ID! name: String! currencyCode: CurrencyCode! ianaTimezone: String! myshopifyDomain: String! }
type OrderConnection { edges: [OrderEdge!]! nodes: [Order!]! pageInfo: PageInfo! }
type OrderEdge { cursor: String! node: Order! }
type PageInfo { hasNextPage: Boolean! hasPreviousPage: Boolean! startCursor: String endCursor: String }
type MoneyV2 { amount: Decimal! currencyCode: CurrencyCode! }
type MoneyBag { shopMoney: MoneyV2! presentmentMoney: MoneyV2! }
type MailingAddress { province: String provinceCode: String countryCodeV2: CountryCode country: String city: String zip: String }
type Order {
  id: ID! name: String! createdAt: DateTime! processedAt: DateTime!
  currencyCode: CurrencyCode!
  totalPriceSet: MoneyBag! currentTotalPriceSet: MoneyBag! subtotalPriceSet: MoneyBag!
  shippingAddress: MailingAddress billingAddress: MailingAddress
  displayFinancialStatus: OrderDisplayFinancialStatus
  cancelledAt: DateTime test: Boolean!
}
"""
SCHEMA = build_schema(SDL)
FILTER = re.compile(r"(created_at|processed_at):(>=|<=|>|<)?['\"]?([0-9T:\-+.Z]+)['\"]?")


def _cursor(day: int, index: int) -> str:
    return base64.urlsafe_b64encode(f"o:{day}:{index}".encode()).decode().rstrip("=")


def _uncursor(c: str) -> tuple[int, int]:
    try:
        raw = base64.urlsafe_b64decode(c + "=" * (-len(c) % 4)).decode()
        _, d, i = raw.split(":")
        return int(d), int(i)
    except ValueError:
        raise GraphQLError("Invalid cursor for current pagination sort.") from None


class Shopify:
    def __init__(self, core: KpiCore) -> None:
        self.core = core

    def bounds(self, query: str | None) -> tuple[datetime, datetime]:
        lo = datetime(1970, 1, 1, tzinfo=UTC)
        hi = datetime(2200, 1, 1, tzinfo=UTC)
        for _, op, val in FILTER.findall(query or ""):
            if len(val) == 10:
                ts = datetime.combine(date.fromisoformat(val), time(), self.core.tz)
            else:
                ts = datetime.fromisoformat(val.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=self.core.tz)
            if op in (">", ">="):
                lo = max(lo, ts)
            elif op in ("<", "<="):
                hi = min(hi, ts)
            else:
                lo, hi = ts, ts
        return lo, hi

    def node(self, o: Order) -> dict[str, Any]:
        money = {"amount": f"{o.cents / 100:.2f}", "currencyCode": self.core.currency}
        bag = {"shopMoney": money, "presentmentMoney": money}
        addr = self.core.geo_address(o.geo)
        addr.update(country=addr["countryCodeV2"], city=None, zip=None)
        ts = o.created_at.strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "id": f"gid://shopify/Order/{5_000_000_000_000 + o.number}",
            "name": f"#{1001 + o.number}",
            "createdAt": ts,
            "processedAt": ts,
            "currencyCode": self.core.currency,
            "totalPriceSet": bag,
            "currentTotalPriceSet": bag,
            "subtotalPriceSet": bag,
            "shippingAddress": addr,
            "billingAddress": addr,
            "displayFinancialStatus": "PAID",
            "cancelledAt": None,
            "test": False,
        }

    def orders(  # noqa: ANN001
        self, first=None, after=None, last=None, before=None, query=None, reverse=False, **_: Any
    ) -> dict:
        if reverse:
            raise GraphQLError("reverse: true is not supported by the simulator.")
        if last is not None or before is not None:
            raise GraphQLError(
                "Backward pagination (last/before) is not supported by the simulator."
            )
        if first is None:
            raise GraphQLError("you must provide one of first or last")
        if first < 1 or first > MAX_FIRST:
            raise GraphQLError(f"The value of first must be between 1 and {MAX_FIRST}.")
        lo, hi = self.bounds(query)
        n_days = self.core.available_days()
        day, idx = _uncursor(after) if after else (max(0, self.core.local_day(lo) - 1), -1)
        out: list[tuple[str, Order]] = []
        has_next = False
        while day < n_days:
            for o in self.core.orders(day):
                if o.number <= day * 100_000 + idx:
                    continue
                if not lo <= o.created_at <= hi:
                    continue
                if len(out) == first:
                    has_next = True
                    break
                out.append((_cursor(day, o.number - day * 100_000), o))
            if has_next or self.core.day_of(hi.astimezone(self.core.tz).date()) < day:
                break
            day, idx = day + 1, -1
        edges = [{"cursor": c, "node": self.node(o)} for c, o in out]
        return {
            "edges": edges,
            "nodes": [e["node"] for e in edges],
            "pageInfo": {
                "hasNextPage": has_next,
                "hasPreviousPage": after is not None,
                "startCursor": edges[0]["cursor"] if edges else None,
                "endCursor": edges[-1]["cursor"] if edges else None,
            },
        }

    def shop(self) -> dict[str, Any]:
        b = self.core.env.brand
        return {
            "id": f"gid://shopify/Shop/{self.core.property_id}",
            "name": b.name,
            "currencyCode": self.core.currency,
            "ianaTimezone": b.timezone,
            "myshopifyDomain": f"{b.brand_id.replace('_', '-')}-sim.myshopify.com",
        }


def create_app(core: KpiCore) -> FastAPI:
    app = FastAPI(title="Simulated Shopify Admin API", docs_url=None, redoc_url=None)
    shop = Shopify(core)

    def cost(requested: int = 52) -> dict[str, Any]:
        return {
            "cost": {
                "requestedQueryCost": requested,
                "actualQueryCost": requested,
                "throttleStatus": {
                    "maximumAvailable": 2000.0,
                    "currentlyAvailable": 2000 - requested,
                    "restoreRate": 100.0,
                },
            }
        }

    @app.post("/admin/oauth/access_token")
    async def oauth(request: Request) -> JSONResponse:
        body = await form_or_json(request)
        if not core.tokens.check_client(body.get("client_id"), body.get("client_secret")):
            return JSONResponse(
                {"error": "invalid_request", "error_description": "Invalid client"}, 400
            )
        tok = core.tokens.exchange_code(str(body.get("code", "")))
        if tok is None:
            return JSONResponse(
                {
                    "error": "invalid_request",
                    "error_description": "The authorization code was not found or was already used",
                },
                400,
            )
        return JSONResponse(
            {"access_token": tok.access_token, "scope": ",".join(sorted(tok.scopes))}
        )

    @app.post("/admin/api/{version}/graphql.json")
    async def gql(version: str, request: Request) -> JSONResponse:
        token = request.headers.get("x-shopify-access-token")
        _, refusal = core.guard(token, is_report=True)
        if refusal is not None:
            if refusal.denial in (
                Denial.TOKEN_MISSING,
                Denial.TOKEN_INVALID,
                Denial.TOKEN_EXPIRED,
                Denial.TOKEN_REVOKED,
            ):
                return JSONResponse(
                    {
                        "errors": "[API] Invalid API key or access token (unrecognized login or wrong password)"
                    },
                    401,
                )
            if refusal.denial == Denial.PERMISSION:
                return JSONResponse(
                    {
                        "errors": [
                            {
                                "message": "Access denied for orders field. Required access: "
                                "`read_orders` access scope.",
                                "extensions": {"code": "ACCESS_DENIED"},
                            }
                        ],
                        "extensions": cost(),
                    }
                )
            if refusal.denial == Denial.RATE_LIMIT:
                return JSONResponse(
                    {
                        "errors": [{"message": "Throttled", "extensions": {"code": "THROTTLED"}}],
                        "extensions": cost(2001),
                    }
                )
            return JSONResponse({"errors": "Internal Server Error"}, refusal.status or 503)
        body = await request.json()
        result = graphql_sync(
            SCHEMA,
            body.get("query", ""),
            root_value={"shop": shop.shop, "orders": shop.orders},
            variable_values=body.get("variables"),
            operation_name=body.get("operationName"),
            field_resolver=_resolver,
        )
        out: dict[str, Any] = {}
        if result.errors:
            out["errors"] = [
                {
                    "message": e.message,
                    "locations": [loc._asdict() for loc in e.locations or []],
                    "path": e.path,
                }
                for e in result.errors
            ]
        out["data"] = result.data
        out["extensions"] = cost()
        return JSONResponse(out)

    return app


def _resolver(source: Any, info: Any, **args: Any) -> Any:
    value = (
        source.get(info.field_name)
        if isinstance(source, dict)
        else getattr(source, info.field_name, None)
    )
    return value(**args) if callable(value) else value
