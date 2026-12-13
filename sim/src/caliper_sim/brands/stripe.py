"""Simulated Stripe charges list (`GET /v1/charges`).

Newest first, `limit` 1–100, `starting_after` cursor, `created[gte|gt|lte|lt]`
filters (Unix seconds). Bearer auth. Errors use Stripe's
`{"error": {"type", "code", "message"}}` shape.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from caliper_sim.brands.kpi import KpiCore, Order
from caliper_sim.platforms.base import Denial
from caliper_sim.platforms.common import bearer

MAX_LIMIT = 100


class StripeError(Exception):
    def __init__(self, http: int, type_: str, message: str, code: str | None = None) -> None:
        self.http, self.type, self.message, self.code = http, type_, message, code


def charge_id(o: Order) -> str:
    return f"ch_SIM{o.number:014d}"


def create_app(core: KpiCore) -> FastAPI:
    app = FastAPI(title="Simulated Stripe API", docs_url=None, redoc_url=None)

    @app.exception_handler(StripeError)
    async def _err(_: Request, exc: StripeError) -> JSONResponse:
        err: dict[str, Any] = {"type": exc.type, "message": exc.message}
        if exc.code:
            err["code"] = exc.code
        return JSONResponse({"error": err}, status_code=exc.http)

    def charge(o: Order) -> dict[str, Any]:
        addr = core.geo_address(o.geo)
        return {
            "id": charge_id(o),
            "object": "charge",
            "amount": o.cents,
            "amount_captured": o.cents,
            "amount_refunded": 0,
            "currency": core.currency.lower(),
            "created": int(o.created_at.timestamp()),
            "status": "succeeded",
            "paid": True,
            "captured": True,
            "refunded": False,
            "livemode": False,
            "billing_details": {
                "address": {
                    "state": addr["provinceCode"],
                    "country": addr["countryCodeV2"],
                    "postal_code": None,
                    "city": None,
                }
            },
            "metadata": {"sim_order": str(o.number)},
        }

    @app.get("/v1/charges")
    def charges(request: Request) -> dict[str, Any]:
        _, refusal = core.guard(bearer(request), is_report=True)
        if refusal is not None:
            if refusal.denial in (
                Denial.TOKEN_MISSING,
                Denial.TOKEN_INVALID,
                Denial.TOKEN_EXPIRED,
                Denial.TOKEN_REVOKED,
            ):
                raise StripeError(
                    401, "invalid_request_error", "Invalid API Key provided: SIM-****"
                )
            if refusal.denial == Denial.PERMISSION:
                raise StripeError(
                    403,
                    "invalid_request_error",
                    "The provided key does not have the required permissions for this endpoint. "
                    "Having the 'rak_charge_read' permission would allow this request to continue.",
                )
            if refusal.denial == Denial.RATE_LIMIT:
                raise StripeError(
                    429,
                    "invalid_request_error",
                    "Request rate limit exceeded. Learn more about rate limits here "
                    "https://stripe.com/docs/rate-limits.",
                    "rate_limit",
                )
            raise StripeError(refusal.status or 500, "api_error", "An unknown error occurred.")
        q = request.query_params
        try:
            limit = int(q.get("limit", 10))
        except ValueError:
            raise StripeError(400, "invalid_request_error", "Invalid integer: limit") from None
        if not 1 <= limit <= MAX_LIMIT:
            raise StripeError(
                400,
                "invalid_request_error",
                f"This value must be greater than or equal to 1 and less than or equal to {MAX_LIMIT}.",
                "parameter_invalid_integer",
            )
        lo, hi = -(2**62), 2**62
        for op, f in (("gte", 0), ("gt", 1), ("lte", 0), ("lt", -1)):
            v = q.get(f"created[{op}]")
            if v is not None:
                if op.startswith("g"):
                    lo = max(lo, int(v) + f)
                else:
                    hi = min(hi, int(v) + f)
        after = q.get("starting_after")
        after_num = None
        if after:
            if not after.startswith("ch_SIM"):
                raise StripeError(
                    404, "invalid_request_error", f"No such charge: '{after}'", "resource_missing"
                )
            after_num = int(after.removeprefix("ch_SIM"))
        start_day = core.available_days() - 1
        if hi < 2**62:
            start_day = min(start_day, core.local_day(datetime.fromtimestamp(hi, UTC)) + 1)
        if after_num is not None:
            start_day = min(start_day, after_num // 100_000)
        out: list[dict[str, Any]] = []
        has_more = False
        day = start_day
        while day >= 0 and not has_more:
            for o in reversed(core.orders(day)):
                if after_num is not None and o.number >= after_num:
                    continue
                ts = int(o.created_at.timestamp())
                if not lo <= ts <= hi:
                    continue
                if len(out) == limit:
                    has_more = True
                    break
                out.append(charge(o))
            if lo > -(2**62) and day < core.local_day(datetime.fromtimestamp(lo, UTC)) - 1:
                break
            day -= 1
        return {"object": "list", "data": out, "has_more": has_more, "url": "/v1/charges"}

    return app
