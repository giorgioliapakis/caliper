"""Deterministic daily FX rates and timezone offsets for the simulators.

Rates are synthetic (a base rate per currency against USD with a slow
deterministic wobble), published by every simulator so a connector can build
`dim_fx` and convert at the transaction date.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from caliper_sim.chaos import unit_hash

USD_PER_UNIT_INVERSE = {  # units of currency per 1 USD
    "USD": 1.0,
    "AUD": 1.52,
    "NZD": 1.66,
    "CAD": 1.37,
    "EUR": 0.92,
    "GBP": 0.79,
    "JPY": 150.0,
}


def _per_usd(currency: str, d: date) -> float:
    if currency == "USD":
        return 1.0
    base = USD_PER_UNIT_INVERSE[currency]
    phase = unit_hash("fx", currency) * 2 * math.pi
    return base * (1 + 0.02 * math.sin(2 * math.pi * d.toordinal() / 90 + phase))


def rate(d: date, from_currency: str, to_currency: str) -> float:
    """Units of `to_currency` per one unit of `from_currency` on day `d` (6 dp)."""
    if from_currency == to_currency:
        return 1.0
    return round(_per_usd(to_currency, d) / _per_usd(from_currency, d), 6)


def utc_offset_hours(tz: str, on: date) -> float:
    off = datetime.combine(on, time(12), ZoneInfo(tz)).utcoffset()
    return 0.0 if off is None else off.total_seconds() / 3600
