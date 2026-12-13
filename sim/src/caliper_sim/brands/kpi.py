"""KPI sources backed by the world's `kpi` table (the reported `value`).

Orders are generated deterministically per (day, geo): the day's reported KPI
in cents is split across a handful of orders with largest-remainder rounding,
so summing a source's orders by local day and geo gives the world KPI back to
the cent. Times are spread across the brand's local day and published in UTC
(as Shopify and Stripe do), so a connector has to convert to the shop's
timezone to get the day right.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from caliper_sim.chaos import Chaos, int_hash
from caliper_sim.delivery import allocate, to_cents
from caliper_sim.geo import split_geo_id
from caliper_sim.platforms.base import Guarded

if TYPE_CHECKING:
    from caliper_sim.env import SimEnv

AVERAGE_ORDER_VALUE = 85.0
MAX_ORDERS_PER_GEO_DAY = 60

SCOPES = {
    "shopify": ("read_orders", "write_orders"),
    "ga4": ("https://www.googleapis.com/auth/analytics.readonly", "analytics.edit"),
    "stripe": ("charges_read", "charges_write"),
}


@dataclass(frozen=True)
class Order:
    number: int
    day: int
    geo: int
    created_at: datetime  # UTC
    cents: int


class KpiCore(Guarded):
    def __init__(self, env: SimEnv, platform: str, chaos: Chaos | None = None) -> None:
        self.platform = platform
        self.read_scope, self.write_scope = SCOPES[platform]
        super().__init__(chaos)
        self.env = env
        self.property_id = str(
            10**8 + int_hash(env.config.world_id, platform, "property", mod=10**8)
        )
        self._values: tuple[int, np.ndarray] | None = None
        self._day_orders = lru_cache(maxsize=256)(self._orders_uncached)
        self._orders_version = -1

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.env.brand.timezone)

    @property
    def currency(self) -> str:
        return self.env.config.currency

    def values(self) -> np.ndarray:
        """Reported KPI [day, geo], with chaos dropouts applied."""
        v = self.env.backend.version
        if self._values is None or self._values[0] != v:
            cfg = self.env.config
            geo_ids = [g.geo_id for g in cfg.geos]
            out = np.zeros((cfg.n_days, len(geo_ids)))
            t = self.env.backend.world.kpi
            if t.num_rows:
                d = pc.days_between(pa.scalar(cfg.start_date, pa.date32()), t["date"]).to_numpy(
                    zero_copy_only=False
                )
                g = pc.index_in(t["geo_id"], value_set=pa.array(geo_ids)).to_numpy(
                    zero_copy_only=False
                )
                ok = (d >= 0) & (d < cfg.n_days) & ~np.isnan(g.astype(float))
                vals = t["value"].to_numpy(zero_copy_only=False).astype(np.float64)
                np.add.at(out, (d[ok].astype(int), g[ok].astype(int)), vals[ok])
            if dz := self.chaos.kpi_dropout:
                lo = (dz.start - cfg.start_date).days
                for gid in dz.geo_ids:
                    if gid in geo_ids:
                        out[max(0, lo) : max(0, lo + dz.days), geo_ids.index(gid)] = 0.0
            self._values = (v, out)
        return self._values[1]

    def observed(self) -> np.ndarray:
        """Whether the KPI has arrived [day, geo]: False in the world's tracking gaps
        (`kpi_gaps`, as the `stages` table marks them) and on days the KPI stage
        hasn't settled by today (`report_lag_days`), so sources leave those rows
        out rather than report a zero (world version 2)."""
        cfg = self.env.config
        geo_ids = [g.geo_id for g in cfg.geos]
        out = np.ones((cfg.n_days, len(geo_ids)), dtype=bool)
        for gap in cfg.kpi_gaps:
            # As the engine reads them: None means every stage or geo, a list
            # (even empty) only those listed.
            if gap.stages is not None and cfg.kpi_name not in gap.stages:
                continue
            for gid in geo_ids if gap.geo_ids is None else gap.geo_ids:
                out[gap.start_day : gap.start_day + gap.days, geo_ids.index(gid)] = False
        if cfg.funnel is not None:
            lag = next(s.report_lag_days for s in cfg.funnel.stages if s.name == cfg.kpi_name)
            if lag:
                # Settled by today: days before today - lag, measured on the
                # calendar (not clamped to the world's end, so the last days
                # arrive once the clock passes them by the lag).
                today = (self.env.clock.today - cfg.start_date).days
                out[max(0, today - lag) :] = False
        return out

    def available_days(self) -> int:
        today = (self.env.clock.today - self.env.config.start_date).days
        return max(0, min(self.env.config.n_days, today))

    def orders(self, day: int) -> list[Order]:
        if self._orders_version != self.env.backend.version:
            self._day_orders.cache_clear()
            self._orders_version = self.env.backend.version
        if not 0 <= day < self.available_days():
            return []  # checked outside the cache: the clock moves independently
        return self._day_orders(day)

    def _orders_uncached(self, day: int) -> list[Order]:
        vals = self.values()[day]
        local = datetime.combine(
            self.env.config.start_date + timedelta(days=day), datetime.min.time()
        )
        out: list[tuple[int, int, int, int]] = []
        for g, value in enumerate(vals):
            cents = int(to_cents(value))
            if cents <= 0:
                continue
            n = int(np.clip(round(value / AVERAGE_ORDER_VALUE), 1, MAX_ORDERS_PER_GEO_DAY))
            rng = np.random.default_rng([self.env.config.seed, day, g, 7])
            amounts = allocate(np.array(cents), rng.gamma(2.0, size=n))
            secs = np.sort(rng.integers(0, 86400, size=n))
            out.extend(
                (int(s), g, k, int(a)) for k, (s, a) in enumerate(zip(secs, amounts, strict=True))
            )
        out.sort()
        tz = self.tz
        return [
            Order(
                number=day * 100_000 + i,
                day=day,
                geo=g,
                created_at=(local + timedelta(seconds=s)).replace(tzinfo=tz).astimezone(UTC),
                cents=a,
            )
            for i, (s, g, _, a) in enumerate(out)
        ]

    def local_day(self, ts: datetime) -> int:
        return (ts.astimezone(self.tz).date() - self.env.config.start_date).days

    def geo_address(self, geo: int) -> dict[str, str]:
        gid = self.env.config.geos[geo].geo_id
        country, region = split_geo_id(gid)
        return {
            "province": self.env.config.geos[geo].name,
            "provinceCode": region,
            "countryCodeV2": country,
        }

    def day_of(self, d: date) -> int:
        return (d - self.env.config.start_date).days
