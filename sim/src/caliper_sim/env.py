"""A simulated environment: one brand's world, its clock, and every
simulated platform and KPI source that serves it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from caliper.contracts import WorldConfig
from caliper_sim.backend import SimulatedWorldBackend, WorldBackend
from caliper_sim.brands.presets import Brand
from caliper_sim.chaos import Chaos
from caliper_sim.delivery import Cube
from caliper_sim.geo import GeoCrosswalk

PLATFORMS = ("meta", "google", "tiktok")
KPI_SOURCES = ("shopify", "ga4", "stripe")
#: KPI sources whose records carry money (orders, charges): they can't report a count KPI.
MONEY_ONLY_SOURCES = ("shopify", "stripe")


class CountKpiUnsupportedError(ValueError):
    def __init__(self, cfg: WorldConfig, source: str) -> None:
        super().__init__(
            f"world {cfg.world_id!r} has a count KPI ({cfg.kpi_name!r}, kpi_is_revenue=False); "
            f"the simulated {source} reports money only (orders, charges), so it doesn't serve "
            "count KPIs; GA4 reports them as conversions (D44, D185)"
        )


@dataclass
class SimClock:
    """The simulated "today". Data exists for days before it; writes take effect from it."""

    today: date

    def set(self, d: date) -> None:
        self.today = d

    def advance(self, days: int = 1) -> None:
        self.today += timedelta(days=days)


class SimEnv:
    def __init__(
        self,
        brand: Brand,
        backend: WorldBackend | None = None,
        chaos: dict[str, Chaos] | None = None,
        today: date | None = None,
    ) -> None:
        from caliper_sim.brands.kpi import KpiCore
        from caliper_sim.platforms.google_ads import GoogleAdsCore
        from caliper_sim.platforms.meta import MetaCore
        from caliper_sim.platforms.tiktok import TikTokCore

        self.brand = brand
        self.backend: WorldBackend = backend or SimulatedWorldBackend(brand.world)
        cfg = self.config
        #: A count KPI (signups, installs, leads...): GA4 reports it as conversions;
        #: Shopify and Stripe model money and refuse it (D44, amended by D185).
        self.count_kpi = not cfg.kpi_is_revenue
        self.clock = SimClock(today or cfg.start_date + timedelta(days=cfg.n_days))
        self.crosswalk = GeoCrosswalk(cfg)
        chaos = dict(chaos or {})
        unknown = set(chaos) - set(PLATFORMS) - set(KPI_SOURCES)
        if unknown:
            raise ValueError(f"chaos for unknown platforms {sorted(unknown)}")
        self.meta = MetaCore(self, chaos.get("meta"))
        self.google = GoogleAdsCore(self, chaos.get("google"))
        self.tiktok = TikTokCore(self, chaos.get("tiktok"))
        self.shopify = KpiCore(self, "shopify", chaos.get("shopify"))
        self.ga4 = KpiCore(self, "ga4", chaos.get("ga4"))
        self.stripe = KpiCore(self, "stripe", chaos.get("stripe"))
        self._cube: tuple[int, Cube] | None = None

    @property
    def config(self) -> WorldConfig:
        return self.backend.config

    def platform(self, name: str):  # noqa: ANN201 - returns a PlatformCore or KpiCore
        if self.count_kpi and name in MONEY_ONLY_SOURCES:
            raise CountKpiUnsupportedError(self.config, name)
        return {
            "meta": self.meta,
            "google": self.google,
            "tiktok": self.tiktok,
            "shopify": self.shopify,
            "ga4": self.ga4,
            "stripe": self.stripe,
        }[name]

    def cube(self) -> Cube:
        v = self.backend.version
        if self._cube is None or self._cube[0] != v:
            self._cube = (v, Cube.from_world(self.backend.world))
        return self._cube[1]

    def day_index(self, d: date) -> int:
        return (d - self.config.start_date).days
