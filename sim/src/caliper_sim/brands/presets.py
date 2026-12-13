"""The four demo brands (brief 7.3): the world generator's presets
(`caliper_sim.worlds.presets.DEMO_BRANDS`) plus the account setup a simulated
brand needs on top (timezone, per-platform account currency and timezone).

- `us_dtc`: US direct-to-consumer, 50 states + DC, digital-heavy.
- `au_brand`: Australian brand, 8 states and territories, national TV plus digital.
- `enterprise`: UK, Canada and Australia; national TV and OOH, digital, retail media.
- `adversarial`: the data can't answer the question (collinear, demand-following spend).

The world is the preset's, except that its calendar starts on `start`
(2025-01-01 by default) so the case catalogue's dates don't depend on each
preset's own start date (D40).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

from pydantic import BaseModel, Field

from caliper.contracts import WorldConfig
from caliper_sim.worlds.presets import DEMO_BRANDS

START = date(2025, 1, 1)


class AccountSetup(BaseModel):
    """An ad account (or KPI source) as the brand set it up."""

    currency: str | None = Field(default=None, description="None: the world currency")
    timezone: str | None = Field(default=None, description="None: the brand timezone")


class Brand(BaseModel):
    brand_id: str
    name: str
    timezone: str = Field(description="The brand's local day; world dates are in this zone")
    world: WorldConfig
    accounts: dict[str, AccountSetup] = Field(default_factory=dict)

    def account(self, platform: str) -> AccountSetup:
        return self.accounts.get(platform, AccountSetup())


def world(name: str, *, n_days: int, seed: int, start: date | None = START) -> WorldConfig:
    """A demo world preset, its calendar moved to `start` (None keeps the preset's)."""
    cfg = DEMO_BRANDS[name](seed=seed, n_days=n_days)
    if start is None or start == cfg.start_date:
        return cfg
    return WorldConfig.model_validate({**cfg.model_dump(), "start_date": start})


def us_dtc(n_days: int = 365, seed: int = 0, start: date | None = START) -> Brand:
    return Brand(
        brand_id="us_dtc",
        name="Northwind Goods",
        timezone="America/New_York",
        world=world("us_dtc", n_days=n_days, seed=seed, start=start),
    )


def au_brand(n_days: int = 365, seed: int = 0, start: date | None = START) -> Brand:
    return Brand(
        brand_id="au_brand",
        name="Wattle & Co",
        timezone="Australia/Sydney",
        world=world("au_brand", n_days=n_days, seed=seed, start=start),
    )


def enterprise(n_days: int = 365, seed: int = 0, start: date | None = START) -> Brand:
    return Brand(
        brand_id="enterprise",
        name="Globex Retail",
        timezone="Europe/London",
        world=world("enterprise", n_days=n_days, seed=seed, start=start),
        accounts={"meta": AccountSetup(currency="USD"), "google": AccountSetup(currency="USD")},
    )


def adversarial(n_days: int = 365, seed: int = 0, start: date | None = START) -> Brand:
    return Brand(
        brand_id="adversarial",
        name="Hard Case Inc",
        timezone="UTC",
        world=world("adversarial", n_days=n_days, seed=seed, start=start),
    )


PRESETS: dict[str, Callable[..., Brand]] = {
    "us_dtc": us_dtc,
    "au_brand": au_brand,
    "enterprise": enterprise,
    "adversarial": adversarial,
}


def preset(name: str, **kwargs: object) -> Brand:
    try:
        return PRESETS[name](**kwargs)
    except KeyError:
        raise ValueError(f"unknown brand preset {name!r}; choose from {sorted(PRESETS)}") from None
