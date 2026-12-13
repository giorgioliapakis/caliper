"""The input data contract: what a company provides so Caliper can measure (D110).

Caliper doesn't pull from ad platforms or build a warehouse. The company's own
coding agent, which can see its systems, writes these tables in this shape;
`caliper data validate` checks them and `caliper data load` freezes them into a
snapshot that readiness, plans and fits run on.

A dataset is a directory (or a Postgres schema) with a `dataset.yaml`
manifest and one file (or table) per table below, as Parquet or CSV:

| table | key | required |
|---|---|---|
| `media_daily` | date, geo_id, channel_id | yes |
| `kpi_daily` | date, geo_id, kpi_name | yes |
| `geos` | geo_id | yes |
| `channels` | channel_id | yes |
| `controls_daily` | date, geo_id, control_name | no |
| `experiments` | experiment_id | no |

The company is responsible for everything a pipeline used to do: geo mapping
(platform regions to its own geos), FX (spend converted to the reporting
currency at the transaction-date rate), restatements (only the latest version
of each row), dedupe, and spreading offline flights to days. The validator
catches the symptoms when one of those goes wrong.

Two absences mean different things (D111):
- a missing `media_daily` row is **zero spend**: ad platforms drop zero rows;
- a missing `kpi_daily` row is **unobserved**, never zero sales. A KPI day the
  company knows is wrong (broken tracking) is sent with `observed: false`.
"""

from __future__ import annotations

from datetime import date
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DATA_CONTRACT_VERSION = "1"

#: geo_id for spend the company couldn't place in one of its geos. Kept out
#: of the model's arrays but counted, so readiness can say how much is lost.
UNKNOWN_GEO = "UNKNOWN"
#: geo_id for national-only media (TV, national radio): spread across every
#: geo by population when loaded.
NATIONAL_GEO = "NATIONAL"
RESERVED_GEOS = (UNKNOWN_GEO, NATIONAL_GEO)


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MediaDailyRow(_Row):
    """One channel's delivery in one geo on one day (`media_daily`).

    A missing row means zero spend. Spend is in the reporting currency,
    converted at that day's rate, and is the latest restated figure."""

    date: date
    geo_id: str = Field(
        description="A geos.geo_id, UNKNOWN (couldn't be placed) or NATIONAL (national-only media)"
    )
    channel_id: str = Field(description="A channels.channel_id")
    spend: float = Field(ge=0, description="Reporting currency, finite, >= 0")
    impressions: float | None = Field(default=None, ge=0)
    clicks: float | None = Field(default=None, ge=0)
    reach: float | None = Field(default=None, ge=0)
    currency: str | None = Field(
        default=None,
        description="Optional; if present, must be the manifest's reporting currency on every row",
    )


class KpiDailyRow(_Row):
    """One KPI in one geo on one day (`kpi_daily`).

    A missing row means unobserved, never zero. `observed: false` marks a day
    the company knows is wrong (broken tracking, a dropout); `value` may then
    keep what the source sent, and is ignored."""

    date: date
    geo_id: str = Field(description="A geos.geo_id or UNKNOWN")
    kpi_name: str
    value: float | None = Field(
        default=None, ge=0, description="Required when observed; reporting currency if monetary"
    )
    observed: bool = Field(description="False: the day wasn't really measured; value is ignored")


class GeoRow(_Row):
    """One geo at the brand's geo unit (`geos`). UNKNOWN and NATIONAL are reserved."""

    geo_id: str
    name: str
    population: int = Field(gt=0, description="Spreads national media; scales the model")
    country: str | None = Field(default=None, description="ISO 3166-1 alpha-2")


class ChannelRow(_Row):
    """One media channel (`channels`)."""

    channel_id: str = Field(pattern=r"^[a-z0-9_]+$")
    platform: str | None = Field(
        default=None, description="meta, google, tiktok, ... or null for offline media"
    )
    has_geo: bool = Field(description="False for national-only media, sent with geo_id NATIONAL")
    name: str | None = None
    active_from: date | None = Field(
        default=None,
        description="Optional: the first day the channel was deliberately live. No spend is "
        "expected before it (D195)",
    )
    active_to: date | None = Field(
        default=None,
        description="Optional: the last day the channel was deliberately live (paused or ended "
        "after it). No spend is expected after it, so quiet days after it are a declared pause, "
        "not missing rows: the validator doesn't warn that the channel went dark or ends early "
        "(D195)",
    )


class ControlDailyRow(_Row):
    """A non-media driver (price, promo flag, weather...) by day and geo
    (`controls_daily`). Every control needs every geo and day in the
    complete range."""

    date: date
    geo_id: str
    control_name: str
    value: float


class ExperimentRow(_Row):
    """A past lift study or geo test (`experiments`), for calibration."""

    experiment_id: str
    channel_id: str
    kind: Literal["geo_holdout", "geo_scale", "platform_lift", "go_dark", "other"]
    start_date: date
    end_date: date
    geo_ids: str | None = Field(default=None, description="Treated geos, ';'-separated")
    kpi_name: str
    estimate: float = Field(description="In `unit`")
    ci_low: float | None = None
    ci_high: float | None = None
    ci_level: float | None = Field(default=0.9, gt=0, lt=1)
    unit: Literal["incremental_kpi", "roi", "relative_lift"]
    notes: str | None = None


class KpiDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The kpi_daily.kpi_name to model")
    is_revenue: bool = Field(description="True if value is money in the reporting currency")
    revenue_per_kpi: float | None = Field(
        default=None, gt=0, description="Value of one unit, when the KPI isn't revenue"
    )
    description: str | None = Field(default=None, description="How the company counts it")


class DateRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> DateRange:
        if self.end < self.start:
            raise ValueError("end is before start")
        return self


class DataManifest(BaseModel):
    """`dataset.yaml`: what the tables describe and what the company vouches for."""

    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["1"] = DATA_CONTRACT_VERSION
    brand: str
    reporting_currency: str = Field(pattern=r"^[A-Z]{3}$", description="ISO 4217")
    timezone: str = Field(description="IANA zone the dates are in, e.g. America/New_York")
    kpi: KpiDefinition
    geo_unit: Literal["country", "region", "market", "postcode"]
    complete: DateRange = Field(
        description="Days the company says are complete and settled in every table "
        "(no restatements still to come). Loading uses exactly these days."
    )
    notes: str | None = None

    @field_validator("timezone")
    @classmethod
    def _zone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f"unknown IANA timezone {v!r}") from None
        return v


class TableSpec(BaseModel):
    name: str
    row: type[_Row]
    key: tuple[str, ...]
    required: bool

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def columns(self) -> dict[str, bool]:
        """Column -> required."""
        return {n: f.is_required() for n, f in self.row.model_fields.items()}


TABLES: dict[str, TableSpec] = {
    t.name: t
    for t in (
        TableSpec(
            name="media_daily",
            row=MediaDailyRow,
            key=("date", "geo_id", "channel_id"),
            required=True,
        ),
        TableSpec(
            name="kpi_daily", row=KpiDailyRow, key=("date", "geo_id", "kpi_name"), required=True
        ),
        TableSpec(name="geos", row=GeoRow, key=("geo_id",), required=True),
        TableSpec(name="channels", row=ChannelRow, key=("channel_id",), required=True),
        TableSpec(
            name="controls_daily",
            row=ControlDailyRow,
            key=("date", "geo_id", "control_name"),
            required=False,
        ),
        TableSpec(name="experiments", row=ExperimentRow, key=("experiment_id",), required=False),
    )
}
