"""Synthetic worlds: brands with known truth (brief sections 7.1 and 7.6).

A `WorldConfig` fully determines a world. The generator (Rust, `engine/worlds`)
turns a config plus a list of `Intervention`s into daily data and the truth
behind it. Same config and seed give identical output, and noise uses common
random numbers: an intervention changes only the causal parts of the KPI, so
"world with test" minus "world without test" is the true incremental effect.

Simulated ad platforms (`sim/`) serve the media data, and geo exclusions they
accept become interventions.

World version 2 (D180) adds what business models beyond e-commerce need:
funnel stages with count observation noise, lags and cohort revenue
(`funnel`), word of mouth (`funnel.organic`), media that create brand-search
queries (`halos`), two-sided markets (`marketplace`), direct effects on later
stages (`WorldChannel.stage_roi`), privacy-limited platform reporting
(`WorldChannel.reporting`), KPI tracking gaps (`kpi_gaps`) and local flights
(`geo_on_prob` in a spend policy). They need `world_version: "2"`; version 1
configs, and their hashes, are unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# --- portable hashes (D653) -------------------------------------------------------------------
#
# The platform's libm (exp, pow, log) and SIMD sums differ in the last bit between macOS
# arm64 and Linux x86-64, so a hash of raw floats names the same world differently on the
# two. `portable_hash` hashes the same structure with every float written to
# `PORTABLE_DIGITS` significant digits, and anything smaller in size than `PORTABLE_ZERO`
# written as zero (a cancellation that leaves 1e-17 on one machine and 0 on the other).
# Integers, strings, booleans, None, keys and list lengths stay exact. A last-bit drift
# changes a rounded value only when it straddles a rounding boundary (about 1e-15 against a
# 1e-6 grid: one value in a billion); a real change to a generator (a new draw, a changed
# formula, another RNG stream) moves values in their first digits and changes the hash.

#: significant digits kept of every float by the portable hash
PORTABLE_DIGITS = 6
#: a float smaller in size than this is written as zero by the portable hash
PORTABLE_ZERO = 1e-9


def portable_float(x: float) -> str:
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if abs(x) < PORTABLE_ZERO:
        return "0"
    return f"{x:.{PORTABLE_DIGITS - 1}e}"


def portable_value(x: Any) -> Any:
    """`x` (JSON-like, numpy scalars and arrays allowed) with every float replaced by its
    `portable_float` string and every dict's keys sorted."""
    if isinstance(x, dict):
        return {str(k): portable_value(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, list | tuple):
        return [portable_value(v) for v in x]
    if x is None or isinstance(x, bool | str):
        return x
    if isinstance(x, int):
        return x
    if hasattr(x, "tolist"):  # numpy arrays and scalars
        return portable_value(x.tolist())
    if isinstance(x, float):
        return {"f": portable_float(x)}
    raise TypeError(f"can't hash a {type(x).__name__} portably")


def portable_hash(x: Any) -> str:
    body = json.dumps(portable_value(x), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


class WorldAdstock(BaseModel):
    """True carryover. Params by family:
    geometric {decay}; weibull_cdf/weibull_pdf {shape, scale}; delayed {decay, peak};
    none {}. `max_lag` caps the carryover window in days."""

    family: Literal["geometric", "weibull_cdf", "weibull_pdf", "delayed", "none"] = "geometric"
    params: dict[str, float] = Field(default_factory=lambda: {"decay": 0.6})
    max_lag: int = Field(default=14, ge=0, le=365)


class WorldSaturation(BaseModel):
    """True diminishing returns, applied to adstocked exposure per geo.
    hill {half_sat, slope, range_gamma?, times_exposure?}; tanh {scale}; logistic {k, x0};
    michaelis_menten {km}; piecewise_linear {knots: list as k0,k1,..., slopes: s0,s1,...};
    none {}.
    `half_sat`, `scale`, `km`, `x0` are in units of the geo's mean daily exposure.
    Hill extras (siMMMulator/Robyn style): `range_gamma` puts the half-saturation point
    that fraction of the way through the geo's planned exposure range, and
    `times_exposure: 1` makes the response exposure * hill(exposure)."""

    family: Literal["hill", "tanh", "logistic", "michaelis_menten", "piecewise_linear", "none"] = (
        "hill"
    )
    params: dict[str, float] = Field(default_factory=lambda: {"half_sat": 1.0, "slope": 1.0})


class SpendPolicy(BaseModel):
    """How the brand sets daily spend.
    random_flights {on_prob, mean_flight_days, flight_days?, level_sd, normal_levels?};
    calendar {burst, noise_sd} (always-on with seasonal bursts); demand_following
    {elasticity, noise_sd} (spend tracks the baseline, the classic confounder);
    budget_capped {cap_multiple, elasticity, noise_sd} (auto-bidding that hits a daily cap).
    Every policy also takes `persistence` (AR(1) coefficient of its random driver),
    `geo_heterogeneity` and `geo_jitter` (how unevenly spend is split across geos).
    World version 2: `geo_on_prob` and `geo_flight_days` give each geo its own on/off
    flights (local media; national spend is kept and shifted to the geos that are on);
    `end_day` (exclusive) ends the flight, so `mean_daily_spend` is the mean from
    `launch_day` to it; `growth_per_year` grows the plan by that share a year,
    compounded daily (a brand scaling its budget)."""

    kind: Literal["random_flights", "calendar", "demand_following", "budget_capped"] = "calendar"
    params: dict[str, float] = Field(default_factory=dict)


class PlatformReporting(BaseModel):
    """Platform-attributed first-stage conversions under privacy limits: the platform
    sees `coverage` of the channel's true incremental conversions (consent, modelled
    gaps) and claims `organic_credit` of the baseline conversions among people it
    reached (view-through, last touch). Counts are Poisson; a geo-day below `threshold`
    is reported as 0 (crowd anonymity)."""

    coverage: float = Field(ge=0, le=5)
    organic_credit: float = Field(default=0.0, ge=0, le=1)
    threshold: float = Field(default=0.0, ge=0)


class WorldChannel(BaseModel):
    channel_id: str = Field(pattern=r"^[a-z0-9_]+$")
    platform: Literal[
        "meta",
        "google",
        "tiktok",
        "microsoft",
        "snap",
        "pinterest",
        "linkedin",
        "amazon",
        "reddit",
        "offline",
    ]
    has_geo: bool = Field(default=True, description="False for national-only media (e.g. TV)")
    mean_daily_spend: float = Field(
        gt=0, description="National mean daily spend, reporting currency"
    )
    cpm: float = Field(default=10.0, gt=0, description="Cost per 1,000 impressions")
    ctr: float = Field(default=0.01, ge=0, le=1)
    spend_policy: SpendPolicy = Field(default_factory=SpendPolicy)
    adstock: WorldAdstock = Field(default_factory=WorldAdstock)
    saturation: WorldSaturation = Field(default_factory=WorldSaturation)
    true_roi: float = Field(
        ge=0,
        description="Average ROI over the history with no interventions; sets the effect scale",
    )
    launch_day: int = Field(default=0, ge=0, description="Day the channel starts (channel launch)")
    effect_noise_sd: float = Field(
        default=0.0,
        ge=0,
        description="Day-to-day noise in the channel's response (sd of a mean-one log-normal "
        "multiplier per geo and day), e.g. siMMMulator's noisy conversion rates",
    )
    cpm_noise_sd: float = Field(
        default=0.05,
        ge=0,
        description="Day-to-day noise in the realised CPM (sd of a mean-one log-normal "
        "multiplier per geo and day), e.g. siMMMulator's std_noisy_cpm_cpc",
    )
    ctr_noise_sd: float = Field(
        default=0.1,
        ge=0,
        description="Day-to-day noise in the realised CTR (sd of a mean-one log-normal "
        "multiplier per geo and day)",
    )
    stage_roi: dict[str, float] = Field(
        default_factory=dict,
        description="World version 2: direct effect on later funnel stages, as planned-world "
        "incremental units of that stage per unit of spend, on top of what flows through "
        "(e.g. retargeting that lifts signup-to-paid conversion)",
    )
    side: Literal["demand", "supply"] = Field(
        default="demand", description="World version 2: the side of a marketplace it moves"
    )
    reporting: PlatformReporting | None = Field(
        default=None,
        description="World version 2: what the ad platform reports as its conversions",
    )
    geo_ids: list[str] | None = Field(
        default=None,
        min_length=1,
        description="World version 2: a geo channel bought in these geos only (one "
        "city's billboards); None: every geo",
    )
    response_policy: SpendPolicy | None = Field(
        default=None,
        description="World version 2: resolve the response (each geo's exposure "
        "normalisation, the curve and the effect scale) on the plan this spend policy "
        "gives, without halos, instead of the channel's own plan, so a study can change how "
        "spend is planned with the response curves fixed; true_roi then holds on that "
        "reference plan. None: the channel's own plan",
    )


class WorldGeo(BaseModel):
    geo_id: str
    name: str
    population: int = Field(gt=0)


class Correlation(BaseModel):
    """Channels whose spend moves together (collinearity)."""

    channels: list[str] = Field(min_length=2)
    rho: float = Field(ge=-1, le=1)


class Baseline(BaseModel):
    """KPI without media, per capita per day, then scaled by population."""

    level_per_capita: float = Field(default=0.002, gt=0)
    trend_per_year: float = Field(default=0.05, description="Fractional growth per year")
    weekly_amplitude: float = Field(default=0.1, ge=0)
    yearly_amplitude: float = Field(default=0.2, ge=0)
    yearly_peak_day: float = Field(
        default=335.0,
        ge=1,
        le=366,
        description="Day of the year (1-366) when the yearly cycle peaks; 335 is about 1 Dec",
    )
    noise_sd: float = Field(default=0.05, ge=0, description="Multiplicative log-normal noise")
    geo_heterogeneity: float = Field(
        default=0.2, ge=0, description="Spread of per-geo baseline multipliers"
    )
    normalize_geo_multipliers: bool = Field(
        default=False,
        description="Rescale the per-geo multipliers to a population-weighted mean of 1, so "
        "level_per_capita is the national level even with few geos (world version 2)",
    )
    yearly_peak_drift_per_year: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description="Days per year the yearly peak moves (a season that shifts, D701); 0 fixed",
    )
    yearly_amplitude_change_per_year: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description="Change per year of the yearly amplitude as a fraction of its starting "
        "size (linear), floored at zero (a "
        "season that grows or fades, D701); 0 fixed",
    )


class Promo(BaseModel):
    start_day: int = Field(ge=0)
    days: int = Field(ge=1)
    lift: float = Field(description="Fractional baseline lift during the promo")
    geo_ids: list[str] | None = Field(default=None, description="None means national")


class Break(BaseModel):
    """Something that changes mid-history.
    level_shift: baseline multiplied by (1 + magnitude) from `day`.
    effect_decay: `channel_id` effect multiplied by (1 + magnitude) from `day`.
    tracking_change: reported KPI multiplied by (1 + magnitude) from `day` (truth unchanged).
    `geo_ids` limits a level_shift to those geos (a regional demand change, D703)."""

    kind: Literal["level_shift", "effect_decay", "tracking_change"]
    day: int = Field(ge=0)
    magnitude: float
    channel_id: str | None = None
    geo_ids: list[str] | None = Field(
        default=None,
        description="level_shift only: the geos it applies in (D703); absent: every geo",
    )


class Control(BaseModel):
    """An observed driver. price_index and competitor_spend affect the KPI by `effect`
    per unit; holiday is a 0/1 flag on fixed dates."""

    name: Literal["price_index", "competitor_spend", "holiday", "weather", "gqv"]
    effect: float = 0.0
    observed: bool = Field(default=True, description="False makes it an unobserved confounder")


class StageLag(BaseModel):
    """Delay from entering the previous stage to converting. `geometric` (mean
    `mean_days`, mode 0) or `erlang` (a hump: `shape` geometric delays in a row, a
    discretised negative binomial with mean `mean_days`)."""

    family: Literal["none", "geometric", "erlang"] = "none"
    mean_days: float = Field(default=0.0, ge=0, le=3650)
    shape: int = Field(default=2, ge=1, le=12)


class Retention(BaseModel):
    """Survival of a paying cohort: `early_churn` of it leaves fast (mean 30 days),
    the rest churns at `monthly_churn` per month."""

    early_churn: float = Field(default=0.0, ge=0, lt=1)
    monthly_churn: float = Field(ge=0, lt=1)


class FunnelStage(BaseModel):
    """One stage. The first is driven by baseline, media and word of mouth.
    `conversion` stages after it: `rate` of the previous stage converts, after `lag`.
    A `revenue` stage (last only, in currency): `value` per previous-stage unit, once,
    or monthly per active unit when `retention` is set (cohort revenue).
    `observation`: `none` reports the latent mean (noise in the baseline, as in version
    1), `poisson` or `negative_binomial` (size `dispersion`) report an integer count.
    The last `report_lag_days` days aren't settled: they're marked unobserved."""

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    kind: Literal["conversion", "revenue"] = "conversion"
    unit: Literal["count", "currency"] = "count"
    rate: float = Field(default=1.0, ge=0)
    lag: StageLag = Field(default_factory=StageLag)
    value: float = Field(default=0.0, ge=0)
    retention: Retention | None = None
    observation: Literal["none", "poisson", "negative_binomial"] = "none"
    dispersion: float = Field(default=10.0, gt=0)
    report_lag_days: int = Field(default=0, ge=0)


class Organic(BaseModel):
    """Word of mouth: each `source_stage` unit brings `strength` extra first-stage units,
    after a geometric delay with mean `mean_lag_days` (on expected values, so truth stays
    additive; the loop gain must be below 0.95)."""

    source_stage: str
    strength: float = Field(ge=0)
    mean_lag_days: float = Field(default=30.0, ge=1)


class Funnel(BaseModel):
    """Stages from first touch to revenue. `long_run_days` is the long-run truth's
    horizon: lagged conversions after the last day and each paying unit's revenue
    over its first `long_run_days` days."""

    stages: list[FunnelStage] = Field(min_length=1)
    organic: Organic | None = None
    long_run_days: int = Field(default=1095, ge=0, le=3650)


class Halo(BaseModel):
    """`target` spend (e.g. brand search) follows queries `source` (e.g. TV) creates:
    its delivery is `1 + strength * a_source / xi_source` times what it would be without
    them. The target's truth is its own causal effect; `WorldTruth.halos` reports what
    the source induced."""

    source: str
    target: str
    strength: float = Field(ge=0)


class Marketplace(BaseModel):
    """Two-sided market: first-stage units = demand * (supply / mean planned supply) **
    supply_elasticity, where `side: supply` channels add to supply and make up
    `supply_media_share` of it in the plan. Truth splits the product by Aumann-Shapley
    attribution, so contributions still add up."""

    supply_elasticity: float = Field(ge=0, le=2)
    supply_media_share: float = Field(gt=0, lt=1)


class KpiGap(BaseModel):
    """A tracking gap: these stages (None: all) aren't observed on these days and geos."""

    start_day: int = Field(ge=0)
    days: int = Field(ge=1)
    geo_ids: list[str] | None = None
    stages: list[str] | None = None


#: World version 2 fields, dropped from `canonical_json` at their defaults so version 1
#: hashes don't change.
_DRIFT_BASELINE = ("yearly_peak_drift_per_year", "yearly_amplitude_change_per_year")
_V2_TOP = {"funnel": None, "halos": [], "marketplace": None, "kpi_gaps": []}
_V2_CHANNEL = {
    "stage_roi": {},
    "side": "demand",
    "reporting": None,
    "geo_ids": None,
    "response_policy": None,
}
_V2_POLICY_KEYS = ("geo_on_prob", "geo_flight_days", "end_day", "growth_per_year")


class WorldConfig(BaseModel):
    world_version: Literal["1", "2"] = "1"
    world_id: str
    seed: int = Field(ge=0)
    preset: str | None = Field(default=None, description="e.g. simmmulator, meridian_notebook")
    start_date: date
    n_days: int = Field(ge=28, le=3650)
    kpi_name: str = "revenue"
    kpi_is_revenue: bool = True
    currency: str = "USD"
    geos: list[WorldGeo] = Field(min_length=1)
    channels: list[WorldChannel] = Field(min_length=1)
    correlations: list[Correlation] = Field(default_factory=list)
    baseline: Baseline = Field(default_factory=Baseline)
    promos: list[Promo] = Field(default_factory=list)
    breaks: list[Break] = Field(default_factory=list)
    controls: list[Control] = Field(default_factory=list)
    funnel: Funnel | None = None
    halos: list[Halo] = Field(default_factory=list)
    marketplace: Marketplace | None = None
    kpi_gaps: list[KpiGap] = Field(default_factory=list)

    def uses_v2(self) -> bool:
        data = self.model_dump(mode="json")
        return (
            any(data[k] != v for k, v in _V2_TOP.items())
            or data["baseline"]["normalize_geo_multipliers"]
            or any(ch[k] != v for ch in data["channels"] for k, v in _V2_CHANNEL.items())
            or any(
                k in ch["spend_policy"]["params"]
                for ch in data["channels"]
                for k in _V2_POLICY_KEYS
            )
        )

    @model_validator(mode="after")
    def _references_exist(self) -> WorldConfig:
        ch = {c.channel_id for c in self.channels}
        geos = {g.geo_id for g in self.geos}
        if len(ch) != len(self.channels):
            raise ValueError("channel ids must be unique")
        if len(geos) != len(self.geos):
            raise ValueError("geo ids must be unique")
        for corr in self.correlations:
            if missing := set(corr.channels) - ch:
                raise ValueError(f"correlation references unknown channels {missing}")
        for b in self.breaks:
            if b.channel_id is not None and b.channel_id not in ch:
                raise ValueError(f"break references unknown channel {b.channel_id}")
            if b.geo_ids is not None and b.kind != "level_shift":
                raise ValueError("break geo_ids apply to level_shift only")
            if b.geo_ids and (missing := set(b.geo_ids) - geos):
                raise ValueError(f"break references unknown geos {missing}")
        for p in self.promos:
            if p.geo_ids and (missing := set(p.geo_ids) - geos):
                raise ValueError(f"promo references unknown geos {missing}")
        if self.world_version == "1":
            if self.uses_v2():
                raise ValueError(
                    "funnels, halos, marketplaces, stage effects, platform reporting, KPI gaps, "
                    'local flights and normalized geo multipliers need world_version "2"'
                )
            return self
        stages = [s.name for s in self.funnel.stages] if self.funnel else [self.kpi_name]
        if self.kpi_name not in stages:
            raise ValueError(f"kpi_name {self.kpi_name!r} must be a funnel stage {stages}")
        if self.funnel:
            unit = next(s.unit for s in self.funnel.stages if s.name == self.kpi_name)
            if (unit == "currency") != self.kpi_is_revenue:
                raise ValueError(f"kpi_is_revenue must match stage {self.kpi_name!r}'s unit")
            org = self.funnel.organic
            if org is not None and org.source_stage not in stages:
                raise ValueError(f"organic source_stage {org.source_stage!r} is not a stage")
        for c in self.channels:
            if c.geo_ids is not None and (missing := set(c.geo_ids) - geos):
                raise ValueError(f"channel {c.channel_id}: geo_ids names unknown geos {missing}")
            if c.geo_ids is not None and not c.has_geo:
                raise ValueError(f"channel {c.channel_id}: geo_ids needs has_geo")
            if missing := set(c.stage_roi) - set(stages):
                raise ValueError(f"channel {c.channel_id}: stage_roi names unknown {missing}")
        for h in self.halos:
            if missing := {h.source, h.target} - ch:
                raise ValueError(f"halo references unknown channels {missing}")
        for gap in self.kpi_gaps:
            if gap.geo_ids and (missing := set(gap.geo_ids) - geos):
                raise ValueError(f"kpi gap references unknown geos {missing}")
            if gap.stages and (missing := set(gap.stages) - set(stages)):
                raise ValueError(f"kpi gap references unknown stages {missing}")
        return self

    def canonical_json(self) -> str:
        """Sorted, compact JSON. World version 2 fields at their defaults are left out,
        so a version 1 config hashes exactly as it did before they existed (D180)."""
        data = self.model_dump(mode="json")
        for k, v in _V2_TOP.items():
            if data[k] == v:
                del data[k]
        if not data["baseline"]["normalize_geo_multipliers"]:
            del data["baseline"]["normalize_geo_multipliers"]
        for k in _DRIFT_BASELINE:  # D701: absent at 0, so older configs hash as before
            if data["baseline"][k] == 0.0:
                del data["baseline"][k]
        for b in data["breaks"]:  # D703: absent when None, so older configs hash as before
            if b["geo_ids"] is None:
                del b["geo_ids"]
        for c in data["channels"]:
            for k, v in _V2_CHANNEL.items():
                if c[k] == v:
                    del c[k]
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    def world_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    def portable_hash(self) -> str:
        """The canonical JSON's hash with floats to 6 significant digits: the same on
        every machine, where `world_hash` (raw floats, which presets compute with the
        platform's libm) can differ in the last bit (D653). The exam's identity checks."""
        return portable_hash(json.loads(self.canonical_json()))


class Intervention(BaseModel):
    """A change to delivery: a geo holdout (multiplier 0), a scale test (multiplier > 1),
    or a platform geo exclusion. `leak_fraction` of the removed delivery still reaches
    the geos (e.g. through broad targeting), which is what leak monitoring must catch."""

    channel_id: str
    geo_ids: list[str] = Field(min_length=1)
    start_day: int = Field(ge=0)
    end_day: int = Field(ge=0, description="Exclusive")
    spend_multiplier: float = Field(ge=0)
    leak_fraction: float = Field(default=0.0, ge=0, le=1)
    label: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Intervention:
        if self.end_day <= self.start_day:
            raise ValueError("end_day must be after start_day")
        return self


class ChannelTruth(BaseModel):
    channel_id: str
    roi: float = Field(description="Incremental KPI / spend over the whole history")
    mroi: float = Field(
        description="Marginal ROI: KPI added by +1% of the channel's spend over the "
        "history, per unit of that spend, with calibrated scales fixed (halo targets, "
        "marketplace and funnel effects included)"
    )
    contribution: float = Field(description="Total incremental KPI")
    spend: float


class StageTruth(BaseModel):
    """Truth for one funnel stage over the history: contribution in the stage's unit
    (units for counts, money for revenue), ROI and mROI per unit of spend."""

    stage: str
    unit: Literal["count", "currency"]
    channels: list[ChannelTruth]
    baseline_total: float
    kpi_total: float


class LoopChannelTruth(BaseModel):
    """One channel's long-run value split by the growth loop: `direct` is what its own
    customers bring (the funnel with the loop switched off for them), `looped` what the
    loop adds (customers they bring in, and theirs, ...). `multiplier` is
    `(direct + looped) / direct`. `kpi_direct` and `kpi_looped` split the KPI stage's
    contribution over the history the same way."""

    channel_id: str
    spend: float
    direct: float
    looped: float
    direct_roi: float
    direct_mroi: float
    multiplier: float
    kpi_direct: float
    kpi_looped: float


class LoopTruth(BaseModel):
    """A growth loop (word of mouth, referrals, public profiles): `gain` is the viral
    coefficient k (first-stage units each first-stage unit brings back in one round,
    after `mean_lag_days`), `multiplier` the steady-state long-run multiplier 1/(1-k).
    A channel's realised multiplier is lower when its spend is recent, because the
    loop hasn't finished within the horizon (D230)."""

    source_stage: str
    gain: float
    mean_lag_days: float
    multiplier: float
    channels: list[LoopChannelTruth]


class LongRunTruth(BaseModel):
    """What the history's spend eventually produces: at the revenue stage if the funnel
    has one (revenue over each paying unit's first `horizon_days` days), else at the
    last count stage, else the first stage. Conversions that lag past the last day are
    included; media carryover after the last day is not. Funnels with word of mouth
    also split each channel's value into direct and loop-induced (`growth_loop`)."""

    stage: str
    unit: Literal["count", "currency"]
    horizon_days: int
    channels: list[ChannelTruth]
    growth_loop: LoopTruth | None = None


class HaloTruth(BaseModel):
    """Spend on `target` and its first-stage contribution that `source` caused (e.g.
    brand search created by TV). The target's own truth counts only its causal effect."""

    source: str
    target: str
    induced_spend: float
    induced_contribution: float


#: Version of the truth contract the generator writes. 2 added `stages`, `long_run`
#: and `halos` (D180); a truth without the field is version 1.
TRUTH_VERSION = "2"


class WorldTruth(BaseModel):
    """What a perfect model would report. Engines are scored against this.
    `channels`, `baseline_total` and `kpi_total` are for the KPI (`kpi_name`); world
    version 2 adds every stage, the long run and halos."""

    truth_version: Literal["1", "2"] = "1"
    world_id: str
    world_hash: str
    generator_version: str
    channels: list[ChannelTruth]
    baseline_total: float
    kpi_total: float
    stages: list[StageTruth] | None = None
    long_run: LongRunTruth | None = None
    halos: list[HaloTruth] | None = None


class WorldTableNames(StrEnum):
    """Arrow tables a generated world provides (column order fixed)."""

    MEDIA = "media"  # date, geo_id, channel_id, spend, impressions, clicks
    KPI = "kpi"  # date, geo_id, value (as reported), true_value, baseline
    CONTRIBUTIONS = "contributions"  # date, geo_id, channel_id, value
    CONTROLS = "controls"  # date, geo_id, control_name, value (observed controls only)
    STAGES = "stages"  # date, geo_id, stage, value, true_value, baseline, observed (version 2)
    PLATFORM = "platform"  # date, geo_id, channel_id, reported, true_incremental (version 2)
