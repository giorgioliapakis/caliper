"""A brand's shape, read from its data-contract dataset (queue item 5d, D680).

The shape is what a brand twin copies: calendar, regions, KPI kind and level, each
channel's spend level, flighting and probable type, the KPI's trend and seasonality,
the controls it sends. It is a summary of the data, never the data: it holds no
daily series, so a twin (and anything written from it) carries no brand rows. It is
shown to the user in plain words (`describe`) before any twin is built from it.

Every number here is a plain descriptive statistic of the dataset as loaded by the
product (`caliper.data.to_dataset`, the model's own arrays), so the twin sees the
same complete range, geos and channels as the fit does.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

SHAPE_VERSION = 2  # 2: geo_noise_sd

#: Channel types (`caliper_sim.worlds.business.CHANNEL_TYPES`) by words in a channel's
#: id or name, first match wins. Brand search before generic search; video before
#: TV so "ctv" and "youtube" read as online video.
_TYPE_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("online_video", ("youtube", "ctv", "connected_tv", "video", "olv", "vod", "streaming")),
    ("linear_tv", ("tv", "television", "linear_tv")),
    ("generic_search", ("search", "sem", "ppc", "bing", "adwords", "google_ads", "nonbrand")),
    ("retail_media", ("amazon", "retail", "walmart", "instacart", "criteo")),
    ("affiliate", ("affiliate", "affiliates", "partner", "partners", "referral", "influencer")),
    ("linkedin", ("linkedin",)),
    ("app_network", ("app_install", "app_installs", "uac", "applovin", "unity", "ironsource")),
    ("audio", ("radio", "podcast", "podcasts", "audio", "spotify")),
    ("ooh", ("ooh", "outdoor", "billboard", "billboards", "dooh", "transit")),
    ("display", ("display", "programmatic", "gdn", "banner", "banners", "dv360")),
    (
        "paid_social",
        ("meta", "facebook", "fb", "instagram", "tiktok", "snap", "snapchat", "pinterest",
         "reddit", "social"),
    ),
)  # fmt: skip
#: Fallback by platform when no word matches.
_TYPE_BY_PLATFORM = {
    "meta": "paid_social",
    "tiktok": "paid_social",
    "snap": "paid_social",
    "pinterest": "paid_social",
    "reddit": "paid_social",
    "google": "generic_search",
    "microsoft": "generic_search",
    "amazon": "retail_media",
    "linkedin": "linkedin",
}


def infer_type(
    channel_id: str, name: str | None, platform: str | None, has_geo: bool
) -> tuple[str, str]:
    """(channel type, how it was chosen): `name` (a word in the id or name), `platform`,
    or `default` (no clue: national media read as TV, the rest as paid social)."""
    text = f"{channel_id} {name or ''}".lower()
    words = [w for w in re.split(r"[^a-z0-9]+", text) if w]
    tokens = set(words) | {f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)}
    search_platform = (platform or "").lower() in ("google", "microsoft")
    # brand search, the channel halos land on: "brand" with a search word; or "brand" on a
    # search platform when nothing else in the name says what it is (youtube_brand is video)
    branded = bool(tokens & {"brand", "branded"})
    if branded and tokens & {"search", "sem", "ppc", "paid_search"}:
        return "brand_search", "name"
    for kind, kws in _TYPE_WORDS:
        if tokens & set(kws):
            return kind, "name"
    if branded and search_platform:
        return "brand_search", "name"
    if platform and platform.lower() in _TYPE_BY_PLATFORM:
        return _TYPE_BY_PLATFORM[platform.lower()], "platform"
    return ("linear_tv" if not has_geo else "paid_social"), "default"


@dataclass
class ChannelShape:
    channel_id: str
    name: str | None
    platform: str | None
    has_geo: bool
    type: str
    type_source: str  # name | platform | default | user
    mean_daily_spend: float  # national, over the days from first to last spend
    spend_share: float  # of total spend in the complete range
    first_day: int  # first day with spend, from the start of the complete range
    last_day: int  # last day with spend
    on_share: float  # days with spend over days from first to last spend
    mean_flight_days: float  # mean length of runs of days with spend
    weekly_cv: float  # coefficient of variation of weekly spend, full weeks it was live
    geo_concentration: float  # spend share of its biggest geo (geo channels; 0 national)


@dataclass
class KpiShape:
    name: str
    is_revenue: bool
    revenue_per_kpi: float | None
    mean_daily: float  # national, observed days
    trend_per_year: float  # log-linear growth of weekly KPI, a share a year
    weekly_amplitude: float  # half the range of the day-of-week profile, log scale
    yearly_amplitude: float | None  # first-harmonic amplitude, log scale; None under 300 days
    yearly_peak_day: float | None  # day of the year it peaks
    noise_sd: float  # sd of daily log KPI around trend, weekday and season (national)
    # median over regions of the sd of a region's daily log KPI share; None with one region
    # or none observed on 90% of days with a positive KPI (the twin then uses noise_sd)
    geo_noise_sd: float | None
    observed_share: float  # geo-days with a KPI value


@dataclass
class BrandShape:
    shape_version: int
    start: date
    n_days: int
    n_geos: int
    # Regions in the dataset's order; their ids and names aren't kept, but populations and
    # KPI shares are, so with the dataset at hand they can be matched back (the shape is the
    # user's, written outside the repo; twins shuffle the order under their salt).
    geo_population: list[float]
    geo_kpi_share: list[float]
    kpi: KpiShape
    channels: list[ChannelShape]
    controls: list[str]
    spend_to_kpi: float  # total spend over total KPI (KPI in revenue if it is revenue)
    max_weekly_corr: float  # largest correlation of weekly spend between two channels
    corr_pair: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["start"] = self.start.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BrandShape:
        d = dict(d)
        d["start"] = date.fromisoformat(d["start"]) if isinstance(d["start"], str) else d["start"]
        d["kpi"] = KpiShape(**d["kpi"])
        d["channels"] = [ChannelShape(**c) for c in d["channels"]]
        return cls(**d)


class ShapeError(ValueError):
    """The dataset can't be read into a shape (it doesn't validate, or has no spend)."""


def _runs(on: np.ndarray) -> list[int]:
    out, n = [], 0
    for v in on:
        if v:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def _weekly(x: np.ndarray) -> np.ndarray:
    n = len(x) // 7
    return x[: n * 7].reshape(n, 7).sum(axis=1)


def _geo_noise(ds: Any) -> float | None:
    """Region-level day-to-day noise: per region, the sd of its daily log share of the
    national KPI (national swings cancel), the median over regions observed on 90%+ of
    days with a positive KPI. The generator's noise is per region and day, so this, not
    the national residual, is what sets it."""
    kpi, obs = ds.kpi, ds.kpi_observed
    nat = kpi.sum(axis=0)
    sds = []
    for g in range(kpi.shape[0]):
        ok = obs[g] & (kpi[g] > 0) & (nat > 0)
        if ok.mean() >= 0.9 and ok.sum() >= 28:
            r = np.log(kpi[g, ok]) - np.log(nat[ok])
            sds.append(float(np.std(np.diff(r)) / math.sqrt(2)))  # day-to-day, drift removed
    return float(np.median(sds)) if len(sds) >= 2 else None


def _kpi_shape(ds: Any, name: str, is_revenue: bool, rpk: float | None) -> KpiShape:
    obs = ds.kpi_observed
    T = obs.shape[1]
    nat = ds.kpi.sum(axis=0)
    seen = obs.any(axis=0) & (nat > 0)
    # Days some geos missed are scaled up by the observed share of population.
    pop = ds.population / ds.population.sum()
    cover = (obs * pop[:, None]).sum(axis=0)
    nat = np.where(seen, nat / np.maximum(cover, 1e-9), np.nan)
    mean_daily = float(np.nanmean(nat)) if seen.any() else 0.0
    t = np.arange(T, dtype=float)
    doy = np.array([d.timetuple().tm_yday for d in ds.dates], dtype=float)
    dow = np.array([d.weekday() for d in ds.dates])
    y = np.log(nat[seen])
    cols = [np.ones(seen.sum()), t[seen] / 365.25]
    cols += [(dow[seen] == k).astype(float) for k in range(1, 7)]
    yearly = T >= 300
    if yearly:
        w = 2 * math.pi * doy[seen] / 365.25
        cols += [np.cos(w), np.sin(w)]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    week = np.concatenate([[0.0], beta[2:8]])
    week = week - week.mean()
    amp, peak = None, None
    if yearly:
        a, b = beta[8], beta[9]
        amp = float(math.hypot(a, b))
        peak = float((math.degrees(math.atan2(b, a)) % 360) / 360 * 365.25) or 365.0
    return KpiShape(
        name=name,
        is_revenue=is_revenue,
        revenue_per_kpi=rpk,
        mean_daily=mean_daily,
        trend_per_year=float(math.expm1(beta[1])),
        weekly_amplitude=float((week.max() - week.min()) / 2),
        yearly_amplitude=amp,
        yearly_peak_day=peak,
        noise_sd=float(resid.std(ddof=X.shape[1])) if len(resid) > X.shape[1] else 0.0,
        geo_noise_sd=_geo_noise(ds),
        observed_share=float(obs.mean()),
    )


def read_shape(source: str | Path, *, types: dict[str, str] | None = None) -> BrandShape:
    """The shape of a data-contract dataset. `types` overrides a channel's inferred type
    (the user knows their channels better than a keyword list)."""
    from caliper.data import to_dataset, validate
    from caliper_sim.worlds.business import CHANNEL_TYPES

    report, src = validate(source)
    if not report.ok:
        codes = sorted({f.code for f in report.errors})
        raise ShapeError(f"the dataset doesn't validate ({', '.join(codes)}); fix it first")
    man = src.manifest
    ds = to_dataset(src, man)
    meta = {
        r[0]: (r[1], r[2], bool(r[3]))
        for r in src.con.execute(
            "SELECT channel_id, name, platform, has_geo FROM channels"
        ).fetchall()
    }
    G, T, C = ds.spend.shape
    if types and set(types) - set(ds.channels):
        raise ShapeError(
            f"--type names channels with no spend: {sorted(set(types) - set(ds.channels))}"
        )
    if C == 0:
        raise ShapeError("no channel has spend in the complete range")
    nat = ds.spend.sum(axis=0)  # (T, C)
    total = float(nat.sum())
    chans = []
    for k, cid in enumerate(ds.channels):
        x = nat[:, k]
        on = x > 0
        idx = np.flatnonzero(on)
        first, last = int(idx[0]), int(idx[-1])
        span = x[first : last + 1]
        wk = _weekly(span)
        cv = float(wk.std() / wk.mean()) if len(wk) >= 2 and wk.mean() > 0 else 0.0
        name, platform, has_geo = meta.get(cid, (None, None, True))
        kind, how = infer_type(cid, name, platform, has_geo)
        if types and cid in types:
            if types[cid] not in CHANNEL_TYPES:
                raise ShapeError(f"unknown channel type {types[cid]!r} for {cid}")
            kind, how = types[cid], "user"
        by_geo = ds.spend[:, :, k].sum(axis=1)
        chans.append(
            ChannelShape(
                channel_id=cid,
                name=name,
                platform=platform,
                has_geo=has_geo,
                type=kind,
                type_source=how,
                mean_daily_spend=float(span.mean()),
                spend_share=float(x.sum() / total),
                first_day=first,
                last_day=last,
                on_share=float(on[first : last + 1].mean()),
                mean_flight_days=float(np.mean(_runs(on[first : last + 1]))),
                weekly_cv=cv,
                geo_concentration=float(by_geo.max() / by_geo.sum()) if has_geo and G > 1 else 0.0,
            )
        )
    # Largest weekly-spend correlation between two channels over the weeks both are live.
    best, pair = 0.0, []
    wk = np.stack([_weekly(nat[:, k]) for k in range(C)], axis=1)
    for i in range(C):
        for j in range(i + 1, C):
            both = (wk[:, i] > 0) & (wk[:, j] > 0)
            if both.sum() >= 8 and wk[both, i].std() > 0 and wk[both, j].std() > 0:
                r = float(np.corrcoef(wk[both, i], wk[both, j])[0, 1])
                if r > best:
                    best, pair = r, [ds.channels[i], ds.channels[j]]
    kpi = _kpi_shape(ds, man.kpi.name, man.kpi.is_revenue, man.kpi.revenue_per_kpi)
    kpi_total = kpi.mean_daily * T * (1.0 if kpi.is_revenue else (kpi.revenue_per_kpi or 1.0))
    # per region, its mean over the days it was observed (a gap doesn't shrink its share)
    days_seen = np.maximum(ds.kpi_observed.sum(axis=1), 1)
    geo_kpi = (ds.kpi * ds.kpi_observed).sum(axis=1) / days_seen
    return BrandShape(
        shape_version=SHAPE_VERSION,
        start=ds.dates[0],
        n_days=T,
        n_geos=G,
        geo_population=[float(p) for p in ds.population],
        geo_kpi_share=[float(v) for v in geo_kpi / max(geo_kpi.sum(), 1e-12)],
        kpi=kpi,
        channels=chans,
        controls=list(ds.control_names),
        spend_to_kpi=float(total / kpi_total) if kpi_total > 0 else 0.0,
        max_weekly_corr=best,
        corr_pair=pair,
    )


def describe(shape: BrandShape) -> list[str]:
    """The shape in plain words, one line each: what the twin copies."""
    k = shape.kpi
    unit = "revenue" if k.is_revenue else f"{k.name} (a count)"
    lines = [
        f"{shape.n_days} days of data from {shape.start.isoformat()}, in {shape.n_geos} "
        f"region{'s' if shape.n_geos != 1 else ''}"
        + ("; twins keep the 200 with the most KPI." if shape.n_geos > 200 else "."),
        f"KPI: {unit}, about {k.mean_daily:,.0f} a day; trend {k.trend_per_year:+.0%} a year; "
        f"day-of-week swing +/-{k.weekly_amplitude:.0%}; "
        + (
            f"yearly swing +/-{k.yearly_amplitude:.0%}, peaking around day {k.yearly_peak_day:.0f}."
            if k.yearly_amplitude is not None
            else "too short to read a yearly season."
        ),
        *(
            ["Under two years of data: the trend and the yearly season are hard to tell apart."]
            if shape.n_days < 730
            else []
        ),
        f"Media spend is {shape.spend_to_kpi:.1%} of the KPI's "
        + ("value." if k.is_revenue or k.revenue_per_kpi else "count (no revenue per KPI given)."),
    ]
    for c in sorted(shape.channels, key=lambda c: -c.spend_share):
        how = {"name": "from its name", "platform": "from its platform", "user": "as you said"}.get(
            c.type_source, "a guess: nothing in its name or platform"
        )
        pattern = (
            "always on"
            if c.on_share >= 0.95
            else f"on {c.on_share:.0%} of days in flights of about {c.mean_flight_days:.0f} days"
        )
        live = "" if c.first_day < 14 else f", starting on day {c.first_day}"
        lines.append(
            f"{c.channel_id}: {c.spend_share:.0%} of spend, {pattern}, week-to-week variation "
            f"{c.weekly_cv:.0%}{live}; {'national' if not c.has_geo else 'by region'}; "
            f"treated as {c.type.replace('_', ' ')} ({how})."
        )
    if shape.max_weekly_corr >= 0.5:
        lines.append(
            f"{shape.corr_pair[0]} and {shape.corr_pair[1]} move together "
            f"(weekly correlation {shape.max_weekly_corr:.2f})."
        )
    lines.append("Controls: " + (", ".join(shape.controls) if shape.controls else "none") + ".")
    return lines


#: What `compare` lines up between a brand and its twin.
_COMPARE = (
    ("days", lambda s: s.n_days),
    ("regions", lambda s: s.n_geos),
    ("kpi_mean_daily", lambda s: s.kpi.mean_daily),
    ("kpi_trend_per_year", lambda s: s.kpi.trend_per_year),
    ("kpi_weekly_amplitude", lambda s: s.kpi.weekly_amplitude),
    ("kpi_yearly_amplitude", lambda s: s.kpi.yearly_amplitude),
    ("kpi_noise_sd", lambda s: s.kpi.noise_sd),
    ("kpi_geo_noise_sd", lambda s: s.kpi.geo_noise_sd),
    ("spend_to_kpi", lambda s: s.spend_to_kpi),
)
_CHANNEL_COMPARE = ("spend_share", "on_share", "mean_flight_days", "weekly_cv", "first_day")


def compare(brand: BrandShape, twin: BrandShape) -> dict[str, Any]:
    """The brand's shape beside a twin's, read back from the twin's own data the same
    way: what the user is shown so they can see how alike they are."""
    out: dict[str, Any] = {k: {"brand": f(brand), "twin": f(twin)} for k, f in _COMPARE}
    tw = {c.channel_id: c for c in twin.channels}
    out["channels"] = {
        c.channel_id: {
            k: {
                "brand": getattr(c, k),
                "twin": getattr(tw[c.channel_id], k) if c.channel_id in tw else None,
            }
            for k in _CHANNEL_COMPARE
        }
        for c in brand.channels
    }
    return out
