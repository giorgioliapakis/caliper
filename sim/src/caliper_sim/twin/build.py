"""Brand twins: simulated brands shaped like a real one, with known truth (item 5d, D680).

A twin starts from the simulator's closest business model (`caliper_sim.worlds.business`,
so it inherits that model's realism: promotions, tracking breaks, noise, halos) and then
takes the brand's shape (`caliper_sim.twin.shape`): its calendar length and start, its
number of regions and their KPI shares, its channels one for one (type, national or by
region, spend level, launch and end, flighting, week-to-week variation), the pair of
channels whose spend moves together, its KPI level, trend and seasonality, and the
controls the simulator knows. What the data can't say, the twin draws: each channel's
true return, carryover and saturation come from its type's ranges, so a set of twins
spans what brands shaped like this one could be.

Guards (the brief's): every twin set is drawn under its own salt, so no two brands (or
two runs) share worlds; twin worlds are for measuring, never tuning; a twin holds the
shape's summary numbers, never the brand's rows. Region and channel ids are the twin's
own (`R001...`; channels keep their ids so results read per channel), and nothing here
writes to the repository.

Revenue KPIs only in this version: the base business model is `dtc` (KPI = baseline +
media). Count KPIs (signups, installs, leads) go through funnel stages whose returns are
in other units; `twin_config` refuses them with `TwinUnsupportedError` until a later step.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from caliper.contracts import WorldConfig
from caliper_sim.twin.shape import BrandShape

TWIN_VERSION = 1

#: Controls the simulator can make, by words in the brand's control names, with the
#: effect the business models use for them (`business.py`, `_omni`).
_CONTROLS = (
    (("price",), {"name": "price_index", "effect": -1.2, "observed": True}),
    (("holiday",), {"name": "holiday", "effect": 0.1, "observed": True}),
    (("competitor",), {"name": "competitor_spend", "effect": -0.05, "observed": True}),
    (("weather", "temp", "rain"), {"name": "weather", "effect": 0.04, "observed": True}),
)


#: Moment-matching passes `twin_set` runs per twin (each simulates it once).
CALIBRATION_PASSES = 2


class TwinUnsupportedError(ValueError):
    """The shape needs something this version of the twin can't simulate."""


@dataclass
class Twin:
    config: WorldConfig
    index: int
    seed: int  # the base world's sampler seed
    types: dict[str, str]
    roi_targets: dict[str, float]
    roi_scale: float  # the factor the drawn media share put on every type's drawn return
    media_share: float  # planned media's share of the KPI, after the plausibility clamp
    media_share_drawn: float  # the business model's draw, before it
    unmatched_controls: list[str]


def _seed(salt: str, index: int) -> int:
    h = hashlib.sha256(f"caliper-twin/{TWIN_VERSION}/{salt}/{index}".encode()).digest()
    return int.from_bytes(h[:6], "little")


def _rng(salt: str, index: int, part: str) -> np.random.Generator:
    h = hashlib.sha256(f"{salt}/{index}/{part}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _policy(c: Any, kind_policy: str, k: dict[str, float]) -> dict[str, Any]:
    """Spend policy reproducing the channel's flighting and week-to-week variation."""
    cv = float(c.weekly_cv)
    if c.on_share < 0.9:
        # Flights of random length, each on with `on_prob`: consecutive "on" flights merge,
        # so a run of spend lasts mean_flight_days / (1 - on_prob) on average.
        p = float(np.clip(c.on_share, 0.05, 0.95))
        return {
            "kind": "random_flights",
            "params": {
                "on_prob": p,
                "mean_flight_days": float(np.clip(c.mean_flight_days * (1 - p), 1.0, 365.0)),
                "level_sd": float(np.clip(0.5 * cv, 0.05, 0.8)),
            },
        }
    noise = float(np.clip(cv, 0.03, 0.6))
    if kind_policy == "demand_following":
        return {
            "kind": "demand_following",
            "params": {"elasticity": k["demand_elasticity"], "noise_sd": noise},
        }
    if kind_policy == "budget_capped":
        return {
            "kind": "budget_capped",
            "params": {"cap_multiple": 1.2 + 0.3 * min(cv, 1.0), "noise_sd": noise},
        }
    return {
        "kind": "calendar",
        "params": {"burst": float(np.clip(1.5 * cv, 0.0, 1.5)), "noise_sd": noise},
    }


def _channel(
    c: Any, n_days: int, rng: np.random.Generator, k: dict[str, float]
) -> tuple[dict[str, Any], float]:
    from caliper_sim.worlds.business import CHANNEL_TYPES, _half_life_decay

    t = CHANNEL_TYPES[c.type]
    q = 0.5 + k["roi_spread"] * (float(rng.random()) - 0.5)
    target = t.roi.at(q)
    hl = t.half_life_days.draw(rng) * k["carryover"]
    half_sat = t.half_sat.draw(rng) * k["saturation"]
    if t.saturation == "michaelis_menten":
        sat = {"family": "michaelis_menten", "params": {"km": half_sat}}
    elif t.saturation == "tanh":
        sat = {"family": "tanh", "params": {"scale": half_sat}}
    else:
        sat = {
            "family": "hill",
            "params": {"half_sat": half_sat, "slope": float(rng.uniform(0.8, 2.0))},
        }
    if c.type == "linear_tv":
        adstock = {
            "family": "weibull_pdf",
            "params": {"shape": 1.5, "scale": hl * 1.4},
            "max_lag": int(min(90, max(14, 4 * hl))),
        }
    else:
        adstock = {"family": "geometric", "params": {"decay": _half_life_decay(hl)}, "max_lag": 0}
    policy = _policy(c, t.policy, k)
    if c.last_day < n_days - 14:
        policy["params"]["end_day"] = float(c.last_day + 1)
    platform = c.platform if c.platform in _PLATFORMS else t.platforms[0]
    return (
        {
            "channel_id": c.channel_id,
            "platform": platform,
            "has_geo": c.has_geo,
            "mean_daily_spend": float(c.mean_daily_spend),
            "cpm": t.cpm.draw(rng),
            "ctr": t.ctr,
            "spend_policy": policy,
            "adstock": adstock,
            "saturation": sat,
            "true_roi": float(target),
            "launch_day": int(c.first_day) if c.first_day >= 7 else 0,
            "side": "demand",
        },
        float(target),
    )


_PLATFORMS = {
    "meta", "google", "tiktok", "microsoft", "snap", "pinterest", "linkedin", "amazon", "reddit",
    "offline",
}  # fmt: skip


def _start_noise(shape: BrandShape) -> float:
    """The region-level read where there is one, else the national residual (one region,
    or regions too sparse to read: national is then all there is)."""
    g = shape.kpi.geo_noise_sd
    return g if g is not None else shape.kpi.noise_sd


def twin_config(shape: BrandShape, salt: str, index: int) -> Twin:
    """Twin `index` of the set drawn under `salt`. Deterministic in (shape, salt, index)."""
    from caliper_sim.lab.sealed import SealedSeedError
    from caliper_sim.worlds.business import _halos, sample

    if not shape.kpi.is_revenue:
        raise TwinUnsupportedError(
            f"the KPI {shape.kpi.name!r} is a count; this version of the twin simulates revenue "
            "KPIs only"
        )
    if not salt.strip():
        raise ValueError("a twin set needs its own salt")
    from caliper_sim.export import PROVISIONAL_DAYS

    # The world runs PROVISIONAL_DAYS past the shape so its exported complete range (which
    # leaves those out, as a real pull does) is as long as the brand's.
    n_days = shape.n_days + PROVISIONAL_DAYS
    seed = _seed(salt, index)
    base = None
    for bump in range(8):  # a sealed exam seed is refused: step past it
        try:
            base = sample(
                "dtc",
                "typical",
                seed + bump,
                history_days=n_days,
                n_geos=min(shape.n_geos, 200),
                n_channels=max(len(shape.channels), 1),
            )
            seed += bump
            break
        except SealedSeedError:
            continue
    if base is None:
        raise RuntimeError("no unsealed seed found")
    cfg = base.config.model_dump(mode="json")
    k = base.knobs
    rng = _rng(salt, index, "channels")
    channels, types, targets = [], {}, {}
    for c in shape.channels:
        ch, target = _channel(c, n_days, rng, k)
        channels.append(ch)
        types[c.channel_id] = c.type
        targets[c.channel_id] = target
    # Media's share of the KPI is the business model's draw (as in the simulator, where it
    # sets the baseline): the brand's spend and KPI are fixed, so it sets the returns'
    # level; their ratios between channels stay the types' draws.
    kpi_daily = shape.kpi.mean_daily
    media = sum(
        ch["true_roi"] * c.mean_daily_spend * (c.last_day - c.first_day + 1) / shape.n_days
        for ch, c in zip(channels, shape.channels, strict=True)
    )
    share = float(base.params["media_share"])
    # As the simulator does (`_baseline_level`), keep the average return plausible: the
    # share is clamped so spend-weighted return lands inside the spend-weighted range of
    # the channels' types (a brand spending 2% of revenue can't have media make 60% of it
    # without returns of 30).
    from caliper_sim.worlds.business import CHANNEL_TYPES

    w = np.array([c.mean_daily_spend * (c.last_day - c.first_day + 1) for c in shape.channels])
    w = w / w.sum()
    lo = float(
        sum(wi * CHANNEL_TYPES[c.type].roi.lo for wi, c in zip(w, shape.channels, strict=True))
    )
    hi = float(
        sum(wi * CHANNEL_TYPES[c.type].roi.hi for wi, c in zip(w, shape.channels, strict=True))
    )
    drawn_share = share
    s2k = shape.spend_to_kpi
    if s2k > 0:
        share = float(np.clip(share, s2k * lo, min(s2k * hi, 0.8)))
    share = float(np.clip(share, 0.02, 0.8))
    scale = share * kpi_daily / media if media > 0 else 1.0
    for ch in channels:
        ch["true_roi"] *= scale
    targets = {cid: v * scale for cid, v in targets.items()}
    # Regions: the twin's own ids, populations in proportion to the brand's KPI shares
    # (the simulator's baseline is per head), the brand's total population.
    G = min(shape.n_geos, 200)
    pop_total = float(sum(shape.geo_population))
    # The 200 regions with the most KPI if there are more; order shuffled under the salt so
    # R001... don't follow the brand's own (sorted) ids.
    keep = np.sort(np.argsort(-np.asarray(shape.geo_kpi_share))[:G])
    kshare = np.asarray(shape.geo_kpi_share, dtype=float)[keep]
    kshare = kshare / kshare.sum() if kshare.sum() > 0 else np.full(G, 1.0 / G)
    kshare = kshare[_rng(salt, index, "geos").permutation(G)]
    geos = [
        {
            "geo_id": f"R{i + 1:03d}",
            "name": f"Region {i + 1}",
            "population": max(1000, int(s * pop_total)),
        }
        for i, s in enumerate(kshare)
    ]
    old_ids = [g["geo_id"] for g in cfg["geos"]]
    remap = dict(zip(old_ids, [g["geo_id"] for g in geos], strict=False))
    for gap in cfg.get("kpi_gaps", []):
        gap["geo_ids"] = [remap[g] for g in gap["geo_ids"] if g in remap] or [geos[0]["geo_id"]]
    # The template placed Black Friday by offset from its own start date: put it back on the
    # brand's calendar (the 5-day promo from Black Friday to Cyber Monday + 1, as `_dtc`).
    from caliper_sim.worlds.business import black_friday

    promos = [p for p in cfg.get("promos", []) if p["days"] != 5]
    for year in range(shape.start.year, (shape.start + timedelta(days=n_days)).year + 1):
        day = (black_friday(year) - shape.start).days
        if day >= 0 and day + 5 <= n_days:
            promos.append({"start_day": day, "days": 5, "lift": float(base.params["bfcm_lift"])})
    for p in promos:
        if p.get("geo_ids"):
            p["geo_ids"] = [remap[g] for g in p["geo_ids"] if g in remap] or None
    cfg["promos"] = promos
    # Baseline: the brand's KPI level less what media make, its trend and seasons. The
    # shape's trend, seasons and noise are the whole KPI's; the baseline is (1 - share)
    # of it, so its own are that much larger for the KPI's to match.
    base_share = 1.0 - share
    # The shape's trend compounds; the generator's is linear (m = 1 + trend t / 365.25):
    # match the change over the history, and keep the baseline above 30% of its start.
    years = n_days / 365.25
    linear = ((1.0 + shape.kpi.trend_per_year) ** years - 1.0) / years
    trend = float(np.clip(linear / base_share, -0.7 / years, 1.0))
    growth = 1.0 + trend * years / 2.0  # the trend's mean over the history
    level = kpi_daily * base_share / growth
    pop = sum(g["population"] for g in geos)
    bl = cfg["baseline"]
    bl.update(
        {
            "level_per_capita": level / pop,
            "trend_per_year": trend,
            "weekly_amplitude": float(np.clip(shape.kpi.weekly_amplitude / base_share, 0.0, 0.5)),
            # the generator's noise is per region and day: start from the region-level read
            "noise_sd": float(np.clip(_start_noise(shape) / base_share, 0.01, 0.3)),
            "geo_heterogeneity": 0.1,
            "normalize_geo_multipliers": True,
        }
    )
    if shape.kpi.yearly_amplitude is not None:
        bl["yearly_amplitude"] = float(np.clip(shape.kpi.yearly_amplitude / base_share, 0.0, 0.6))
        bl["yearly_peak_day"] = float(np.clip(shape.kpi.yearly_peak_day or 335.0, 1.0, 366.0))
    # Collinearity: the brand's most correlated pair, if both are always-on geo channels.
    corr = []
    by_id = {ch["channel_id"]: ch for ch in channels}
    if shape.max_weekly_corr >= 0.3 and len(shape.corr_pair) == 2:
        a, b = (by_id[x] for x in shape.corr_pair)
        if all(x["has_geo"] and x["spend_policy"]["kind"] != "random_flights" for x in (a, b)):
            corr = [
                {"channels": list(shape.corr_pair), "rho": float(min(shape.max_weekly_corr, 0.95))}
            ]
    controls, unmatched = [], []
    for name in shape.controls:
        hit = next((c for words, c in _CONTROLS if any(w in name.lower() for w in words)), None)
        if hit is None:
            unmatched.append(name)
        elif all(c["name"] != hit["name"] for c in controls):
            controls.append(dict(hit))

    class _D:  # what `_halos` reads
        params = {"halo_strength": float(base.params.get("halo_strength", 0.0))}

    cfg.update(
        {
            "world_id": f"twin-{hashlib.sha256(salt.encode()).hexdigest()[:8]}-{index}",
            "preset": "twin:dtc",
            "start_date": shape.start.isoformat(),
            "geos": geos,
            "channels": channels,
            "correlations": corr,
            "controls": controls,
            "halos": _halos(_D(), channels, types),  # type: ignore[arg-type]
        }
    )
    return Twin(
        config=WorldConfig.model_validate(cfg),
        index=index,
        seed=seed,
        types=types,
        roi_targets=targets,
        roi_scale=float(scale),
        media_share=share,
        media_share_drawn=drawn_share,
        unmatched_controls=unmatched,
    )


def twin_set(shape: BrandShape, salt: str, n: int, *, workdir: Path | None = None) -> list[Twin]:
    """`n` twins under `salt`; with `workdir`, each gets `CALIBRATION_PASSES` of
    `calibrated` (each writes a scratch dataset there)."""
    twins = [twin_config(shape, salt, i) for i in range(n)]
    if workdir is None:
        return twins
    out = []
    for t in twins:
        for p in range(CALIBRATION_PASSES):
            t = calibrated(t, shape, workdir / f"calib-{t.index}-{p}")
        out.append(t)
    return out


def media_share(twin: Twin, shape: BrandShape) -> float:
    """Planned media's share of the brand's KPI in this twin (a check, not a knob)."""
    total = sum(
        ch.true_roi * c.mean_daily_spend * (c.last_day - c.first_day + 1) / shape.n_days
        for ch, c in zip(twin.config.channels, shape.channels, strict=True)
    )
    return total / shape.kpi.mean_daily if shape.kpi.mean_daily > 0 else math.nan


def twin_shape(twin: Twin, workdir: Path) -> BrandShape:
    """The twin's own shape: simulated, written as a clean contract dataset in
    `workdir`, read back like the brand's (`read_shape`), for `compare`."""
    from caliper_sim.brands.presets import Brand
    from caliper_sim.export import export_world
    from caliper_sim.twin.shape import read_shape
    from caliper_sim.worlds import simulate

    world = simulate(twin.config)
    brand = Brand(brand_id="twin", name="Brand twin", timezone="UTC", world=twin.config)
    export_world(brand, world, workdir, warts=False)
    return read_shape(workdir)


def _ratio(target: float | None, got: float | None, lo: float = 0.25, hi: float = 4.0) -> float:
    if target is None or got is None or got <= 0 or target <= 0:
        return 1.0
    return float(np.clip(target / got, lo, hi))


def calibrated(twin: Twin, shape: BrandShape, workdir: Path) -> Twin:
    """One moment-matching pass: simulate the twin, read its shape back, and scale by
    brand-over-twin the KPI level, the baseline's noise (on the region-level read: the
    generator's noise is per region and day), weekly and yearly swings, and each
    always-on channel's spend noise, so the twin's data (not just its settings) looks
    like the brand's. National noise left over beyond the brand's comes from the
    template's promotions and breaks, which shrink in proportion. Trend isn't matched: under two years it can't be
    told from the season, and its estimate is noisy either way. Deterministic."""
    got = twin_shape(twin, workdir)
    cfg = twin.config.model_dump(mode="json")
    bl = cfg["baseline"]
    k_b, k_t = shape.kpi, got.kpi
    # Media make media_share of the brand's level; only the baseline moves.
    media = twin.media_share * k_b.mean_daily
    base_now = max(k_t.mean_daily - media, 1e-9)
    base_want = max(k_b.mean_daily - media, 0.1 * k_b.mean_daily)
    bl["level_per_capita"] *= float(np.clip(base_want / base_now, 0.25, 4.0))
    # Region-level noise sets the generator's noise_sd; whatever national noise is left
    # over comes from the template's sales and breaks, which shrink in proportion (Black
    # Friday, the 5-day promo on the brand's calendar, is kept: the brand has one too).
    # Without a region-level read, the national residual sets noise_sd, up or down.
    r_noise = _ratio(k_b.noise_sd, k_t.noise_sd)
    if k_b.geo_noise_sd is not None and k_t.geo_noise_sd is not None:
        r_geo = _ratio(k_b.geo_noise_sd, k_t.geo_noise_sd)
        bl["noise_sd"] = float(np.clip(bl["noise_sd"] * r_geo, 0.005, 0.3))
        if r_noise < 1.0:
            for p in cfg["promos"]:
                if p["days"] != 5:
                    p["lift"] *= r_noise
            for b in cfg["breaks"]:
                b["magnitude"] *= r_noise
    else:
        bl["noise_sd"] = float(np.clip(bl["noise_sd"] * r_noise, 0.005, 0.3))
    bl["weekly_amplitude"] = float(
        np.clip(bl["weekly_amplitude"] * _ratio(k_b.weekly_amplitude, k_t.weekly_amplitude), 0, 0.5)
    )
    if k_b.yearly_amplitude is not None:
        bl["yearly_amplitude"] = float(
            np.clip(
                bl["yearly_amplitude"] * _ratio(k_b.yearly_amplitude, k_t.yearly_amplitude), 0, 0.6
            )
        )
    tw = {c.channel_id: c for c in got.channels}
    for ch, c in zip(cfg["channels"], shape.channels, strict=True):
        pol = ch["spend_policy"]
        if pol["kind"] == "random_flights" or c.channel_id not in tw:
            continue
        r = _ratio(c.weekly_cv, tw[c.channel_id].weekly_cv)
        if "noise_sd" in pol["params"]:
            pol["params"]["noise_sd"] = float(np.clip(pol["params"]["noise_sd"] * r, 0.01, 1.0))
        if "elasticity" in pol["params"]:  # demand-following spend swings with demand
            pol["params"]["elasticity"] = float(np.clip(pol["params"]["elasticity"] * r, 0.1, 3.0))
    return Twin(
        config=WorldConfig.model_validate(cfg),
        index=twin.index,
        seed=twin.seed,
        types=twin.types,
        roi_targets=twin.roi_targets,
        roi_scale=twin.roi_scale,
        media_share=twin.media_share,
        media_share_drawn=twin.media_share_drawn,
        unmatched_controls=twin.unmatched_controls,
    )
