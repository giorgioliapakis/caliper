"""Sampled worlds land inside documented benchmark ranges (D183,
docs/research/world-realism.md).

Each business model's `realism` ranges and each channel type's ROI range are
labelled `sourced` (a public benchmark) or `assumed`. This test samples worlds
from every model under the `typical` and the unrestricted `any` data profiles and
checks what the generated worlds actually do: realised ROI per channel type,
spend shares, media spend against revenue, lift-test effect sizes, signup-to-paid
conversion, SaaS CAC payback, B2B lead-to-won and app incremental CPI.
"""

from __future__ import annotations

import os
from functools import cache

import numpy as np
import pytest

from caliper_sim.worlds import sample, simulate
from caliper_sim.worlds.business import BUSINESS_MODELS, CHANNEL_TYPES, PLG_GROWING, Range
from caliper_sim.worlds.realism import metrics

#: Widen locally: CALIPER_REALISM_SEEDS=50 CALIPER_REALISM_PROFILES=typical,any,hard,small
SEEDS = range(int(os.environ.get("CALIPER_REALISM_SEEDS", "10")))
PROFILES = tuple(os.environ.get("CALIPER_REALISM_PROFILES", "typical,any").split(","))
MODELS = sorted(BUSINESS_MODELS)

#: Realised long-run ROI may sit below the target where the KPI is concave in
#: media: marketplace bookings are demand x supply^e, so attributed demand ROI
#: lands 2-18% under its target (Aumann-Shapley on a concave surface).
ROI_TOL = {"marketplace": 0.2}

#: Lift-test sizes: online lift studies (gordon_2019, gordon_2022, johnson_2017)
#: report median lifts of 5-8% among exposed users. A geo holdout of one channel
#: measures lift on the whole KPI in the held-out geos, which dilutes it, so the
#: pooled median should sit near or a little under those studies.
LIFT_MEDIAN = Range(0.01, 0.12, "sourced", "gordon_2019+gordon_2022+johnson_2017")
LIFT_WORLD = (0.0, 0.6)


@cache
def _world(bm: str, profile: str, seed: int) -> tuple:
    s = sample(bm, profile, seed)
    w = simulate(s.config)
    return s, metrics(s, w)


def _roi_range(bm: str, channel_type: str) -> Range:
    item = next((m for m in BUSINESS_MODELS[bm].menu if m.type == channel_type and m.roi), None)
    return item.roi if item else CHANNEL_TYPES[channel_type].roi


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("bm", MODELS)
def test_realised_roi_is_inside_the_channel_type_range(bm: str, profile: str) -> None:
    tol = ROI_TOL.get(bm, 1e-6)
    for seed in SEEDS:
        _, m = _world(bm, profile, seed)
        for cid, (ctype, roi) in m["roi"].items():
            r = _roi_range(bm, ctype)
            assert r.contains(roi, rel_tol=tol), (bm, profile, seed, cid, ctype, roi, r)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("bm", MODELS)
def test_emergent_metrics_are_inside_the_business_model_ranges(bm: str, profile: str) -> None:
    model = BUSINESS_MODELS[bm]
    per_world = {k: r for k, r in model.realism.items() if not k.endswith("_median")}
    assert per_world, bm
    values: dict[str, list[float]] = {k: [] for k in per_world}
    for seed in SEEDS:
        _, m = _world(bm, profile, seed)
        for k, r in per_world.items():
            assert r.contains(m[k]), (bm, profile, seed, k, m[k], r)
            values[k].append(m[k])
    for k, r in model.realism.items():
        if k.endswith("_median"):
            med = float(np.median(values[k.removesuffix("_median")]))
            assert r.contains(med), (bm, profile, k, med, r)


def test_lift_test_effect_sizes_are_realistic() -> None:
    lifts = []
    for bm in MODELS:
        for profile in PROFILES:
            for seed in SEEDS:
                _, m = _world(bm, profile, seed)
                if m["lift"] is None:
                    continue
                assert LIFT_WORLD[0] - 1e-9 <= m["lift"] <= LIFT_WORLD[1], (
                    bm,
                    profile,
                    seed,
                    m["lift"],
                )
                lifts.append(m["lift"])
    assert len(lifts) >= 5 * len(SEEDS) * len(PROFILES)
    assert LIFT_MEDIAN.contains(float(np.median(lifts))), np.median(lifts)


def test_spend_mix_follows_the_business_model() -> None:
    def med(bm: str, key: str) -> float:
        return float(np.median([_world(bm, p, s)[1][key] for p in PROFILES for s in SEEDS]))

    # digital-first businesses buy little offline media; retailers and QSR buy a lot
    for bm in ("dtc", "saas", "plg", "mobile_app", "b2b", "marketplace"):
        assert med(bm, "digital_share_of_spend") >= 0.73, bm  # magna_2025: 73% digital
    for bm in ("omnichannel", "qsr"):
        assert med(bm, "offline_share_of_spend") >= 0.27, bm  # magna_2025: 27% traditional
    assert med("marketplace", "supply_share_of_spend") > 0.1


# --- the PLG world (D232): what the brief's freemium link-in-bio business looks like -----


def _plg(profile: str, seed: int):
    s = sample("plg", profile, seed)
    return s, simulate(s.config)


def _daily_spend(w, channel: str):
    m = w.media.to_pandas()
    m = m[m["channel_id"] == channel]
    return m.groupby("date")["spend"].sum(), m.groupby("geo_id")["spend"].sum()


@pytest.mark.parametrize("profile", ["typical", "small", "hard"])
def test_plg_channels_have_their_shapes(profile: str) -> None:
    """One billboard flight in one city, at one level; activation events as short,
    irregular spikes; organic social steady; the loop with k < 1 and most signups
    organic (assumed ranges, docs/research/world-realism.md)."""
    for seed in SEEDS:
        s, w = _plg(profile, seed)
        cfg = s.config
        ooh = next(c for c in cfg.channels if s.channel_types[c.channel_id] == "city_ooh")
        by_day, by_geo = _daily_spend(w, ooh.channel_id)
        assert (by_geo > 0).sum() == 1 and by_geo.idxmax() == cfg.geos[0].geo_id
        on = by_day[by_day > 0]
        assert 60 <= len(on) <= 240, len(on)  # one flight of 90-240 days (cut at the end)
        assert (on.index.to_series().diff().dropna().dt.days == 1).all(), "one unbroken flight"
        assert on.std() / on.mean() < 0.25, "one level, geo jitter only"
        ev = next(c for c in cfg.channels if s.channel_types[c.channel_id] == "activation_events")
        by_day, _ = _daily_spend(w, ev.channel_id)
        share_on = float((by_day > 0).mean())
        assert 0.0 < share_on < 0.35, share_on  # a few days a month at most
        starts = int(((by_day > 0) & ~(by_day.shift(1, fill_value=0) > 0)).sum())
        assert starts >= 1
        org = next(c for c in cfg.channels if s.channel_types[c.channel_id] == "organic_social")
        by_day, _ = _daily_spend(w, org.channel_id)
        weekly = by_day.groupby(np.arange(len(by_day)) // 7).sum()
        assert weekly.std() / weekly.mean() < 0.35, "low-variance spend"
        loop = w.truth.long_run.growth_loop
        assert 0.2 - 1e-9 <= loop.gain <= 0.7 + 1e-9 and loop.multiplier == pytest.approx(
            1 / (1 - loop.gain)
        )
        m = metrics(s, w, with_lift=False)
        assert m["organic_share_of_signups"] > 0.6


def test_plg_growth_confounding_ramps_paid_spend_with_organic_growth() -> None:
    """The overcredit trap: with confounding on, paid spend and organic signups rise
    together; with it off, paid spend is flat while organic demand still grows."""

    def ramp(**kw) -> tuple[float, float]:
        s = sample("plg", "typical", 5, history_days=730, trend_per_year=0.5,
                   demand_following=0.0, **kw)  # fmt: skip
        w = simulate(s.config)
        m = w.media.to_pandas()
        # budgets set by the brand (search that follows demand ramps either way)
        grows = [
            c.channel_id
            for c in s.config.channels
            if s.channel_types[c.channel_id] in PLG_GROWING
            and c.spend_policy.kind != "demand_following"
        ]
        paid = m[m["channel_id"].isin(grows)].groupby("date")["spend"].sum()
        base = w.kpi.to_pandas().groupby("date")["baseline"].sum()
        # whole years, so seasonality cancels
        y1, y2 = slice(0, 365), slice(365, 730)
        return (
            float(paid.iloc[y2].mean() / paid.iloc[y1].mean()),
            float(base.iloc[y2].mean() / base.iloc[y1].mean()),
        )

    flat_spend, organic = ramp(growth_confounding=0.0)
    grow_spend, organic2 = ramp(growth_confounding=1.0)
    assert organic == pytest.approx(organic2) and organic > 1.3
    assert grow_spend > 1.4 * flat_spend
    assert flat_spend < 1.15
