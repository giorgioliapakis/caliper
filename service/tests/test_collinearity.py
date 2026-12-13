"""Channels that move in lockstep: readiness warns, the fit refuses (D310)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset
from caliper.engines.checks import (
    LOCKSTEP_REFUSE,
    LOCKSTEP_WARN,
    VIF_REFUSE,
    LockstepUnavailableError,
    channel_lockstep,
    panel_vif,
    require_separable_channels,
)
from caliper.engines.errors import CollinearChannelsError, FitInputError
from caliper.readiness import assess

CHANNELS = ["meta", "tiktok", "search"]


def _data(kind: str = "independent", G: int = 6, days: int = 728, seed: int = 0) -> MMMDataset:
    """Daily data, three channels. `kind`:
    - independent: each channel has its own weekly flights;
    - high: tiktok follows meta closely (weekly correlation about 0.95), still separable;
    - lockstep: tiktok is 0.6 x meta with 0.2% noise, the same regional split;
    - geo_scaled: tiktok is meta times a different constant in each region (perfect
      lockstep within every region and nationally, not over the pooled panel);
    - mix: search is exactly meta + tiktok."""
    rng = np.random.default_rng(seed)
    W = days // 7
    lvl = rng.lognormal(0, 0.5, size=(W, 3)).repeat(7, axis=0)[:days]
    base = lvl * [1000.0, 600.0, 300.0]
    noise = rng.lognormal(0, 0.3, size=(G, days, 3))
    pop = rng.integers(1_000_000, 5_000_000, size=G).astype(float)
    share = pop / pop.sum()
    if kind == "high":
        base[:, 1] = base[:, 0] * 0.6 * rng.lognormal(0, 0.12, size=W).repeat(7)[:days]
        noise[:, :, 1] = noise[:, :, 0]
    if kind in ("lockstep", "geo_scaled"):
        base[:, 1] = base[:, 0] * 0.6 * rng.lognormal(0, 0.002, size=days)
        noise[:, :, 1] = noise[:, :, 0]
    spend = share[:, None, None] * base[None] * noise
    if kind == "geo_scaled":
        k = rng.uniform(0.2, 3.0, size=G)
        spend[:, :, 1] = spend[:, :, 0] * k[:, None]
    if kind == "mix":
        spend[:, :, 2] = spend[:, :, 0] + spend[:, :, 1]
    t = np.arange(days)
    kpi = share[:, None] * 20000 * (1 + 0.2 * np.sin(2 * np.pi * t / 365))[None] + spend.sum(2)
    return MMMDataset(
        dates=[date(2024, 1, 1) + timedelta(days=int(i)) for i in t],
        geos=[f"g{i}" for i in range(G)],
        channels=list(CHANNELS),
        kpi=kpi,
        spend=spend,
        population=pop,
    )


def _spec(channels=CHANNELS) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "time_grain": "day",
            "channels": [{"name": c, "spend_column": f"{c}_spend"} for c in channels],
        }
    )


def _check(data: MMMDataset, channel: str):
    r = assess(data)
    ch = next(c for c in r.channels if c.channel == channel)
    return next(k for k in ch.checks if k.name == "lockstep")


def test_independent_channels_are_green_and_fit():
    d = _data("independent")
    assert channel_lockstep(d) == []
    assert all(_check(d, c).status == "green" for c in CHANNELS)
    require_separable_channels(_spec(), d)  # no refusal


def test_high_correlation_warns_but_still_fits():
    d = _data("high")
    pairs = channel_lockstep(d)
    assert [(p.a, p.b) for p in pairs] == [("meta", "tiktok")]
    assert LOCKSTEP_WARN <= pairs[0].worst < LOCKSTEP_REFUSE and not pairs[0].refuse
    k = _check(d, "meta")
    assert k.status == "amber" and "tiktok" in k.explanation
    assert _check(d, "search").status == "green"
    require_separable_channels(_spec(), d)


def test_lockstep_pair_is_red_and_refused_with_a_remedy():
    d = _data("lockstep")
    k = _check(d, "tiktok")
    assert k.status == "red" and "combine them into one channel" in k.explanation
    assert k.value is not None and k.value >= LOCKSTEP_REFUSE
    with pytest.raises(CollinearChannelsError) as err:
        require_separable_channels(_spec(), d)
    e = err.value
    assert e.code == "E_COLLINEAR_CHANNELS"
    assert "meta and tiktok move in lockstep" in str(e)
    assert "within each region" in str(e) and "nationally" in str(e)
    assert "Combine them into one channel" in e.hint and "meta + tiktok" in e.hint
    assert "Nothing was fitted" in e.hint
    # without one of the pair there is nothing to refuse
    require_separable_channels(_spec(["meta", "search"]), d)


def test_lockstep_within_every_region_is_refused_even_if_regions_differ():
    d = _data("geo_scaled")
    p = next(p for p in channel_lockstep(d) if {p.a, p.b} == {"meta", "tiktok"})
    assert p.panel < LOCKSTEP_REFUSE  # the regional scale differs...
    assert p.geo_min >= LOCKSTEP_REFUSE and p.national >= LOCKSTEP_REFUSE  # ...but not the timing
    assert p.refuse
    with pytest.raises(CollinearChannelsError):
        require_separable_channels(_spec(), d)
    assert _check(d, "meta").status == "red"


def test_exact_mix_of_channels_is_refused_by_vif():
    d = _data("mix")
    assert panel_vif(d)["search"] > 1e6
    with pytest.raises(CollinearChannelsError) as err:
        require_separable_channels(_spec(), d)
    assert "mix of other channels" in str(err.value) or "lockstep" in str(err.value)
    assert _check(d, "search").status == "red"


def test_a_shared_regional_split_with_its_own_timing_is_not_lockstep():
    """D628: the dev rehearsal's saas `lockstep_exact` world was fitted, not refused. Its
    pair (generic_search, brand_search) was bought in lockstep, but the simulator then
    scales brand search by the queries awareness media create (its halo), so in the data
    one channel is the other times a factor that moves over time, the same in every
    region: an identical regional split every week, weekly correlation 0.44. National
    channels split by population look exactly like that and are answerable (core worlds
    have such pairs at national correlations of 0.09-0.23); the data separates them
    through time. So the shared split alone is no reason to refuse, and the check doesn't."""
    pytest.importorskip("_caliper_engine")
    from caliper.engines.caliper_rust import ENGINE
    from caliper.engines.checks import conform

    d = _data("lockstep")
    rng = np.random.default_rng(5)
    days = len(d.dates)
    awareness = rng.lognormal(0, 0.8, size=days // 7 + 1).repeat(7)[:days]
    d.spend[:, :, 1] *= (1 + 0.6 * awareness)[None, :]  # a halo: one factor for every region
    share = d.spend / d.spend.sum(axis=0, keepdims=True)
    assert np.allclose(share[:, :, 0], share[:, :, 1])  # the same regional split every day
    spec = _spec().model_copy(update={"time_grain": "week"})
    wk, _ = conform(spec, d)
    assert not any(p.refuse for p in channel_lockstep(wk, CHANNELS, spec))
    require_separable_channels(spec, wk)
    ENGINE.validate(spec, wk)


def test_caliper_engine_validate_refuses_lockstep():
    pytest.importorskip("_caliper_engine")
    from caliper.engines.caliper_rust import ENGINE
    from caliper.engines.checks import conform

    spec = _spec().model_copy(update={"time_grain": "week"})
    wk, _ = conform(spec, _data("lockstep"))
    with pytest.raises(CollinearChannelsError):
        ENGINE.validate(spec, wk)
    wk, _ = conform(spec, _data("independent"))
    ENGINE.validate(spec, wk)


def test_refusal_reaches_the_cli_envelope_code():
    from caliper.engines.errors import FitInputError

    assert issubclass(CollinearChannelsError, FitInputError)


def test_lockstep_is_checked_on_exposure_when_the_channel_is_fitted_on_it():
    """Spend that varies apart but impressions in lockstep: the fit uses impressions, so
    the check does too (the readiness view, on spend, stays as it was)."""
    d = _data("independent")
    rng = np.random.default_rng(3)
    exp = d.spend * 10.0
    exp[:, :, 1] = exp[:, :, 0] * 0.5 * rng.lognormal(0, 0.001, size=exp.shape[:2])
    d = MMMDataset(
        dates=d.dates, geos=d.geos, channels=d.channels, kpi=d.kpi, spend=d.spend,
        population=d.population, exposure=exp,
    )  # fmt: skip
    require_separable_channels(_spec(), d)  # spend: separable
    spec = ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "time_grain": "day",
            "channels": [
                {"name": c, "spend_column": f"{c}_spend", "exposure_column": f"{c}_impressions"}
                for c in CHANNELS
            ],
        }
    )
    with pytest.raises(CollinearChannelsError) as err:
        require_separable_channels(spec, d)
    assert "media correlation" in str(err.value)
    assert panel_vif(d, spec=spec)["tiktok"] > VIF_REFUSE


def test_too_little_or_missing_data_is_unavailable_not_a_crash():
    full = _data("independent", days=28)
    d = MMMDataset(
        dates=full.dates[:6],
        geos=full.geos,
        channels=full.channels,
        kpi=full.kpi[:, :6],
        spend=full.spend[:, :6],
        population=full.population,
    )  # under one complete week; fmt: skip
    with pytest.raises(LockstepUnavailableError, match="complete week"):
        channel_lockstep(d)
    with pytest.raises(LockstepUnavailableError):
        panel_vif(d)
    require_separable_channels(_spec(), d)  # the history checks decide, not this one
    d = _data("independent")
    spend = d.spend.copy()
    spend[0, 10, 1] = np.nan
    d = MMMDataset(
        dates=d.dates, geos=d.geos, channels=d.channels, kpi=d.kpi, spend=spend,
        population=d.population,
    )  # fmt: skip
    with pytest.raises(LockstepUnavailableError, match="non-finite"):
        panel_vif(d)
    with pytest.raises(FitInputError) as err:
        require_separable_channels(_spec(), d)
    assert err.value.code == "E_DATASET" and not isinstance(err.value, CollinearChannelsError)
