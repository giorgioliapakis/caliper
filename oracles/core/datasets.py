"""Datasets shared by the core oracles: BridgeStan, Meridian on Modal, parity tests.

Every dataset is a pure function of its name, so Caliper (locally) and Meridian
(on Modal) fit identical numbers. Synthetic datasets follow Meridian's model
form (geometric adstock, Hill, geo hierarchy) so posteriors are well defined;
`meridian_sample` is Meridian's own simulated geo data (geo_media.csv),
downsampled.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "core"


@dataclass
class Dataset:
    name: str
    kpi: np.ndarray  # (G, T)
    population: np.ndarray  # (G,)
    media: np.ndarray  # (G, T, M)
    spend: np.ndarray  # (G, T, M)
    controls: np.ndarray  # (G, T, C)
    revenue_per_kpi: np.ndarray | None = None  # (G, T)
    model: dict = field(default_factory=dict)  # caliper ModelConfig overrides
    meridian: dict = field(default_factory=dict)  # meridian ModelSpec kwargs
    note: str = ""
    # ROI calibration (Meridian's roi_m prior and roi_calibration_period), set by
    # `calibrated`: per-channel LogNormal (mu, sigma) and a (T, M) boolean mask.
    roi_prior: list[tuple[float, float]] | None = None
    roi_calibration_period: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int, int, int]:
        g, t, m = self.media.shape
        return g, t, m, self.controls.shape[2]

    def arrays(self) -> dict[str, np.ndarray | None]:
        return {
            "kpi": self.kpi,
            "population": self.population,
            "media": self.media,
            "spend": self.spend,
            "controls": self.controls if self.controls.shape[2] else None,
            "revenue_per_kpi": self.revenue_per_kpi,
        }


def _adstock(x: np.ndarray, alpha: float, window: int) -> np.ndarray:
    """Meridian's normalised windowed geometric adstock along the last axis."""
    w = alpha ** np.arange(window)
    out = np.zeros_like(x)
    for i in range(window):
        out[..., i:] += w[i] * x[..., : x.shape[-1] - i]
    return out / w.sum()


def synthetic(
    name: str,
    *,
    geos: int,
    times: int,
    channels: int,
    controls: int,
    seed: int,
    exposure: bool = True,
    rpk: bool = False,
    model: dict | None = None,
    meridian: dict | None = None,
) -> Dataset:
    """A geo dataset whose KPI follows Meridian's model form with known ROIs."""
    rng = np.random.default_rng(seed)
    pop = rng.uniform(2e5, 2e6, geos)
    t = np.arange(times)
    base = pop[:, None] * rng.uniform(6.0, 12.0, (geos, 1)) * (1 + 0.15 * t / times)
    base = base * (1 + 0.05 * np.sin(2 * np.pi * t / 52))[None, :]
    # Media spend is ~15% of baseline revenue in total, so with ROIs of 0.8-3
    # media drives a sizeable share of the KPI and the posterior is
    # informed by the data, not just the priors.
    cpm = rng.uniform(2.0, 12.0, channels)
    share = rng.uniform(0.5, 1.5, (geos, channels)) * 0.15 / channels
    season = 1 + 0.3 * np.sin(2 * np.pi * t[None, :, None] / 52 + np.arange(channels))
    on = rng.uniform(size=(geos, times, channels)) > 0.15
    spend = base.mean(1)[:, None, None] * share[:, None, :] * season
    spend = spend * rng.lognormal(0, 0.4, (geos, times, channels)) * on
    impressions = spend * 1000.0 / cpm
    ctrl = rng.normal(size=(geos, times, controls))

    alpha = rng.uniform(0.2, 0.7, channels)
    ec = rng.uniform(0.6, 2.0, channels)
    roi = rng.uniform(0.8, 3.0, channels)
    kpi = base * (1 + 0.02 * rng.normal(size=(geos, times)))
    kpi += (ctrl * rng.normal(0.2, 0.1, controls)).sum(-1) * 0.3 * pop[:, None]
    window = 9
    for m in range(channels):
        x = impressions[..., m] / pop[:, None]
        x = x / np.median(x[x > 0])
        a = _adstock(x, alpha[m], window)
        h = a / (a + ec[m])
        effect = h * rng.lognormal(0, 0.2, (geos, 1))
        # Scale so the channel's true ROI is roi[m].
        effect *= roi[m] * spend[..., m].sum() / effect.sum()
        kpi += effect
    revenue_per_kpi = None
    if rpk:
        revenue_per_kpi = np.broadcast_to(rng.uniform(1.5, 3.0, (geos, 1)), (geos, times)).copy()
        kpi = kpi / revenue_per_kpi
    return Dataset(
        name=name,
        kpi=kpi,
        population=pop,
        media=impressions if exposure else spend,
        spend=spend,
        controls=ctrl,
        revenue_per_kpi=revenue_per_kpi,
        model=model or {},
        meridian=meridian or {},
        note=f"synthetic seed={seed}; true roi={np.round(roi, 3).tolist()}",
    )


def counts(
    d: Dataset,
    value: float,
    *,
    dispersion: float = 0.0,
    name: str | None = None,
    seed: int = 0,
) -> Dataset:
    """`d` with a count KPI: Poisson draws around its revenue KPI over `value`
    (revenue per unit), or negative binomial ones (variance mu + dispersion mu^2,
    a gamma-Poisson mixture) when `dispersion` > 0, with `revenue_per_kpi = value`
    (count likelihoods, D204)."""
    rng = np.random.default_rng(seed)
    g, t, _, _ = d.shape
    mu = d.kpi / value
    if dispersion > 0:
        mu = mu * rng.gamma(1 / dispersion, dispersion, mu.shape)
    return Dataset(
        name=name or f"{d.name}_counts",
        kpi=rng.poisson(mu).astype(float),
        population=d.population,
        media=d.media,
        spend=d.spend,
        controls=d.controls,
        revenue_per_kpi=np.full((g, t), float(value)),
        model=d.model,
        meridian=d.meridian,
        note=f"{d.note}; counts at {value} per unit",
    )


MERIDIAN_SAMPLE_CSV = FIXTURES / "geo_media.csv"


def meridian_sample(n_geos: int = 10, n_times: int = 104) -> Dataset:
    """Meridian's simulated geo data (meridian/data/simulated_data/csv/geo_media.csv),
    downsampled to the first `n_geos` geos and the last `n_times` weeks."""
    rows = list(csv.DictReader(MERIDIAN_SAMPLE_CSV.open()))
    geos = list(dict.fromkeys(r["geo"] for r in rows))[:n_geos]
    times = sorted(set(r["time"] for r in rows))[-n_times:]
    channels = [f"Channel{i}" for i in range(4)]
    controls = ["competitor_activity_score_control", "sentiment_score_control"]
    idx = {(r["geo"], r["time"]): r for r in rows}
    g_n, t_n = len(geos), len(times)

    def grab(col: str) -> np.ndarray:
        return np.array([[float(idx[(g, t)][col]) for t in times] for g in geos])

    media = np.stack([grab(f"{c}_impression") for c in channels], axis=-1)
    spend = np.stack([grab(f"{c}_spend") for c in channels], axis=-1)
    ctrl = np.stack([grab(c) for c in controls], axis=-1)
    pop = np.array([float(idx[(g, times[0])]["population"]) for g in geos])
    assert media.shape == (g_n, t_n, 4)
    return Dataset(
        name="meridian_sample",
        kpi=grab("conversions"),
        population=pop,
        media=media,
        spend=spend,
        controls=ctrl,
        revenue_per_kpi=grab("revenue_per_conversion"),
        note=f"Meridian geo_media.csv, first {g_n} geos, last {t_n} weeks",
    )


def parity_datasets() -> list[Dataset]:
    """The datasets fitted by Meridian on Modal and by Caliper for posterior parity."""
    return [
        synthetic("syn_small", geos=5, times=104, channels=3, controls=1, seed=101),
        synthetic("syn_wide", geos=8, times=78, channels=4, controls=2, seed=102),
        synthetic(
            "syn_spend_only", geos=4, times=60, channels=2, controls=0, seed=103, exposure=False
        ),
        synthetic(
            "syn_knots",
            geos=10,
            times=52,
            channels=5,
            controls=1,
            seed=104,
            model={"knots": 12},
            meridian={"knots": 12},
        ),
        synthetic(
            "syn_rpk",
            geos=6,
            times=91,
            channels=3,
            controls=1,
            seed=105,
            rpk=True,
            model={"max_lag": 4},
            meridian={"max_lag": 4},
        ),
        meridian_sample(),
    ]


def lognormal_from_mean_std(mean: float, std: float) -> tuple[float, float]:
    """Meridian's `prior_distribution.lognormal_dist_from_mean_std`, as (mu, sigma)."""
    v = np.log((std / mean) ** 2 + 1)
    return float(np.log(mean) - 0.5 * v), float(np.sqrt(v))


def calibrated(
    d: Dataset, name: str, priors: list[tuple[float, float] | None], spans: list
) -> Dataset:
    """`d` with experiment-style ROI priors (mean, sd per channel; None = Meridian's
    default LogNormal(0.2, 0.9)) and ROI calibration periods (per channel a
    (start, end) span, a list of spans, or None for every period)."""
    g, t, m, c = d.shape
    roi = [lognormal_from_mean_std(*p) if p is not None else (0.2, 0.9) for p in priors]
    period = np.zeros((t, m), dtype=bool)
    for k, sp in enumerate(spans):
        if sp is None:
            period[:, k] = True
            continue
        for a, b in sp if isinstance(sp, list) else [sp]:
            period[a:b, k] = True
    model = {
        **d.model,
        "priors": {"roi_m": [{"dist": "log_normal", "mu": mu, "sigma": sd} for mu, sd in roi]},
        "roi_calibration_period": period.reshape(-1).tolist(),
    }
    return Dataset(
        name=name,
        kpi=d.kpi,
        population=d.population,
        media=d.media,
        spend=d.spend,
        controls=d.controls,
        revenue_per_kpi=d.revenue_per_kpi,
        model=model,
        meridian=dict(d.meridian),
        note=f"{d.note}; ROI priors (mean, sd) {priors}; calibration spans {spans}",
        roi_prior=roi,
        roi_calibration_period=period,
    )


def calibration_datasets() -> list[Dataset]:
    """Meridian parity with experiment ROI priors and ROI calibration periods (D201)."""
    a = synthetic("syn_cal_a_base", geos=6, times=78, channels=3, controls=1, seed=301)
    b = synthetic(
        "syn_cal_b_base",
        geos=8,
        times=104,
        channels=4,
        controls=2,
        seed=302,
        model={"knots": 26},
        meridian={"knots": 26},
    )
    return [
        # A tight prior near the truth on a short window, one far from it on another
        # channel, and a third channel left at the default prior over every period.
        calibrated(a, "cal_syn_a", [(2.0, 0.25), (0.4, 0.15), None], [(20, 28), (40, 52), None]),
        calibrated(
            b,
            "cal_syn_b",
            [(1.5, 0.3), None, (3.0, 0.6), (1.0, 0.2)],
            [[(10, 18), (60, 70)], None, (30, 36), (80, 104)],
        ),
        calibrated(
            meridian_sample(),
            "cal_meridian_sample",
            [(0.8, 0.2), None, (1.6, 0.4), None],
            [(52, 60), None, [(10, 14), (70, 78)], None],
        ),
    ]


def by_name(name: str) -> Dataset:
    for d in parity_datasets():
        if d.name == name:
            return d
    raise KeyError(name)


def bench_datasets() -> list[Dataset]:
    """Benchmark shapes (bench/core): small, typical and large weekly geo models."""
    return [
        synthetic("bench_small", geos=5, times=104, channels=3, controls=1, seed=201),
        synthetic("bench_typical", geos=10, times=104, channels=8, controls=3, seed=202),
        synthetic("bench_large", geos=40, times=156, channels=10, controls=5, seed=203),
    ]


def any_by_name(name: str) -> Dataset:
    for d in parity_datasets() + bench_datasets() + calibration_datasets():
        if d.name == name:
            return d
    raise KeyError(name)
