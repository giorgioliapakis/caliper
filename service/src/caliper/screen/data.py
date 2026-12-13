"""From a snapshot's daily geo arrays to the national weekly series Robyn-style
screening models (D152).

Screening is national and weekly, as in Robyn: geos are summed and days
grouped into 7-day weeks from the snapshot's first day; a trailing partial
week is dropped. Three things need a rule:

- **Unobserved KPI** (`kpi_observed` false, D111): a geo-week with some
  observed days is scaled up to 7 days from those; a geo-week with none takes
  the average of its geo's nearest observed weeks before and after. Both are
  reported as warnings. A geo with no observed KPI at all has nothing to
  impute from: the screen refuses (`E_SCREEN_GEO_UNOBSERVED`) rather than
  count it as zero KPI while its spend stays in.
- **Unplaced spend** (`geo_coverage` < 1, e.g. spend in `UNKNOWN`): the KPI
  covers the whole market, so the spend that drove it is the whole spend;
  each channel's spend (and exposure) is divided by its coverage.
- **Controls** are averaged over geos, weighted by population, then over the
  week's days.

The built-in decomposition (`decompose`) stands in for Robyn's Prophet step,
which is not ported (D153): a least-squares fit of the KPI on a linear trend
and yearly Fourier terms, split into a `trend` and a `season` column.
Columns supplied by the caller replace it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from caliper.engines import MMMDataset
from caliper.screen.errors import ScreenError

WEEK = 7


@dataclass
class Weekly:
    """National weekly series: `dates` are week starts (T,), `spend` and
    `exposure` are (T, C), `controls` (T, K)."""

    dates: list[date]
    kpi: np.ndarray
    channels: list[str]
    spend: np.ndarray
    exposure: np.ndarray | None
    control_names: list[str]
    controls: np.ndarray | None
    revenue_per_kpi: float | None
    warnings: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.dates)


def _fill_geo(weeks: np.ndarray, obs_days: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Scale partially observed weeks up to 7 days and fill empty ones from
    the nearest observed neighbours. Returns (values, n_scaled, n_filled)."""
    out = weeks.astype(float).copy()
    scaled = (obs_days > 0) & (obs_days < WEEK)
    out[scaled] *= WEEK / obs_days[scaled]
    empty = np.flatnonzero(obs_days == 0)
    have = np.flatnonzero(obs_days > 0)
    for t in empty:
        before = have[have < t]
        after = have[have > t]
        vals = [out[before[-1]]] if before.size else []
        vals += [out[after[0]]] if after.size else []
        out[t] = float(np.mean(vals))  # `have` is non-empty: weekly() checks
    return out, int(scaled.sum()), int(empty.size)


def weekly(ds: MMMDataset) -> Weekly:
    T = len(ds.dates)
    W = T // WEEK
    if W < 1:
        raise ScreenError("E_SCREEN_WINDOW", "The snapshot has less than one full week.")
    warnings: list[str] = []
    cut = W * WEEK
    if cut < T:
        warnings.append(f"dropped the last {T - cut} day(s): not a full week")
    G = len(ds.geos)
    obs = ds.kpi_observed if ds.kpi_observed is not None else np.ones((G, T), bool)
    kpi_gw = np.where(obs, ds.kpi, 0.0)[:, :cut].reshape(G, W, WEEK).sum(axis=2)
    obs_gw = obs[:, :cut].reshape(G, W, WEEK).sum(axis=2)
    blind = [ds.geos[g] for g in range(G) if obs_gw[g].sum() == 0]
    if blind:
        raise ScreenError(
            "E_SCREEN_GEO_UNOBSERVED",
            f"No observed KPI in {len(blind)} geo(s) over the screened weeks: {blind[:10]}. "
            "There is nothing to impute them from, and counting them as zero while "
            "their spend stays in would bias every channel down.",
            hint="Load KPI for these geos, or load a snapshot without them (their spend "
            "too); unobserved KPI is missing, not zero (D111).",
        )
    kpi = np.zeros(W)
    n_scaled = n_filled = 0
    for g in range(G):
        v, s, f = _fill_geo(kpi_gw[g], obs_gw[g])
        kpi += v
        n_scaled += s
        n_filled += f
    if n_scaled:
        warnings.append(
            f"{n_scaled} geo-week(s) had unobserved KPI days and were scaled up to 7 days"
        )
    if n_filled:
        warnings.append(
            f"{n_filled} geo-week(s) had no observed KPI and were filled from neighbouring weeks"
        )
    C = len(ds.channels)
    cover = np.array([ds.geo_coverage.get(c, 1.0) or 1.0 for c in ds.channels])
    low = [c for c, k in zip(ds.channels, cover, strict=True) if k < 1.0]
    if low:
        warnings.append(
            "spend of " + ", ".join(low) + " is partly unplaced; national spend includes it"
        )
    spend = ds.spend[:, :cut].sum(axis=0).reshape(W, WEEK, C).sum(axis=1) / cover
    exposure = None
    if ds.exposure is not None:
        exposure = ds.exposure[:, :cut].sum(axis=0).reshape(W, WEEK, C).sum(axis=1) / cover
    controls = None
    if ds.controls is not None and ds.control_names:
        K = len(ds.control_names)
        pop = ds.population / ds.population.sum() if ds.population.sum() > 0 else np.full(G, 1 / G)
        daily = np.einsum("g,gtk->tk", pop, ds.controls[:, :cut])
        controls = daily.reshape(W, WEEK, K).mean(axis=1)
    dates = [ds.dates[0] + timedelta(days=WEEK * w) for w in range(W)]
    return Weekly(
        dates=dates,
        kpi=kpi,
        channels=list(ds.channels),
        spend=spend,
        exposure=exposure,
        control_names=list(ds.control_names),
        controls=controls,
        revenue_per_kpi=ds.revenue_per_kpi,
        warnings=warnings,
    )


#: Yearly Fourier order of the built-in decomposition (Prophet's default is 10
#: for yearly seasonality; 52 weekly points support at most 26).
FOURIER_ORDER = 5


def decompose(
    dates: list[date], y: np.ndarray, order: int = FOURIER_ORDER
) -> dict[str, np.ndarray]:
    """Built-in trend and season columns: least squares of y on
    [1, t, sin/cos(2 pi k t / 365.25), k = 1..order], with t in days.
    `trend` is the intercept plus the linear term, `season` the Fourier part.
    """
    t = np.array([(d - dates[0]).days for d in dates], dtype=float)
    cols = [np.ones_like(t), t / 365.25]
    for k in range(1, order + 1):
        w = 2 * np.pi * k * t / 365.25
        cols += [np.sin(w), np.cos(w)]
    X = np.column_stack(cols)
    if len(t) <= X.shape[1] + 2:
        X = X[:, :2]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    trend = X[:, :2] @ beta[:2]
    season = X[:, 2:] @ beta[2:] if X.shape[1] > 2 else np.zeros_like(t)
    return {"trend": trend, "season": season}
