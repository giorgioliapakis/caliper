"""Rules the validator and readiness share, so they never disagree.

`spend_end` reads a channel's daily spend over the complete range and says
whether its spend stops before the end, and what that probably means:

- **late**: an always-on channel (spend on 90% of the 28 days before its last
  spend) that stops at most `LATE_DATA_DAYS` days before the end. Most often
  its newest rows haven't arrived yet.
- **dark**: a channel with no spend for more than `LATE_DATA_DAYS` days at the
  end, whatever its pattern. It was paused or stopped, or its rows stopped
  arriving; either way a person should know.

A flighted channel that is quiet for a few days at the end is neither: that's
a normal gap between flights.

The messy-data dry run (D650) added three more, for the validator only:

- `spend_gaps`: an always-on channel (spend on 90% of the 28 days either side) with
  no spend for `GAP_MIN_DAYS`+ days in the middle of the range. A pause, or rows that
  never arrived; the data can't tell which, a person can.
- `control_outliers`: control values more than `OUTLIER_MADS` robust deviations from
  the control's median (flags with two values or fewer are left alone). Usually a unit
  mix-up (a percentage among fractions) or a typo.
- `level_shifts`: the KPI's level (each geo divided by its own median, then the median
  across geos) steps by `SHIFT_MIN` or more (in log terms) between the `SHIFT_WINDOW`
  days before a day and the days after, stays moved for twice that window, is flat
  either side (a step, not a seasonal ramp), and total spend didn't move the same way
  by more. Most often a tracking or definition
  change, sometimes a real change in the business; either way the model reads it as
  a change in demand unless it is told.

D652 added two more, for the validator only:

- `spend_scale_jumps`: a channel's spend `SCALE_JUMP`x or more above (or below) its
  usual level for a run of days (a spike) or from a day on (a step). Usually a unit
  slip: cents written as whole currency, or a second currency, on some days only.
- `late_start`: a channel whose first spend is more than `LATE_START_DAYS` days after
  the range starts. A launch, or an export that starts late; the data can't tell which.

D707 added one more, for the validator only:

- `regional_trends`: a geo's share of the KPI grows or shrinks steadily against the
  other geos (`TREND_MIN`+ a year in log share, a Newey-West t of `TREND_T`+ over 7-day
  blocks) while its share of spend didn't move the same way by as much. The model gives
  every geo one shared trend, so media running where sales grow can take the growth
  (on the sparring partner's regional-trend worlds, D704, media credit was about 1.8x
  too high). Fires when flagged geos hold `TREND_SHARE`+ of the KPI. Settings chosen on
  the sparring dev worlds, checked once on fresh ones (`bench/sparring/`, D707).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np

#: Days of silence at the end that can still be late data; longer is "dark".
LATE_DATA_DAYS = 7
#: The window before a channel's last spend used to tell always-on from flighted.
ALWAYS_ON_WINDOW = 28
#: A channel is always-on if it spent on this share of the window's days.
STEADY_SHARE = 0.9


@dataclass(frozen=True)
class SpendEnd:
    kind: Literal["late", "dark"]
    #: Days in the range after the last spend.
    days: int
    #: Index of the last day with spend.
    last: int


def spend_end(daily: np.ndarray) -> SpendEnd | None:
    """How a channel's spend ends, given its national daily spend over the range.

    None if it spends on the last day, never spends, or is a flighted channel
    that's quiet for a few days."""
    active = np.nonzero(np.asarray(daily) > 0)[0]
    if not active.size:
        return None
    last = int(active[-1])
    gap = len(daily) - 1 - last
    if gap <= 0:
        return None
    if gap > LATE_DATA_DAYS:
        return SpendEnd("dark", gap, last)
    window = np.asarray(daily)[max(0, last - ALWAYS_ON_WINDOW + 1) : last + 1]
    if (window > 0).sum() >= STEADY_SHARE * ALWAYS_ON_WINDOW:
        return SpendEnd("late", gap, last)
    return None


def declared_spend_end(
    daily: np.ndarray, start: date, active_to: date | None
) -> tuple[SpendEnd | None, int]:
    """`spend_end` up to a channel's declared `active_to` (D195), as the validator and
    readiness both read it. Returns the result and the index of the last day measured:
    the range's last day, or `active_to` when it's declared earlier. A declared pause
    makes its quiet days expected, so only the days up to it can say late or dark."""
    daily = np.asarray(daily)
    upto = len(daily) - 1
    if active_to is not None:
        cut = (active_to - start).days
        if cut < upto:
            upto = max(cut, -1)
    return spend_end(daily[: upto + 1]), upto


#: A mid-range run of zero spend this long, in an always-on channel, is worth asking about.
GAP_MIN_DAYS = 5
#: Days each side of a gap that must be there to call the channel always-on around it.
GAP_SIDE_MIN = 14


def spend_gaps(daily: np.ndarray) -> list[tuple[int, int]]:
    """(first index, days) of each zero-spend run of `GAP_MIN_DAYS`+ days strictly
    inside a channel's spend, where it spent on `STEADY_SHARE` of the
    `ALWAYS_ON_WINDOW` days before the run and of those after (at least
    `GAP_SIDE_MIN` days each side). Flighted channels' gaps are normal and not listed."""
    on = np.asarray(daily) > 0
    T = len(on)
    out: list[tuple[int, int]] = []
    t = 0
    while t < T:
        if on[t]:
            t += 1
            continue
        u = t
        while u < T and not on[u]:
            u += 1
        if t > 0 and u < T and u - t >= GAP_MIN_DAYS:
            before = on[max(0, t - ALWAYS_ON_WINDOW) : t]
            after = on[u : u + ALWAYS_ON_WINDOW]
            if (
                min(len(before), len(after)) >= GAP_SIDE_MIN
                and before.mean() >= STEADY_SHARE
                and after.mean() >= STEADY_SHARE
            ):
                out.append((t, u - t))
        t = u
    return out


#: Robust deviations (MAD x 1.4826) from a control's median that make a value an outlier.
OUTLIER_MADS = 10.0


def control_outliers(values: np.ndarray) -> np.ndarray:
    """Boolean mask of a control's outlying values (finite values only). Empty mask
    for flags (two distinct values or fewer) and for controls whose MAD is zero."""
    v = np.asarray(values, dtype=float)
    mask = np.zeros(v.shape, dtype=bool)
    fin = np.isfinite(v)
    if fin.sum() < 3 or len(np.unique(v[fin])) <= 2:
        return mask
    med = float(np.median(v[fin]))
    mad = 1.4826 * float(np.median(np.abs(v[fin] - med)))
    if mad <= 0:
        return mask
    mask[fin] = np.abs(v[fin] - med) > OUTLIER_MADS * mad
    return mask


#: Days each side of a candidate step; the step must also hold over twice this.
SHIFT_WINDOW = 21
#: A step in the KPI's log level this big (+25% or -20%) is flagged.
SHIFT_MIN = float(np.log(1.25))
#: The level in the window before the step, and after it, may drift by at most this
#: share of the step (a step, not a seasonal ramp).
SHIFT_FLAT = 0.35


@dataclass(frozen=True)
class LevelShift:
    #: Index of the first day at the new level.
    day: int
    #: KPI after / before (medians over `SHIFT_WINDOW` days).
    kpi_ratio: float
    #: Total spend after / before over the same days (nan when there's none).
    spend_ratio: float


def kpi_level(kpi: np.ndarray) -> np.ndarray:
    """A geo x day KPI matrix (nan unobserved) as one daily level: each geo over its
    own median, then the median across the geos observed that day (nan if none)."""
    import warnings

    k = np.asarray(kpi, dtype=float)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # geos or days with nothing observed
        k = np.where(k > 0, k, np.nan)
        med = np.nanmedian(k, axis=1, keepdims=True) if k.size else k
        rel = k / med
        out = np.full(k.shape[1], np.nan)
        any_obs = np.isfinite(rel).any(axis=0)
        out[any_obs] = np.nanmedian(rel[:, any_obs], axis=0)
    return out


def level_shifts(level: np.ndarray, spend: np.ndarray) -> list[LevelShift]:
    """Days where the KPI level (`kpi_level`) steps by `SHIFT_MIN`+ (log) between the
    `SHIFT_WINDOW` days before and the days from it (medians), stays moved over twice
    that window, is flat either side (a step, not a seasonal ramp: each side's own
    drift under `SHIFT_FLAT` of the step), and total spend didn't move the same way by
    at least as much. The biggest step in each stretch is listed once, biggest first.
    Settings chosen on dev worlds and checked on fresh ones (`bench/messy/`, D650)."""
    with np.errstate(all="ignore"):
        y = np.log(np.asarray(level, dtype=float))
    s = np.asarray(spend, dtype=float)
    W = SHIFT_WINDOW
    T = len(y)

    def med(a: np.ndarray) -> float:
        a = a[np.isfinite(a)]
        return float(np.median(a)) if a.size >= W // 2 else float("nan")

    steps = np.full(T, np.nan)
    for t in range(W, T - W + 1):
        near = med(y[t : t + W]) - med(y[t - W : t])
        far = med(y[t : t + 2 * W]) - med(y[max(0, t - 2 * W) : t])
        if not (np.isfinite(near) and np.isfinite(far)):
            continue
        if abs(near) < SHIFT_MIN or abs(far) < 0.75 * SHIFT_MIN or np.sign(far) != np.sign(near):
            continue
        pre = med(y[t - W : t]) - med(y[t - 2 * W : t - W]) if t >= 2 * W else 0.0
        post = med(y[t + W : t + 2 * W]) - med(y[t : t + W]) if t + 2 * W <= T else 0.0
        if not (np.isfinite(pre) and np.isfinite(post)):
            continue
        if max(abs(pre), abs(post)) > SHIFT_FLAT * abs(near):
            continue
        b, a = s[t - W : t].sum(), s[t : t + W].sum()
        if b > 0 and a > 0:
            ds = np.log(a / b)
            if np.sign(ds) == np.sign(near) and abs(ds) >= abs(near):
                continue  # spend moved at least as much the same way: could be the media
        steps[t] = near
    out: list[LevelShift] = []
    t = 0
    while t < T:
        if not np.isfinite(steps[t]):
            t += 1
            continue
        u = t
        while u < T and np.isfinite(steps[u]):
            u += 1
        best = t + int(np.nanargmax(np.abs(steps[t:u])))
        b, a = s[best - W : best].sum(), s[best : best + W].sum()
        out.append(
            LevelShift(
                best,
                float(np.exp(steps[best])),
                float(a / b) if b > 0 else float("nan"),
            )
        )
        t = u
    return sorted(out, key=lambda s: -abs(np.log(s.kpi_ratio)))


#: Spend this many times a channel's usual level, or this share of it inverted, is a jump.
SCALE_JUMP = 20.0
#: Days either side of a spending day whose spending days set its usual level.
SCALE_WINDOW = 45
#: Spending days a window needs before a day can be judged against it.
SCALE_MIN_DAYS = 7
#: Flagged neighbouring spending days in the same direction no more than this many
#: days apart are one run (steps: flagged days this close are one step).
SCALE_JOIN_DAYS = 7
#: A step: this share of the days after it sit beyond this share of the days before.
STEP_QUANTILE = 0.2
#: A run below the usual level needs this many days: one or two low days are most often
#: partial days (a flight's first or last, a cap), not units.
LOW_MIN_DAYS = 3
#: A spike run must sit this share of `SCALE_JUMP` (in log terms) away from each side.
SIDE_SHARE = 0.75


@dataclass(frozen=True)
class ScaleJump:
    #: "spike": a run of days off the usual level, which comes back. "step": from `first`
    #: on, the level stays `times_usual` of what it was (a slip that never ended, or a
    #: real change of scale).
    kind: Literal["spike", "step"]
    #: Index of the first and last day of the run (the same day for a step).
    first: int
    last: int
    #: Spending days in the run (spike); spending days in the `SCALE_WINDOW` days from
    #: the step (step).
    days: int
    #: Spend over the usual level (median over the run's days; for a step, the medians
    #: after over before): ~100 for cents written as whole currency.
    times_usual: float
    #: A spike touching the channel's first or last spending day, or a step with all of
    #: them on one side inside `SCALE_WINDOW`: either side may be the slip.
    at_edge: bool = False


def _best_split(y: np.ndarray) -> int:
    """Index splitting `y` into the two parts with the least squared deviation from
    their own means (at least 3 values each side)."""
    n = len(y)
    c1, c2 = np.cumsum(y), np.cumsum(y * y)
    best, arg = np.inf, n // 2
    for k in range(3, n - 2):
        a = c2[k - 1] - c1[k - 1] ** 2 / k
        b = (c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / (n - k)
        if a + b < best:
            best, arg = a + b, k
    return arg


def spend_scale_jumps(daily: np.ndarray) -> list[ScaleJump]:
    """Where a channel's spend jumps `SCALE_JUMP`x or more above its usual level, or as
    far below it. Two shapes, both judged on spending days only (a channel going quiet
    is `spend_gaps`'s business):

    - a spike: a run of days that far from the median of the channel's other spending
      days within `SCALE_WINDOW` days either side (at least `SCALE_MIN_DAYS` of them),
      widened over neighbouring spending days nearer the run's level than the usual
      one (near the range's edges the slipped days can be half a window). The window
      is long, so a slip of a few weeks stays a minority of it. The run is kept only
      if it sits `SIDE_SHARE` of the jump or more, the same way, from the median of the
      spending days before it and of those after it (each side with `SCALE_MIN_DAYS`,
      else 3, else the window's median; `times_usual` is against both). A run below needs `LOW_MIN_DAYS` days.
    - a step: nearly all (`1 - STEP_QUANTILE`) of the next `SCALE_WINDOW` days'
      spending days are that far beyond nearly all of the previous ones (a slip that
      never ends, or a real change of scale), dated at the best single split of the
      spend around it. Steps inside or next to a spike are left to the spike.

    Settings from dev worlds (`bench/messy/slips.py`, D652)."""
    x = np.asarray(daily, dtype=float)
    pos = np.flatnonzero(np.isfinite(x) & (x > 0))
    if pos.size <= SCALE_MIN_DAYS:
        return []
    lx = np.log(x[pos])
    cut = float(np.log(SCALE_JUMP))
    q = STEP_QUANTILE
    spikes: list[tuple[int, float]] = []  # (k into pos, log distance from usual)
    steps: list[int] = []  # k into pos
    lo = hi = 0
    for k, i in enumerate(pos):
        while pos[lo] < i - SCALE_WINDOW:
            lo += 1
        while hi < pos.size and pos[hi] <= i + SCALE_WINDOW:
            hi += 1
        before, after = lx[lo:k], lx[k:hi]
        near = np.concatenate([before, after[1:]])
        if near.size >= SCALE_MIN_DAYS:
            r = lx[k] - float(np.median(near))
            if abs(r) >= cut:
                spikes.append((k, r))
        if min(before.size, after.size) >= SCALE_MIN_DAYS:
            up = np.quantile(after, q) - np.quantile(before, 1 - q)
            down = np.quantile(after, 1 - q) - np.quantile(before, q)
            if up >= cut or down <= -cut:
                steps.append(k)

    def joined(a: int, b: int) -> bool:
        return pos[b] - pos[a] <= SCALE_JOIN_DAYS

    out: list[ScaleJump] = []
    runs: list[list[tuple[int, float]]] = []
    for k, r in spikes:
        prev = runs[-1][-1] if runs else None
        # one run: next spending days, same direction, at most SCALE_JOIN_DAYS apart
        if prev and prev[0] == k - 1 and joined(k - 1, k) and np.sign(r) == np.sign(prev[1]):
            runs[-1].append((k, r))
        else:
            runs.append([(k, r)])

    def against_sides(a: int, b: int, usual: float) -> float | None:
        """The run a..b's log distance from the spending days either side of it, outside
        it; None unless it sits `SIDE_SHARE` of the jump or more from each, the same way.
        When a long slip fills most of the window, the normal days next to it look off
        the (slipped) median, but they match their own side; the step dates the slip."""
        sides = [
            lx[int(np.searchsorted(pos, pos[a] - SCALE_WINDOW)) : a],
            lx[b + 1 : int(np.searchsorted(pos, pos[b] + SCALE_WINDOW, side="right"))],
        ]
        level = float(np.median(lx[a : b + 1]))
        # a flighted channel may have few spending days either side: then shorter sides,
        # and with none at all, the window's median the run was flagged against
        sides = [v for v in sides if v.size >= SCALE_MIN_DAYS] or [v for v in sides if v.size >= 3]
        if not sides:
            sides = [np.array([usual])]
        gaps = [level - float(np.median(v)) for v in sides]
        if any(abs(g) < SIDE_SHARE * cut or np.sign(g) != np.sign(gaps[0]) for g in gaps):
            return None
        return level - float(np.median(np.concatenate(sides)))

    spans: list[tuple[int, int, float, bool]] = []  # (first k, last k, usual, above)
    for run in runs:
        ks = [k for k, _ in run]
        level = float(np.median(lx[ks]))
        usual = float(np.median([lx[k] - r for k, r in run]))
        a, b = ks[0], ks[-1]
        if against_sides(a, b, usual) is None:
            continue  # judged before it widens, so normal days beside a slip drop out
        while a > 0 and joined(a - 1, a) and abs(lx[a - 1] - level) < abs(lx[a - 1] - usual):
            a -= 1
        while (
            b < pos.size - 1
            and joined(b, b + 1)
            and abs(lx[b + 1] - level) < abs(lx[b + 1] - usual)
        ):
            b += 1
        if against_sides(a, b, usual) is None:
            a, b = ks[0], ks[-1]  # widened too far: keep the run as flagged
        above = level > usual
        # a run broken by a few days under the bar widens back into its neighbour: merge
        # (same direction, overlapping or next spending days close in time)
        if (
            spans
            and spans[-1][3] == above
            and (a <= spans[-1][1] or (a == spans[-1][1] + 1 and joined(a - 1, a)))
        ):
            a0, b0, u0, _ = spans[-1]
            spans[-1] = (a0, max(b, b0), u0, above)
        else:
            spans.append((a, b, usual, above))
    for a, b, usual, _ in spans:
        r = against_sides(a, b, usual)
        if r is None or (r < 0 and b - a + 1 < LOW_MIN_DAYS):
            continue
        out.append(
            ScaleJump(
                "spike",
                int(pos[a]),
                int(pos[b]),
                b - a + 1,
                float(np.exp(r)),
                at_edge=a == 0 or b == pos.size - 1,
            )
        )
    zones = [(s.first - SCALE_JOIN_DAYS, s.last + SCALE_JOIN_DAYS) for s in out]
    groups: list[list[int]] = []
    for k in steps:
        if groups and joined(groups[-1][-1], k):
            groups[-1].append(k)
        else:
            groups.append([k])
    for g in groups:
        lo = int(np.searchsorted(pos, pos[g[0]] - SCALE_WINDOW))
        hi = int(np.searchsorted(pos, pos[g[-1]] + SCALE_WINDOW, side="right"))
        k = lo + _best_split(lx[lo:hi])
        i = int(pos[k])
        # groups split by a flight's off days can pick the same split: list it once
        if any(a <= i <= b for a, b in zones) or any(j.first == i for j in out):
            continue
        before = lx[np.searchsorted(pos, i - SCALE_WINDOW) : k]
        after = lx[k : np.searchsorted(pos, i + SCALE_WINDOW, side="right")]
        d = float(np.median(after) - np.median(before))
        if abs(d) < cut:
            continue
        lo_k = int(np.searchsorted(pos, i - SCALE_WINDOW))
        hi_k = int(np.searchsorted(pos, i + SCALE_WINDOW, side="right"))
        # every spending day before it (or after it) is in the window: either side may be
        # the slip
        edge = lo_k == 0 or hi_k == pos.size
        out.append(ScaleJump("step", i, i, int(after.size), float(np.exp(d)), at_edge=edge))
    return sorted(out, key=lambda s: s.first)


#: A channel whose first spend is more than this many days into the range starts late.
LATE_START_DAYS = 28


def late_start(daily: np.ndarray) -> int | None:
    """Index of a channel's first spending day when it is more than `LATE_START_DAYS`
    days into the range; None when it spends earlier or never."""
    pos = np.flatnonzero(np.asarray(daily, dtype=float) > 0)
    if pos.size and pos[0] > LATE_START_DAYS:
        return int(pos[0])
    return None


#: A geo's KPI share moving this much a year (log share; about +/-10%) is a trend.
TREND_MIN = 0.10
#: ... with a Newey-West t at least this large (lag `TREND_LAG` blocks).
TREND_T = 4.0
TREND_LAG = 8
#: Flagged geos must hold this share of the KPI for the check to fire.
TREND_SHARE = 0.10
#: Seven-day blocks needed (a year), and geos.
TREND_MIN_BLOCKS = 52
TREND_MIN_GEOS = 3
#: A geo is in the panel when observed (4+ days) in this share of the 7-day blocks; its
#: spend share is read when it and the panel spent in this share of them.
TREND_BLOCK_OBSERVED = 0.9


@dataclass(frozen=True)
class RegionalTrend:
    #: Index into the geos given.
    geo: int
    #: The geo's KPI share change a year (log) and its Newey-West t.
    per_year: float
    t: float
    #: The geo's spend share change a year (log; nan when it has no spend).
    spend_per_year: float
    #: The geo's share of the KPI over the range.
    kpi_share: float


def _hac_slope(y: np.ndarray, x: np.ndarray, lag: int) -> tuple[float, float]:
    """OLS slope of y on x and its Newey-West (Bartlett) t."""
    xc = x - x.mean()
    sxx = float(xc @ xc)
    b = float(xc @ (y - y.mean())) / sxx
    e = y - y.mean() - b * xc
    u = xc * e
    s = float(u @ u)
    for k in range(1, min(lag, len(u) - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(u[k:] @ u[:-k])
    se = np.sqrt(max(s, 0.0)) / sxx
    return b, (b / se if se > 0 else float("inf") if b else 0.0)


def regional_trends(kpi: np.ndarray, spend: np.ndarray) -> list[RegionalTrend]:
    """Geos whose KPI share trends against the rest (`regional_trends` above), biggest
    move first; empty unless flagged geos hold `TREND_SHARE`+ of the KPI. `kpi` and
    `spend` are geo x day (KPI nan where unobserved; spend summed over channels)."""
    k = np.asarray(kpi, dtype=float)
    sp = np.asarray(spend, dtype=float)
    G, T = k.shape
    nb = T // 7
    if G < TREND_MIN_GEOS or nb < TREND_MIN_BLOCKS or sp.shape != k.shape:
        return []
    kb = k[:, : nb * 7].reshape(G, nb, 7)
    n_obs = np.isfinite(kb).sum(axis=2)
    with np.errstate(all="ignore"):
        wk = np.where(n_obs >= 4, np.nansum(kb, axis=2) * 7 / np.maximum(n_obs, 1), np.nan)
    sb = sp[:, : nb * 7].reshape(G, nb, 7).sum(axis=2)
    x = np.arange(nb, dtype=float) * 7 / 365.25
    # The panel: geos observed in 90%+ of the blocks; a block counts when every panel geo
    # is observed in it, so a share's denominator is the same geos throughout (a geo whose
    # KPI starts late, a new market, is left out rather than moving every other share).
    fin = np.isfinite(wk)
    panel = fin.mean(axis=1) >= TREND_BLOCK_OBSERVED
    if panel.sum() < TREND_MIN_GEOS:
        return []
    keep = fin[panel].all(axis=0)
    if keep.sum() < TREND_MIN_BLOCKS:
        return []
    tot = wk[panel][:, keep].sum(axis=0)
    total = float(tot.sum())
    if not total > 0 or (tot <= -0.5 * panel.sum()).any():
        return []
    stot = sb[panel][:, keep].sum(axis=0)
    out = []
    for g in np.flatnonzero(panel):
        y = np.log((np.maximum(wk[g, keep], 0) + 0.5) / (tot + 0.5 * panel.sum()))
        b, t = _hac_slope(y, x[keep], TREND_LAG)
        if not np.isfinite(b) or abs(b) < TREND_MIN or abs(t) < TREND_T:
            continue
        # spend share over the blocks where the geo and the panel both spent (90%+ of
        # them, else unknown: a geo that is often dark can't be said to have followed)
        on = (sb[g, keep] > 0) & (stot > 0)
        bs = float("nan")
        if on.mean() >= TREND_BLOCK_OBSERVED and on.sum() >= TREND_MIN_BLOCKS:
            bs, _ = _hac_slope(np.log(sb[g, keep][on] / stot[on]), x[keep][on], TREND_LAG)
        if np.isfinite(bs) and np.sign(bs) == np.sign(b) and abs(bs) >= abs(b):
            continue  # spend moved there at least as much: could be the media
        out.append(RegionalTrend(int(g), b, t, bs, float(wk[g, keep].sum()) / total))
    if sum(r.kpi_share for r in out) < TREND_SHARE:
        return []
    return sorted(out, key=lambda r: -abs(r.per_year))


__all__ = [
    "ALWAYS_ON_WINDOW",
    "GAP_MIN_DAYS",
    "LATE_START_DAYS",
    "LATE_DATA_DAYS",
    "OUTLIER_MADS",
    "SCALE_JUMP",
    "SCALE_WINDOW",
    "SHIFT_MIN",
    "SHIFT_WINDOW",
    "STEADY_SHARE",
    "LevelShift",
    "RegionalTrend",
    "TREND_MIN",
    "TREND_SHARE",
    "TREND_T",
    "ScaleJump",
    "SpendEnd",
    "control_outliers",
    "declared_spend_end",
    "kpi_level",
    "late_start",
    "level_shifts",
    "regional_trends",
    "spend_end",
    "spend_gaps",
    "spend_scale_jumps",
]
