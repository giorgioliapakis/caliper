"""The forecast-act-check predictions' arithmetic (queue item 8; D688-D692).

Frozen on the simulator's dev worlds and confirmed once on a fresh holdout (D691, D692):

- the KPI forecast over the 26 weeks of a plan: centre `seasonal` (the fit's non-media part
  carried forward a year on, level-adjusted; `last4` with under 56 fitted weeks) plus media
  under the plan from the fit's response curves plus observation noise; its 80% and 90%
  ranges from the `naive_shrunk` band (D690): the median times exp(q * sqrt(max(s, floor)^2
  + m^2)), `s` the brand's own 4-week-mean forecaster's error on its KPI history, the pooled
  band where the history is too short for `s`;
- the chance of a gain and quantiles of a hypothetical budget shift, recalibrated through
  the dev PITs' empirical CDF (D688). The report's own suggested shift is not recalibrated
  (D691's amendment, D692): it states its raw numbers beside the shipped plan's measured
  reliability.

`bench/forecast/` holds the studies; a test checks this file's numbers against
`bench/forecast/frozen.json`. Everything here is a pure function of its inputs.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np

CALIBRATION_FILE = Path(__file__).with_name("calibration.json")
#: weeks the KPI forecast covers (the only window the holdout judged)
KPI_WEEKS = 26
#: weeks of the level the seasonal centre and the naive forecaster average
LEVEL_WEEKS = 4
#: the naive forecaster's window (13 weeks, as `bench/forecast/kpi_band.py`)
NAIVE_WINDOW = 13
#: the ranges the KPI forecast states (D692: no 50% range)
KPI_LEVELS = ("0.8", "0.9")


@cache
def calibration() -> dict:
    return json.loads(CALIBRATION_FILE.read_text())


# --- the KPI forecast -------------------------------------------------------------------------


def national(kpi: np.ndarray, observed: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(national weekly KPI, weeks known in every region) from a (G, T) KPI array."""
    k = np.isfinite(np.asarray(kpi, float))
    if observed is not None:
        k &= np.asarray(observed, bool)
    y = np.where(k, np.asarray(kpi, float), 0.0).sum(axis=0)
    return y, k.all(axis=0)


def naive_scale(y: np.ndarray, full: np.ndarray) -> float | None:
    """The brand's own forecast error: at every origin of the history whose weeks are all
    known, the mean of the 4 weeks before it times 13 forecasts the next 13 weeks' total;
    the root mean square of log(actual / forecast). None with no usable origin (a history
    under 17 weeks, or gaps everywhere)."""
    lw, h = LEVEL_WEEKS, NAIVE_WINDOW
    errs = []
    for o in range(lw, len(y) - h + 1):
        if not full[o - lw : o + h].all():
            continue
        f = y[o - lw : o].mean() * h
        a = y[o : o + h].sum()
        if f > 0 and a > 0:
            errs.append(float(np.log(a / f)))
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else None


def seasonal_nonmedia(nm: np.ndarray, weeks: np.ndarray) -> tuple[np.ndarray, str]:
    """(N, len(weeks)): the non-media part `nm` (N draws x T fitted weeks) carried to the
    future fitted-axis weeks `weeks` (all >= T). With 56+ fitted weeks and every target
    week within a year of the data's end, the same weeks a year earlier shifted by the
    change in level (the last 4 weeks against the same 4 weeks a year before); otherwise
    the last 4 weeks' mean, held flat. Returns the rule used."""
    n, t_n = nm.shape
    last4 = nm[:, t_n - LEVEL_WEEKS :].mean(axis=1)
    if t_n >= 52 + LEVEL_WEEKS and (weeks - 52 < t_n).all():
        ago = nm[:, t_n - 52 - LEVEL_WEEKS : t_n - 52].mean(axis=1)
        return nm[:, weeks - 52] + (last4 - ago)[:, None], "seasonal"
    return np.repeat(last4[:, None], len(weeks), axis=1), "last4"


def kpi_ranges(median: float, scale: float | None) -> tuple[dict[str, list[float]], str]:
    """The 80% and 90% ranges around the forecast's median: the `naive_shrunk` band with
    the brand's scale, the pooled band without one. Returns ({level: [lo, hi]}, band)."""
    k = calibration()["kpi"]
    out = {}
    if scale is not None:
        s = float(np.sqrt(max(scale, k["floor"]) ** 2 + k["m"] ** 2))
        for lv in KPI_LEVELS:
            zl, zh = k["naive_shrunk"][lv]
            out[lv] = [float(median * np.exp(zl * s)), float(median * np.exp(zh * s))]
        return out, "naive_shrunk"
    for lv in KPI_LEVELS:
        pl, ph = k["pooled"][lv]
        out[lv] = [float(median * np.exp(pl)), float(median * np.exp(ph))]
    return out, "pooled"


# --- shifts ---------------------------------------------------------------------------------


def _pits(pits: np.ndarray | list[float] | None) -> np.ndarray:
    """The sorted PITs of a map: D692's shift map by default, else the ones given (item 9's
    per-direction maps, `scenarios.py`)."""
    src = calibration()["shift"]["pits"] if pits is None else pits
    return np.sort(np.asarray(src, float))


def _map(p: np.ndarray | float, pits: np.ndarray | list[float] | None = None) -> np.ndarray:
    """R, the dev PITs' empirical CDF."""
    x = _pits(pits)
    return np.searchsorted(x, p, side="right") / len(x)


def recalibrated_chance(chance: float, pits: np.ndarray | list[float] | None = None) -> float:
    """A stated chance of a gain `c`, recalibrated: 1 - R(1 - c) (D691)."""
    return float(1 - _map(1 - float(chance), pits))


def recalibrated_range(
    gains: np.ndarray, level: float, pits: np.ndarray | list[float] | None = None
) -> list[float] | None:
    """The central `level` range of a shift's gain draws, recalibrated: the draws'
    quantiles at R^-1((1 -+ level) / 2) (D691). None when the recalibrated range reaches
    past the draws (the map's tails are flat there)."""
    pits = _pits(pits)
    n = len(pits)
    a = (1 - level) / 2
    out = []
    # the PITs p with a <= R(p) <= 1 - a: from the smallest whose R reaches a to the
    # largest whose R stays within 1 - a (D691's coverage rule)
    for i in (int(np.ceil(a * n - 1e-9)) - 1, int(np.floor((1 - a) * n + 1e-9)) - 1):
        p = float(pits[min(max(i, 0), n - 1)])
        if not 0 < p < 1:
            return None
        out.append(float(np.quantile(np.asarray(gains, float), p)))
    return out


def raw_summary(gains: np.ndarray) -> dict:
    """A shift's gain draws as stated: mean, median, 80% and 90% central ranges, chance
    of a gain."""
    g = np.asarray(gains, float)
    return {
        "mean": float(g.mean()),
        "median": float(np.median(g)),
        "ranges": {
            "0.8": [float(x) for x in np.quantile(g, [0.1, 0.9])],
            "0.9": [float(x) for x in np.quantile(g, [0.05, 0.95])],
        },
        "chance_gain": float((g > 0).mean()),
    }
