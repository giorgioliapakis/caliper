"""A loaded snapshot as the long geo frame `caliper.geo` reads (D401).

The snapshot holds dense arrays (geo x day x channel). The geo engine reads a long
table: `date`, `geo`, the KPI and one spend column per channel. A KPI cell the
company marked unobserved isn't zero (D111): the frame has 0 there so the engine can
read it, and every date with an unobserved cell is returned as a date to leave out,
so neither the design nor the readout learns from it.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from caliper.engines import MMMDataset

KPI = "kpi"


def snapshot_frame(ds: MMMDataset) -> tuple[pd.DataFrame, list[date]]:
    """(frame, dates with an unobserved KPI cell). Daily snapshots only."""
    if len(ds.dates) > 1 and (ds.dates[1] - ds.dates[0]).days != 1:
        raise ValueError(
            "geo tests need daily data; this snapshot is not daily "
            f"({ds.dates[0]} then {ds.dates[1]})"
        )
    g, t = len(ds.geos), len(ds.dates)
    kpi = np.asarray(ds.kpi, dtype=float)
    observed = (
        np.ones((g, t), dtype=bool) if ds.kpi_observed is None else np.asarray(ds.kpi_observed)
    )
    observed = observed & np.isfinite(kpi)
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(np.tile(np.array(ds.dates, dtype="datetime64[D]"), g)),
            "geo": np.repeat(np.array(ds.geos, dtype=object), t),
            KPI: np.where(observed, np.nan_to_num(kpi, nan=0.0), 0.0).reshape(-1),
        }
    )
    for c, ch in enumerate(ds.channels):
        frame[ch] = np.asarray(ds.spend[:, :, c], dtype=float).reshape(-1)
    gaps = [ds.dates[i] for i in np.flatnonzero(~observed.all(axis=0))]
    return frame, gaps


def window(frame: pd.DataFrame, start: date | None = None, end: date | None = None) -> pd.DataFrame:
    """Rows from `start` to `end`, inclusive."""
    m = np.ones(len(frame), dtype=bool)
    if start is not None:
        m &= (frame["date"] >= pd.Timestamp(start)).to_numpy()
    if end is not None:
        m &= (frame["date"] <= pd.Timestamp(end)).to_numpy()
    return frame[m]
