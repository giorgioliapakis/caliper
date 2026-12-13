"""Checks for reference fits: the shared ones, plus the one only the references need.

The calendar check and the daily -> weekly `conform()` are the service's
(`caliper.engines.checks`, shared with the Caliper engine), re-exported here.

Only the reference engines refuse unobserved KPI cells. Neither Meridian 2.1 nor
PyMC-Marketing 1.2 can leave a cell out of the likelihood without it still shaping
the model (Meridian's `holdout_id` masks the likelihood but its KPI scaling still
reads every cell; PyMC-Marketing rewrites NaN targets to 0), so unobserved cells are
refused, never zero-filled. The Caliper engine masks them properly (D127).
"""

from __future__ import annotations

import numpy as np

from caliper.engines import MMMDataset
from caliper.engines.checks import (
    ADJECTIVE,
    STEP_DAYS,
    cadence,
    conform,
    geo_invariant_inputs,
    require_geo_variation,
    require_grain,
    require_separable_channels,
)
from caliper_adapters.errors import KpiUnobservedError

__all__ = [
    "ADJECTIVE",
    "MAX_CELLS_NAMED",
    "STEP_DAYS",
    "cadence",
    "conform",
    "geo_invariant_inputs",
    "require_geo_variation",
    "require_grain",
    "require_observed_kpi",
    "require_separable_channels",
]

#: Cells named in an E_KPI_UNOBSERVED hint; the message gives the total.
MAX_CELLS_NAMED = 10


def require_observed_kpi(data: MMMDataset) -> None:
    """Refuse a dataset with any unobserved KPI cell, naming the cells."""
    if data.kpi_observed is None:
        bad = ~np.isfinite(np.asarray(data.kpi, dtype=float))
    else:
        bad = ~np.asarray(data.kpi_observed, dtype=bool) | ~np.isfinite(
            np.asarray(data.kpi, dtype=float)
        )
    if not bad.any():
        return
    cells = [
        f"{data.geos[g]} {data.dates[t].isoformat()}" for g, t in zip(*np.nonzero(bad), strict=True)
    ]
    named = ", ".join(cells[:MAX_CELLS_NAMED])
    more = f" and {len(cells) - MAX_CELLS_NAMED} more" if len(cells) > MAX_CELLS_NAMED else ""
    raise KpiUnobservedError(
        f"{len(cells)} of {bad.size} geo x period KPI cells are unobserved: {named}{more}",
        hint=f"Unobserved cells: {named}{more}. Meridian and PyMC-Marketing can't leave missing "
        "KPI cells out of the model, so they refuse them. Fit with the Caliper engine (the "
        "default, `--engine caliper`), which leaves them out properly; or fix the KPI source "
        "and load the data again (first-load skill). Missing KPI is never treated as zero.",
    )
