"""The twins' channel leans for the report (item 5d step 6, D685).

`leans` turns the `report`-setup records of a twin set (`score.run`) into the
`caliper.contracts.twin.TwinLeans` document `caliper report --twin` reads: per channel, the
median over twins of the signed log ROI error, and a lean (over / under) where it is
beyond D684's 0.2 and enough twins scored it. This is the statistic D684's holdout scored
(`bench/twin/holdout.py`, `dev_study.compare_brand`), computed the same way: one value
per twin, the median over twins whose fit scored the channel.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from caliper.contracts.twin import (
    TwinChannelLean,
    TwinDataset,
    TwinFits,
    TwinLeans,
    lean_of,
    not_validated_because,
)
from caliper_sim.twin.shape import BrandShape, describe

#: The setup D684 tested: the report's own.
SETUP = "report"


def leans(
    shape: BrandShape,
    records: Iterable[dict[str, Any]],
    *,
    salt: str,
    n_twins: int,
    sampler: tuple[int, int, int] | None,
) -> TwinLeans:
    recs = [r for r in records if r.get("setup") == SETUP]
    ok = [r for r in recs if r.get("status") == "ok"]
    errs: dict[str, list[float]] = {}
    for r in ok:
        for c in r.get("channels") or []:
            if c.get("scored") and c.get("log_err") is not None:
                errs.setdefault(c["channel"], []).append(float(c["log_err"]))
    fits = TwinFits(
        twins=n_twins,
        fitted=len(ok),
        converged=sum(bool(r.get("converged")) for r in ok),
        errors=sum(r.get("status") == "error" for r in recs),
    )
    sampled = "calibrated" if sampler is None else "override"
    why = not_validated_because(SETUP, sampled, fits.twins, fits.fitted)
    chans = []
    for c in shape.channels:
        e = errs.get(c.channel_id, [])
        med = float(np.median(e)) if e else None
        chans.append(
            TwinChannelLean(
                channel=c.channel_id,
                type=c.type,
                type_source=c.type_source,
                twins_scored=len(e),
                median_signed_log_err=med,
                lean=lean_of(med, len(e)),
            )
        )
    return TwinLeans(
        salt=salt,
        setup=SETUP,
        sampler=sampled,
        dataset=TwinDataset(
            start=shape.start.isoformat(),
            n_days=shape.n_days,
            n_geos=shape.n_geos,
            channels=[c.channel_id for c in shape.channels],
            kpi_name=shape.kpi.name,
            kpi_is_revenue=shape.kpi.is_revenue,
        ),
        described=describe(shape),
        fits=fits,
        channels=chans,
        validated=not why,
        not_validated_because=why,
    )
