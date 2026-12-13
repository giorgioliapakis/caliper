"""The model spec `caliper report` fits when none is given (D644).

It is the configuration the calibrated intervals were learned on
(`caliper.interval_calibration.CALIBRATED_CONFIG`, the lab's `loop._spec`): weekly,
geometric adstock with an 8-week max lag, Hill saturation, one knot per 4 weeks, regions
scaled by their mean KPI, spend (not exposure), no holdout and 4 chains of 1000 warmup and
1000 draws. A fit with that spec gets the calibrated interval in range; any other spec gets
the widest widening, so the report's default is the one Caliper has evidence for.
"""

from __future__ import annotations

from typing import Any

from caliper.contracts import ModelSpec
from caliper.interval_calibration import CALIBRATED_CONFIG


def default_spec(manifest: Any, load_summary: dict[str, Any], *, seed: int = 1) -> ModelSpec:
    """The calibrated-configuration spec for a dataset, from its `dataset.yaml`
    (`DataManifest`) and the summary `caliper data load` printed. Every channel in the load,
    every control, no ROI priors. A channel with no spend in the load is left out: there is
    nothing to estimate it from, and the engine refuses an all-zero channel."""
    cfg = CALIBRATED_CONFIG
    n_weeks = int(load_summary["days"]) // 7
    channels = [
        c["channel_id"] for c in load_summary["channels"] if (c.get("spend_in_geos") or 0) > 0
    ]
    smp = cfg["sampler"]
    return ModelSpec.model_validate(
        {
            "kpi": manifest.kpi.name,
            "kpi_is_revenue": bool(manifest.kpi.is_revenue),
            "time_grain": cfg["time_grain"],
            "geo_level": manifest.geo_unit,
            "channels": [
                {
                    "name": ch,
                    "spend_column": ch,
                    "adstock": {"family": cfg["adstock"], "max_lag": cfg["max_lag"]},
                    "saturation": {"family": cfg["saturation"]},
                }
                for ch in channels
            ],
            "controls": list(load_summary.get("controls") or []),
            "seasonality": cfg["seasonality"],
            "knots": max(1, n_weeks // cfg["knot_spacing_weeks"]),
            "geo_scale": cfg["geo_scale"],
            "holdout": {"last_n_periods": 0},
            "sampler": {
                "chains": smp["chains"],
                "warmup": smp["warmup"],
                "draws": smp["draws"],
                "seed": seed,
            },
        }
    )
