"""Recoverability (D501): how well ROI was recovered on simulated brands like this one.

A frozen table (`recoverability.json`, built by `bench/trust/recoverability.py` from the
converge study's committed eval channels, D388-D389) gives, per model configuration
(regions scaled by KPI or by population), business model and data profile, the median
|log error| of the posterior median ROI against the business truth and how often the
model's own 90% interval held it. SBC's results (D338) are quoted beside it. The cell is
the prior for every claim of the fit; the claim's own data (how its spend varies, whether
it follows demand, whether its effect would stand out) comes from readiness.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

TABLE_PATH = Path(__file__).with_name("recoverability.json")


@cache
def table(path: Path = TABLE_PATH) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def profile_for(n_weeks: int, n_geos: int, n_channels: int) -> tuple[str, str]:
    """The data profile a fit is like (`caliper.expect`'s matching), and a note. The table
    has no large worlds, so large data is read as typical (and said so)."""
    from caliper.expect import match_profile

    best = match_profile(7 * n_weeks, n_geos, n_channels)[0]["profile"]
    if best == "large":
        return "typical", "large data, read as typical (the table has no large worlds)"
    return best, f"{best} data"


def lookup(
    geo_scale: str | None, business_model: str | None, profile: str, path: Path = TABLE_PATH
) -> dict[str, Any] | None:
    """The most specific cell with enough worlds: business model and profile, then the
    business model, then the profile over every model, then everything."""
    t = table(path)
    if t is None:
        return None
    arm = "kpi" if geo_scale == "kpi" else "population"
    cells = t["arms"][arm]
    bm = business_model or "all"
    for key in (f"{bm}/{profile}", f"{bm}/all", f"all/{profile}", "all/all"):
        c = cells.get(key)
        if c is not None and c["n_worlds"] >= t.get("min_worlds", 1):
            sbc = t.get("sbc", {})
            return {
                **c,
                "cell": key,
                "arm": arm,
                "version": t["version"],
                "sbc_brand_coverage_90": (sbc.get("brand_coverage_90_by_business_model") or {}).get(
                    business_model or "", sbc.get("brand_coverage_90_all")
                ),
                "sbc_exact": sbc.get("exact"),
            }
    return None


__all__ = ["TABLE_PATH", "lookup", "profile_for", "table"]
