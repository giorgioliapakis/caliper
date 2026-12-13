"""Geo experiments: design and readout (brief section 6.6).

    from caliper.geo import design, readout
    designs = design(frame, GeoDesignRequest(...))
    result = readout(frame, GeoReadoutRequest(design=designs.designs[0], ...))

`frame` is a long table with `date`, `geo`, the KPI column and one spend
column per channel (see `caliper.geo.data`). The work runs in an engine
(`GeoEngine`): by default the Rust port of meridian-geox 1.0.1
(`engine/geo`). `oracles/test_geo.py` checks the data preparation and
every deterministic engine step against the reference (relative tolerance
1e-9 given the same random draws) and the engine's own random designs in
distribution. `MeridianGeoxEngine` runs the reference itself (needs
the `geo-oracle` dependency group) for comparison.

A readout reports each requested method (TBR, classic TBR, trimmed match)
and whether they agree; see `caliper.contracts.geo` for what each term means.
"""

from __future__ import annotations

from caliper.geo.data import GeoPanel, check_quality
from caliper.geo.engines import ENGINES, GeoEngine, MeridianGeoxEngine, RustGeoEngine, get_engine
from caliper.geo.extensions import (
    CooldownCellBreakdown,
    CooldownReadoutResult,
    HaloKpiSummary,
    HaloReadoutResult,
    MultiCellCurveSummary,
    MultiCellPoint,
    PulsedGeoSchedule,
    PulsedGeoWave,
    design_multicell,
    design_pulsed_geo,
    readout_halo,
    readout_with_cooldown,
    summarize_multicell_curve,
)
from caliper.geo.service import agreement, design, readout

__all__ = [
    "CooldownCellBreakdown",
    "CooldownReadoutResult",
    "ENGINES",
    "GeoEngine",
    "GeoPanel",
    "HaloKpiSummary",
    "HaloReadoutResult",
    "MeridianGeoxEngine",
    "MultiCellCurveSummary",
    "MultiCellPoint",
    "PulsedGeoSchedule",
    "PulsedGeoWave",
    "RustGeoEngine",
    "agreement",
    "check_quality",
    "design",
    "design_multicell",
    "design_pulsed_geo",
    "get_engine",
    "readout",
    "readout_halo",
    "readout_with_cooldown",
    "summarize_multicell_curve",
]
