"""Errors the adapters raise before any Modal call, each with the envelope code it maps to.

The shared ones (`AdapterError`, `UnsupportedSpecError`, `TimeGrainError`,
`GeoInvariantError`) are the service's `caliper.engines.errors`, so the Caliper engine
and the reference engines refuse a request with the same code.
"""

from __future__ import annotations

from caliper.engines.errors import (
    CollinearChannelsError,
    GeoInvariantError,
    TimeGrainError,
    UnsupportedSpecError,
)
from caliper.engines.errors import FitInputError as AdapterError

__all__ = [
    "AdapterError",
    "CollinearChannelsError",
    "DatasetError",
    "GeoInvariantError",
    "KpiUnobservedError",
    "TimeGrainError",
    "UnsupportedSpecError",
]


class DatasetError(AdapterError):
    """The dataset can't be found, read or matched to its recorded hash."""

    code = "E_DATASET"


class KpiUnobservedError(AdapterError):
    """Some geo x period KPI cells are missing. The reference engines can't mask them (the
    Caliper engine can, D127), so a reference fit is refused."""

    code = "E_KPI_UNOBSERVED"
