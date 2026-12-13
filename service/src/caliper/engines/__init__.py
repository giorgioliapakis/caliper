"""The engine contract (brief section 5): fit(spec, data) -> result.

Every MMM engine (Meridian adapter, PyMC-Marketing adapter, the Rust engine)
implements `Engine`. The service picks one per component in config, so two
can run side by side on the same data for comparison.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

import numpy as np

from caliper.contracts import Diagnostics, Estimate, ModelSpec


@dataclass
class MMMDataset:
    """Dense arrays an MMM engine needs. Shapes use T periods, G geos, C channels, K controls.

    `kpi` is the modelled KPI (revenue, or conversions with `revenue_per_kpi`).
    `spend` is in the reporting currency. `exposure` (impressions or similar) is
    optional; engines fall back to spend.
    """

    dates: list[date]
    geos: list[str]
    channels: list[str]
    kpi: np.ndarray  # (G, T)
    spend: np.ndarray  # (G, T, C)
    population: np.ndarray  # (G,)
    exposure: np.ndarray | None = None  # (G, T, C)
    controls: np.ndarray | None = None  # (G, T, K)
    control_names: list[str] = field(default_factory=list)
    revenue_per_kpi: float | None = None
    snapshot_id: str | None = None
    kpi_observed: np.ndarray | None = None  # (G, T) bool; False where the KPI is missing, not zero
    geo_coverage: dict[str, float] = field(
        default_factory=dict
    )  # channel -> share of spend in known geos

    def __post_init__(self) -> None:
        g, t, c = len(self.geos), len(self.dates), len(self.channels)
        if self.kpi.shape != (g, t):
            raise ValueError(f"kpi shape {self.kpi.shape} != {(g, t)}")
        if self.spend.shape != (g, t, c):
            raise ValueError(f"spend shape {self.spend.shape} != {(g, t, c)}")
        if self.population.shape != (g,):
            raise ValueError(f"population shape {self.population.shape} != {(g,)}")
        if self.exposure is not None and self.exposure.shape != (g, t, c):
            raise ValueError("exposure shape must match spend")
        if self.controls is not None and self.controls.shape[:2] != (g, t):
            raise ValueError("controls must be (G, T, K)")

    def head(self, n_periods: int) -> MMMDataset:
        """The first n periods (for holdout evaluation)."""
        cut = slice(0, n_periods)
        return MMMDataset(
            dates=self.dates[cut],
            geos=self.geos,
            channels=self.channels,
            kpi=self.kpi[:, cut],
            spend=self.spend[:, cut],
            population=self.population,
            exposure=None if self.exposure is None else self.exposure[:, cut],
            controls=None if self.controls is None else self.controls[:, cut],
            control_names=self.control_names,
            revenue_per_kpi=self.revenue_per_kpi,
            snapshot_id=None,
            kpi_observed=None if self.kpi_observed is None else self.kpi_observed[:, cut],
            geo_coverage=self.geo_coverage,
        )

    def content_hash(self) -> str:
        """Hash of every input an engine can see: labels, dates, arrays and metadata."""
        import hashlib
        import json

        h = hashlib.sha256()
        meta = {
            "dates": [d.isoformat() for d in self.dates],
            "geos": self.geos,
            "channels": self.channels,
            "controls": self.control_names,
            "revenue_per_kpi": self.revenue_per_kpi,
            "geo_coverage": self.geo_coverage,
        }
        h.update(json.dumps(meta, sort_keys=True).encode())
        for arr in (
            self.kpi,
            self.spend,
            self.population,
            self.exposure,
            self.controls,
            self.kpi_observed,
        ):
            if arr is None:
                h.update(b"|none|")
            else:
                a = np.ascontiguousarray(arr)
                h.update(f"|{a.dtype}{a.shape}|".encode() + a.tobytes())
        return h.hexdigest()


@dataclass
class FitOutput:
    """What an engine returns. Draws are keyed by parameter name, each (chains, draws, ...)."""

    estimates: list[Estimate]
    diagnostics: Diagnostics
    draws: dict[str, np.ndarray]
    engine_version: str
    wall_seconds: float
    extra: dict = field(default_factory=dict)


class Engine(Protocol):
    name: str
    implementation: str  # rust | python | r

    def version(self) -> str: ...

    def fit(self, spec: ModelSpec, data: MMMDataset) -> FitOutput: ...


ENGINES: dict[str, Engine] = {}


def register(engine: Engine) -> Engine:
    ENGINES[engine.name] = engine
    return engine


#: Fit engines `caliper fit` can run, by name: a factory taking the compute variant
#: (None or "cpu", "gpu"). The Caliper engine registers itself here
#: (`caliper.engines.caliper_rust`); caliper-adapters registers Meridian and
#: PyMC-Marketing the same way (D160).
FIT_ENGINES: dict[str, Callable[[str | None], Any]] = {}
#: The engine `caliper fit` uses when none is named (D160).
DEFAULT_FIT_ENGINE = "caliper"


def register_fit_engine(name: str, factory: Callable[[str | None], Any]) -> None:
    FIT_ENGINES[name] = factory


def fit_engines() -> dict[str, Callable[[str | None], Any]]:
    """Every registered fit engine (imports the built-in one and the plugins first)."""
    import importlib

    from caliper.plugins import load_plugins

    importlib.import_module("caliper.engines.caliper_rust")
    load_plugins()
    return FIT_ENGINES


# --- content hash of a dataset (the wire format's identity, D66) ----------------

WIRE_VERSION = "1"


def dataset_meta(data: MMMDataset) -> dict[str, Any]:
    return {
        "wire_version": WIRE_VERSION,
        "dates": [d.isoformat() for d in data.dates],
        "geos": list(data.geos),
        "channels": list(data.channels),
        "control_names": list(data.control_names),
        "revenue_per_kpi": data.revenue_per_kpi,
        "snapshot_id": data.snapshot_id,
        **({"geo_coverage": dict(data.geo_coverage)} if data.geo_coverage else {}),
    }


#: A region's KPI per person is floored at this share of the median region's, so a region
#: that barely sells gets a small scale, not a near-zero one that blows up its media.
KPI_SCALE_FLOOR = 0.1


def model_population(
    geo_scale: str | None, data: MMMDataset, holdout_periods: int = 0
) -> np.ndarray:
    """The per-region scale an engine divides KPI and media by (`ModelSpec.geo_scale`).

    Unset or 'population': the regions' population (Meridian's). 'kpi': each region's
    population times its mean observed KPI per person, rescaled to sum to the total
    population (D381), so the additive baseline tau_g + mu_t holds for a baseline that is
    the region's level times a national shape. Only the training window counts: the last
    `holdout_periods` periods are left out, so a holdout can't leak into the fit (D390).
    A region with no observed or no positive KPI gets the median region's KPI per person,
    and no region goes below `KPI_SCALE_FLOOR` of it."""
    pop = np.asarray(data.population, dtype=np.float64)
    if geo_scale in (None, "population"):
        return pop
    if geo_scale != "kpi":
        raise ValueError(f"unknown geo_scale {geo_scale!r}")
    kpi = np.asarray(data.kpi, dtype=np.float64)
    obs = np.isfinite(kpi)
    if data.kpi_observed is not None:
        obs &= np.asarray(data.kpi_observed, dtype=bool)
    if holdout_periods:
        obs[:, kpi.shape[1] - holdout_periods :] = False
    n = obs.sum(axis=1)
    lvl = np.where(n > 0, np.where(obs, kpi, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)
    rate = lvl / np.where(pop > 0, pop, np.nan)
    good = np.isfinite(rate) & (rate > 0)
    if not good.any():
        raise ValueError("geo_scale 'kpi' needs a positive observed KPI in some region")
    mid = float(np.median(rate[good]))
    rate = np.maximum(np.where(good, rate, mid), KPI_SCALE_FLOOR * mid)
    scale = pop * rate
    return np.ascontiguousarray(scale / scale.sum() * pop.sum())


def dataset_arrays(data: MMMDataset) -> dict[str, np.ndarray]:
    arrays = {
        "kpi": np.asarray(data.kpi, dtype=np.float64),
        "spend": np.asarray(data.spend, dtype=np.float64),
        "population": np.asarray(data.population, dtype=np.float64),
    }
    if data.exposure is not None:
        arrays["exposure"] = np.asarray(data.exposure, dtype=np.float64)
    if data.controls is not None:
        arrays["controls"] = np.asarray(data.controls, dtype=np.float64)
    if data.kpi_observed is not None:
        arrays["kpi_observed"] = np.asarray(data.kpi_observed, dtype=bool)
    return arrays


def dataset_hash(data: MMMDataset) -> str:
    """Content hash of a dataset: labels plus every array's dtype, shape and bytes.

    `snapshot_id` is excluded: it names the data, it isn't the data.
    """
    import hashlib
    import json

    h = hashlib.sha256()
    meta = dataset_meta(data)
    meta.pop("snapshot_id")
    h.update(json.dumps(meta, sort_keys=True).encode())
    for name, arr in sorted(dataset_arrays(data).items()):
        a = np.ascontiguousarray(arr)
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()
