"""Wire format between the local side and Modal: datasets and fit results as npz bytes.

Both directions are plain `.npz` (no pickle). Labels and small structured data
travel as UTF-8 JSON stored in a uint8 array under the key `__meta__`.

npz bytes are not stable (zip entries carry timestamps), so identity is never
taken from them: `dataset_hash` hashes the array contents and labels instead.

`kpi_observed` (which KPI cells are real) and `geo_coverage` travel and are
hashed whenever a dataset has them, so two datasets that differ only in which
cells were observed never share a cache entry (datasets without them hash as
before, so earlier cache entries and fixtures stay valid).

Snapshots are stored in the service's format (`caliper.datasets.freeze`, meta
under `meta`); `dataset_from_npz` reads both, so a frozen snapshot file can be
passed straight to `caliper fit --dataset`.
"""

from __future__ import annotations

import io
import json
from datetime import date
from typing import Any

import numpy as np

from caliper.contracts import Diagnostics, Estimate
from caliper.engines import (
    WIRE_VERSION,
    FitOutput,
    MMMDataset,
    dataset_hash,
)
from caliper.engines import (
    dataset_arrays as _dataset_arrays,
)
from caliper.engines import (
    dataset_meta as _dataset_meta,
)

__all__ = ["WIRE_VERSION", "dataset_from_npz", "dataset_hash", "dataset_to_npz"]

META_KEY = "__meta__"
DRAW_PREFIX = "draw/"


def _pack_meta(meta: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)


def _unpack_meta(arr: np.ndarray) -> dict[str, Any]:
    return json.loads(arr.tobytes().decode())


def _savez(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _loadz(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# --- datasets ---------------------------------------------------------------


def dataset_to_npz(data: MMMDataset) -> bytes:
    return _savez({**_dataset_arrays(data), META_KEY: _pack_meta(_dataset_meta(data))})


#: Meta key in the service's frozen snapshots (`caliper.datasets._to_npz`).
SNAPSHOT_META_KEY = "meta"


def dataset_from_npz(blob: bytes) -> MMMDataset:
    """A dataset from wire bytes, or from a snapshot frozen by `caliper.datasets.freeze`."""
    z = _loadz(blob)
    if META_KEY not in z and SNAPSHOT_META_KEY in z:
        from caliper.datasets import _from_npz

        return _from_npz(blob)
    if META_KEY not in z:
        raise ValueError("not a Caliper dataset: no metadata entry in the npz")
    meta = _unpack_meta(z.pop(META_KEY))
    if meta.get("wire_version") != WIRE_VERSION:
        raise ValueError(f"unsupported dataset wire version {meta.get('wire_version')!r}")
    return MMMDataset(
        dates=[date.fromisoformat(d) for d in meta["dates"]],
        geos=meta["geos"],
        channels=meta["channels"],
        kpi=z["kpi"],
        spend=z["spend"],
        population=z["population"],
        exposure=z.get("exposure"),
        controls=z.get("controls"),
        control_names=meta["control_names"],
        revenue_per_kpi=meta["revenue_per_kpi"],
        snapshot_id=meta["snapshot_id"],
        kpi_observed=z.get("kpi_observed"),
        geo_coverage=meta.get("geo_coverage") or {},
    )


# --- results ----------------------------------------------------------------


def fit_to_npz(out: FitOutput) -> bytes:
    meta = {
        "wire_version": WIRE_VERSION,
        "estimates": [e.model_dump(mode="json") for e in out.estimates],
        "diagnostics": out.diagnostics.model_dump(mode="json"),
        "engine_version": out.engine_version,
        "wall_seconds": out.wall_seconds,
        "extra": out.extra,
    }
    arrays = {f"{DRAW_PREFIX}{k}": np.asarray(v) for k, v in out.draws.items()}
    return _savez({**arrays, META_KEY: _pack_meta(meta)})


def fit_from_npz(blob: bytes) -> FitOutput:
    z = _loadz(blob)
    meta = _unpack_meta(z.pop(META_KEY))
    if meta.get("wire_version") != WIRE_VERSION:
        raise ValueError(f"unsupported result wire version {meta.get('wire_version')!r}")
    draws = {k[len(DRAW_PREFIX) :]: v for k, v in z.items() if k.startswith(DRAW_PREFIX)}
    return FitOutput(
        estimates=[Estimate.model_validate(e) for e in meta["estimates"]],
        diagnostics=Diagnostics.model_validate(meta["diagnostics"]),
        draws=draws,
        engine_version=meta["engine_version"],
        wall_seconds=float(meta["wall_seconds"]),
        extra=meta.get("extra") or {},
    )
