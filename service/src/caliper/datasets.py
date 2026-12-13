"""Freeze an `MMMDataset` as a snapshot, and load it back.

Datasets come from the input data contract (`caliper data load`,
`caliper.data.load`, D113): a contiguous calendar over the company's complete
range, missing KPI days marked unobserved (`kpi_observed`), never zero.
Snapshots are immutable, content-addressed and stored in object storage, so a
run can be replayed on exactly the data it saw.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, date, datetime

import numpy as np
from sqlalchemy.orm import Session

from caliper.db.models import DataSnapshot
from caliper.engines import MMMDataset


def _to_npz(ds: MMMDataset) -> bytes:
    buf = io.BytesIO()
    arrays = {
        k: v
        for k, v in {
            "kpi": ds.kpi,
            "spend": ds.spend,
            "population": ds.population,
            "exposure": ds.exposure,
            "controls": ds.controls,
            "kpi_observed": ds.kpi_observed,
        }.items()
        if v is not None
    }
    meta = {
        "dates": [d.isoformat() for d in ds.dates],
        "geos": ds.geos,
        "channels": ds.channels,
        "control_names": ds.control_names,
        "revenue_per_kpi": ds.revenue_per_kpi,
        "geo_coverage": ds.geo_coverage,
    }
    np.savez_compressed(
        buf, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays
    )
    return buf.getvalue()


def _from_npz(data: bytes) -> MMMDataset:
    z = np.load(io.BytesIO(data))
    meta = json.loads(bytes(z["meta"]).decode())
    get = lambda k: z[k] if k in z.files else None  # noqa: E731
    return MMMDataset(
        dates=[date.fromisoformat(d) for d in meta["dates"]],
        geos=meta["geos"],
        channels=meta["channels"],
        kpi=z["kpi"],
        spend=z["spend"],
        population=z["population"],
        exposure=get("exposure"),
        controls=get("controls"),
        control_names=meta["control_names"],
        revenue_per_kpi=meta["revenue_per_kpi"],
        kpi_observed=get("kpi_observed"),
        geo_coverage=meta["geo_coverage"],
    )


def freeze(session: Session, ds: MMMDataset, workspace_id: str | None = None, cfg=None) -> str:
    """Store the dataset immutably and register it. Returns its snapshot id (idempotent)."""
    import obstore

    from caliper.storage import get_store

    content = ds.content_hash()
    snap_id = f"snap_{content[:24]}"
    ds.snapshot_id = snap_id
    store, url = get_store(cfg)
    key = f"snapshots/{snap_id}.npz"
    if session.get(DataSnapshot, snap_id) is not None:
        try:
            obstore.head(store, key)
        except FileNotFoundError:
            obstore.put(store, key, _to_npz(ds))  # registered elsewhere; make it available here too
        return snap_id
    obstore.put(store, key, _to_npz(ds))
    session.add(
        DataSnapshot(
            id=snap_id,
            workspace_id=workspace_id,
            as_of=datetime.now(UTC),
            data_through=ds.dates[-1] if ds.dates else None,
            content_hash=content,
            uri=f"{url.rstrip('/')}/{key}",
            row_counts={"geos": len(ds.geos), "days": len(ds.dates), "channels": len(ds.channels)},
            created_at=datetime.now(UTC),
        )
    )
    session.flush()
    return snap_id


def load_snapshot(session: Session, snapshot_id: str, cfg=None) -> MMMDataset:
    """Load a frozen dataset and verify it hasn't changed."""
    import obstore

    from caliper.storage import get_store

    row = session.get(DataSnapshot, snapshot_id)
    if row is None:
        raise KeyError(f"No snapshot {snapshot_id}")
    store, _ = get_store(cfg)
    ds = _from_npz(bytes(obstore.get(store, f"snapshots/{snapshot_id}.npz").bytes()))
    if ds.content_hash() != row.content_hash:
        raise ValueError(f"Snapshot {snapshot_id} content doesn't match its recorded hash")
    ds.snapshot_id = snapshot_id
    return ds
