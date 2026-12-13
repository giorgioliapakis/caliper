"""Per-run results of reference fits, in object storage next to the run's draws.

`reference_fits/<run_id>.npz` holds exactly what the run returned (estimates,
diagnostics, draws). It is written once, with create-only semantics, and never
replaced: exact replay reads it, and a `--no-cache` refit is a new run with its
own entry. The input-keyed fit cache (`caliper_adapters.cache`) only saves
recomputation; replay doesn't depend on it.
"""

from __future__ import annotations

import contextlib

from caliper.engines import FitOutput
from caliper_adapters.wire import fit_from_npz, fit_to_npz


def _key(run_id: str) -> str:
    return f"reference_fits/{run_id}.npz"


def put(run_id: str, out: FitOutput, cfg=None) -> str:
    """Store a run's result once. Returns its URI; an existing entry is kept as it is."""
    import obstore
    from obstore.exceptions import AlreadyExistsError

    from caliper.storage import get_store

    store, url = get_store(cfg)
    with contextlib.suppress(AlreadyExistsError):  # written once, never replaced
        obstore.put(store, _key(run_id), fit_to_npz(out), mode="create")
    return f"{url.rstrip('/')}/{_key(run_id)}"


def get(run_id: str, cfg=None) -> FitOutput | None:
    import obstore

    from caliper.storage import get_store

    store, _ = get_store(cfg)
    try:
        blob = bytes(obstore.get(store, _key(run_id)).bytes())
    except FileNotFoundError:
        return None
    return fit_from_npz(blob)
