"""Reference-engine runs: manifest in, RunResult out; replay; refit; `caliper fit`; the `fit` job.

Inputs are frozen first. Whatever a fit reads (`--snapshot <id>`, a dataset
file, or the pinned Meridian sample) goes through `caliper.datasets.freeze`, the
one immutable, content-addressed snapshot store, and the manifest records the
snapshot id. Runs (first fit, job, replay, refit) always load the data back by
that id with `load_snapshot`, never from the original path (D106).

If the spec is weekly and the snapshot daily, the data is summed into complete
weeks by `checks.conform` and the manifest records it under
`params.aggregation`; any other calendar mismatch is refused (D107).

Each run's result is stored once, under its run id (`caliper_adapters.results`).
Replay returns that stored result, so it is exact. `caliper replay --no-cache`
is a refit: a new run whose parent is the original, compared with it within
Monte Carlo error; the original is never touched (D109).

Paid Modal calls only happen through `ModalEngine.fit`, behind
`caliper_adapters.compute` (D105).

The pipeline drives every registered fit engine (`caliper.engines.FIT_ENGINES`):
the Caliper engine (Rust, in process, the default, D160) and the reference
engines on Modal. Local engines skip the compute gate; each run's paid calls are
recorded on the run even when it fails (D163); a fit whose result is identical to
an earlier fit of the same inputs in the workspace is labelled `same_result_as`
and isn't a new model (D164).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from caliper import costs, jobs
from caliper import runs as caliper_runs
from caliper.contracts import (
    Actor,
    ComputeCall,
    EngineInfo,
    ModelSpec,
    RefitComparison,
    RunKind,
    RunManifest,
    RunResult,
    RunStatus,
)
from caliper.engines import (
    ENGINES,
    FitOutput,
    MMMDataset,
    fit_engines,
    register,
    register_fit_engine,
)
from caliper.manifest import build_manifest, result_hash
from caliper_adapters import compute, results
from caliper_adapters.checks import conform
from caliper_adapters.errors import AdapterError, DatasetError
from caliper_adapters.meridian import MeridianEngine
from caliper_adapters.pymc import PymcMarketingEngine
from caliper_adapters.remote import ModalEngine
from caliper_adapters.wire import dataset_from_npz, dataset_hash

__all__ = [
    "DatasetError",
    "NoDatasetError",
    "SnapshotNotFoundError",
    "SnapshotNotInWorkspaceError",
]

ENGINE_CLASSES: dict[str, type[ModalEngine]] = {
    MeridianEngine.name: MeridianEngine,
    PymcMarketingEngine.name: PymcMarketingEngine,
}
SAMPLE = "meridian-sample"
#: Agreement between a refit and its parent: every estimate within this many
#: combined Monte Carlo standard errors (D109).
REFIT_Z_MAX = 3.0
#: Estimate metric -> the draws it summarises, per engine.
METRIC_DRAWS = {
    "meridian": {
        "roi": "roi",
        "mroi": "mroi",
        "contribution": "incremental_outcome",
        "adstock_decay": "alpha_m",
    },
    "pymc-marketing": {
        "roi": "roi",
        "mroi": "mroi",
        "contribution": "incremental_outcome",
        "adstock_decay": "adstock_decay",
    },
}


class NoDatasetError(AdapterError):
    """Nothing to fit: no --snapshot, no --dataset, and nothing loaded into the workspace."""

    code = "E_NO_DATA"


class SnapshotNotFoundError(AdapterError):
    code = "E_SNAPSHOT_NOT_FOUND"


class SnapshotNotInWorkspaceError(AdapterError):
    code = "E_SNAPSHOT_NOT_IN_WORKSPACE"


NO_DATASET_HINT = (
    "Prepare the data (prepare-data skill), then `caliper data validate <dir>` and "
    "`caliper data load <dir>`; `caliper fit` then fits the newest load, or pass "
    "`--snapshot <snap_id>`. For the benchmark, use `--dataset meridian-sample`."
)


def make_engine(name: str, variant: str | None = None):
    """A fit engine by name: `caliper` (the default, local) or a reference engine on Modal."""
    factories = fit_engines()
    if name not in factories:
        raise KeyError(f"unknown engine {name!r}; have {sorted(factories)}")
    return factories[name](variant)


def is_remote(engine) -> bool:
    return bool(getattr(engine, "remote", True))


# --- inputs -------------------------------------------------------------------


def parse_dataset_arg(arg: str) -> dict[str, Any]:
    """'meridian-sample', 'meridian-sample:10x52' (geos x weeks) or a path to a dataset .npz."""
    if arg == SAMPLE or arg.startswith(f"{SAMPLE}:"):
        ref: dict[str, Any] = {"source": SAMPLE}
        if ":" in arg:
            size = arg.split(":", 1)[1]
            try:
                g, t = (int(x) for x in size.lower().split("x"))
            except ValueError:
                raise DatasetError(f"bad size {size!r}; use GEOSxWEEKS, e.g. 10x52") from None
            ref.update(n_geos=g, n_periods=t)
        return ref
    path = Path(arg).expanduser().resolve()
    if not path.is_file():
        raise DatasetError(
            f"no dataset file at {path}",
            hint="Pass a snapshot id with --snapshot, or --dataset meridian-sample.",
        )
    return {"source": "npz", "path": str(path)}


def load_dataset(ref: dict[str, Any]) -> MMMDataset:
    """Read a dataset named by `parse_dataset_arg`. Only used to freeze it; runs read the snapshot."""
    if ref["source"] == SAMPLE:
        from caliper_adapters.datasets import meridian_sample

        return meridian_sample(ref.get("n_geos"), ref.get("n_periods"))
    if ref["source"] == "npz":
        try:
            return dataset_from_npz(Path(ref["path"]).read_bytes())
        except (KeyError, ValueError, OSError) as exc:
            raise DatasetError(f"can't read {ref['path']} as a dataset: {exc}") from exc
    raise DatasetError(f"unknown dataset source {ref['source']!r}")


def _load_snapshot(session, snapshot_id: str) -> MMMDataset:
    from caliper.datasets import load_snapshot

    try:
        return load_snapshot(session, snapshot_id)
    except KeyError:
        raise DatasetError(
            f"no snapshot {snapshot_id}",
            hint="`caliper data load <path>` freezes a dataset and returns its snapshot id.",
        ) from None
    except FileNotFoundError:
        raise DatasetError(
            f"snapshot {snapshot_id} is registered but its file is missing"
        ) from None
    except ValueError as exc:
        raise DatasetError(str(exc)) from exc


def snapshot_in_workspace(session, snapshot_id: str, workspace_id: str | None) -> bool:
    """Whether `snapshot_id` was loaded into (or fitted in) `workspace_id`.

    Snapshot ids are content addresses, so the same data loaded by two workspaces
    is one row with no owner; ownership lives on the runs that recorded it (D106).
    A run in the workspace counts (a `data load`, or a fit that froze `--dataset`).
    A load with no workspace belongs to nobody, so it can't be fitted (D115)."""
    from sqlalchemy import select

    from caliper.db.models import Run

    if workspace_id is None:
        return False
    q = (
        select(Run.id)
        .where(Run.data_snapshot_id == snapshot_id, Run.workspace_id == workspace_id)
        .limit(1)
    )
    return session.scalars(q).first() is not None


def resolve_snapshot(session, snapshot_id: str | None, workspace_id: str | None) -> str:
    """The snapshot to fit: the one asked for, if this workspace loaded it, or its newest load."""
    from caliper.data import latest_snapshot
    from caliper.db.models import DataSnapshot

    if snapshot_id is None:
        found = latest_snapshot(session, workspace_id)
        if found is None:
            raise NoDatasetError("no data loaded into this workspace yet", hint=NO_DATASET_HINT)
        return found
    if session.get(DataSnapshot, snapshot_id) is None:
        raise SnapshotNotFoundError(
            f"no data snapshot {snapshot_id}",
            hint="`caliper data load <dir>` prints the snapshot id.",
        )
    if not snapshot_in_workspace(session, snapshot_id, workspace_id):
        raise SnapshotNotInWorkspaceError(
            f"snapshot {snapshot_id} wasn't loaded into workspace {workspace_id}",
            hint=f"Load the data into this workspace: `caliper data load -w {workspace_id} <dir>`.",
        )
    return snapshot_id


def freeze_input(
    session,
    *,
    dataset: str | None = None,
    snapshot: str | None = None,
    workspace_id: str | None = None,
) -> tuple[str, MMMDataset, dict[str, Any]]:
    """(snapshot id, the dataset as frozen, a description of where it came from)."""
    from caliper.datasets import freeze

    if dataset and snapshot:
        raise DatasetError("give --snapshot or --dataset, not both")
    if not dataset:
        sid = resolve_snapshot(session, snapshot, workspace_id)
        source = "snapshot" if snapshot else "latest_load"
        return sid, _load_snapshot(session, sid), {"source": source}
    ref = parse_dataset_arg(dataset)
    data = load_dataset(ref)
    if ref["source"] == SAMPLE:
        ref["pinned"] = data.snapshot_id  # e.g. meridian-sample@4229a279581b:10x52
    sid = freeze(session, data, workspace_id)
    # read back what was stored, so the first fit sees exactly what a replay will
    return sid, _load_snapshot(session, sid), ref


def load_fit_data(session, manifest: RunManifest) -> MMMDataset:
    """The engine input for a recorded fit: its snapshot, conformed as recorded, hash-checked."""
    sid = manifest.data_snapshot_id
    if sid is None:
        raise DatasetError(
            f"run {manifest.run_id} has no data snapshot, so it can't be refitted or replayed "
            "from its inputs"
        )
    data, aggregation = conform(manifest.spec, _load_snapshot(session, sid))
    if aggregation != manifest.params.get("aggregation"):
        raise DatasetError(
            f"run {manifest.run_id}: the recorded aggregation doesn't match what this checkout does"
        )
    h = dataset_hash(data)
    want = manifest.params.get("dataset_hash")
    if want and want != h:
        raise DatasetError(f"dataset changed since the run: hash {h[:12]} != recorded {want[:12]}")
    return data


@contextlib.contextmanager
def _session(session) -> Iterator[Any]:
    if session is not None:
        yield session
        return
    from caliper.db import session_scope

    with session_scope() as s:
        yield s


def build_fit_manifest(
    engine_name: str,
    spec: ModelSpec,
    dataset: str | None,
    actor: Actor,
    *,
    session,
    snapshot: str | None = None,
    workspace_id: str | None = None,
    variant: str | None = None,
    reason: str | None = None,
    parent_run_id: str | None = None,
    calibrate: bool = False,
    readouts: list[str] | None = None,
    calibrate_scope: str = "test",
) -> RunManifest:
    """Freeze the input, validate the request locally (no Modal) and build its manifest.

    With `calibrate`, the snapshot's experiments (on its KPI) become the spec's ROI priors
    and calibration periods first (`caliper.calibration`, D202); the manifest records the
    calibrated spec and `params.calibration`, the report of which experiment shaped which
    prior and which weren't used. `readouts` (with `calibrate`) adds the tests those readout
    runs measured (`caliper readout`, D407); a readout replaces the snapshot's row for the
    same experiment. `calibrate_scope` says which dates a test's ROI is about: its own
    (`test`, Meridian's rule) or the whole fitted window (`window`, D640); it shapes the
    recorded spec, so replay needs nothing more."""
    engine = make_engine(engine_name, variant)
    sid, raw, source = freeze_input(
        session, dataset=dataset, snapshot=snapshot, workspace_id=workspace_id
    )
    report = None
    if calibrate:
        from caliper.calibration import calibrate as _calibrate
        from caliper.screen.service import experiments_for, kpi_for

        ws = workspace_id or "default"
        rows = list(experiments_for(session, sid, ws))
        if readouts:
            from caliper.experiments.store import readout_rows

            measured = readout_rows(session, ws, list(readouts))
            ids = {r["experiment_id"] for r in measured}
            rows = [r for r in rows if r.get("experiment_id") not in ids] + measured
        spec, report = _calibrate(spec, raw, rows, kpi_for(session, sid, ws), scope=calibrate_scope)
    data, aggregation = conform(spec, raw)
    engine.validate(spec, data)
    params: dict[str, Any] = {
        "dataset": source,
        "dataset_hash": dataset_hash(data),
        "variant": engine.variant,
        # what interval calibration reads (caliper.interval_calibration, D303)
        "data_shape": {
            "geos": len(data.geos),
            "periods": len(data.dates),
            "time_grain": spec.time_grain,
            "channels": len(spec.channels),
        },
    }
    if aggregation is not None:
        params["aggregation"] = aggregation
    if report is not None:
        params["calibration"] = report.model_dump(mode="json")
    if readouts:
        params["readouts"] = list(readouts)  # an input: replay reads the same tests
    if getattr(engine, "input_mapping_version", None) is not None:
        params["input_mapping"] = engine.input_mapping_version  # replay checks it (D160)
    if is_remote(engine):
        # The adapter's mapping version is part of what a reference fit is; recorded so fits
        # after a mapping change aren't compared as a data refresh (D103). None for native
        # engines.
        from caliper_adapters.cache import ADAPTER_VERSION

        params["adapter_version"] = ADAPTER_VERSION
    return build_manifest(
        RunKind.FIT,
        EngineInfo(
            name=engine.name,
            version=engine.version(),
            implementation=getattr(engine, "implementation", "python"),
        ),
        actor,
        spec=spec,
        params=params,
        seeds={"engine": spec.sampler.seed},
        data_snapshot_id=sid,
        parent_run_id=parent_run_id,
        reason=reason,
    )


# --- running ------------------------------------------------------------------


def _engine_for(manifest: RunManifest):
    engine = make_engine(manifest.engine.name, manifest.params.get("variant"))
    if getattr(engine, "input_mapping_version", None) is not None:
        from caliper.engines.caliper_rust import require_mapping

        require_mapping(manifest)
    if engine.version() != manifest.engine.version:
        raise RuntimeError(
            f"run used {manifest.engine.name} {manifest.engine.version}; "
            f"this checkout pins {engine.version()}"
        )
    return engine


def fit_manifest(
    manifest: RunManifest,
    *,
    session=None,
    use_cache: bool | None = None,
    use_stored: bool = True,
) -> tuple[RunResult, FitOutput]:
    """Run a fit manifest. The run's stored result wins (exact replay); else cache, else Modal."""
    if manifest.spec is None:
        raise ValueError("a fit manifest needs a spec")
    with _session(session) as s:
        data = load_fit_data(s, manifest)
    engine = _engine_for(manifest)
    out = results.get(manifest.run_id) if use_stored else None
    if out is not None:
        out.extra = {**out.extra, "replayed_from": "stored run result"}
        calls: list[dict[str, Any]] = []
    else:
        out = engine.fit(manifest.spec, data, use_cache=use_cache)
        calls = out.extra.get("compute_calls", [])
    done = manifest.model_copy(
        update={
            "status": RunStatus.SUCCEEDED,
            "finished_at": datetime.now(UTC),
            "compute_calls": [ComputeCall.model_validate(c) for c in calls],
        }
    )
    result = RunResult(
        manifest=done,
        diagnostics=out.diagnostics,
        estimates=out.estimates,
        result_hash=result_hash(out.estimates),
    )
    return result, out


def _runner(manifest: RunManifest) -> RunResult:
    """`caliper replay`: the stored result if there is one; a paid call needs the caller's token."""
    caller = caliper_runs.current_caller()

    def authorise() -> compute.Grant:
        from caliper.db import session_scope

        with session_scope() as s:
            return compute.authorize(
                s,
                caller.actor if caller else None,
                caller.workspace_id if caller else None,
                via="replay",
            )

    with compute.granted(authorise):
        return fit_manifest(manifest)[0]


def preflight(session, manifest: RunManifest, *, use_cache: bool | None = None) -> None:
    """Before recording a run: refuse now if it would need Modal and compute is off."""
    from caliper_adapters import cache

    engine = _engine_for(manifest)
    data = load_fit_data(session, manifest)
    if not is_remote(engine):
        return  # runs on this machine: nothing to pay for
    read = not cache.cache_disabled() if use_cache is None else use_cache
    if not (read and engine.is_cached(manifest.spec, data)):
        compute.require_enabled(f"A {engine.name} fit that isn't cached")


def begin_fit(session, manifest: RunManifest, workspace_id: str | None = None) -> compute.Grant:
    """Transaction 1 of a recorded fit: authorise paid compute, then record the run as running.

    The snapshot was registered when the manifest was built. Returns the grant to
    hold around `run_fit`.
    """
    from caliper.runs.store import save_running

    grant = compute.authorize(session, manifest.started_by, workspace_id, via="fit")
    preflight(session, manifest)
    save_running(session, manifest, workspace_id)
    return grant


def run_fit(
    manifest: RunManifest,
    grant: compute.Grant | None = None,
    *,
    session=None,
    use_cache: bool | None = None,
    use_stored: bool = True,
) -> tuple[RunResult, FitOutput]:
    """The slow part, outside any database session: fit (stored, cache or Modal), store the
    run's result and draws."""
    from caliper.storage import put_draws

    # Every paid call is collected, so a failed run still records what it cost (D163):
    # on failure the calls ride on the exception (`compute.calls_of`).
    # The writes after the fit are inside the block too: if storing the result fails after
    # a paid call, the exception still carries the call.
    with (
        compute.recording(),
        costs.for_run(manifest.run_id),
        compute.granted(grant) if grant is not None else contextlib.nullcontext(),
    ):
        result, out = fit_manifest(
            manifest, session=session, use_cache=use_cache, use_stored=use_stored
        )
        if not getattr(_engine_for(manifest), "replay_reruns", False):
            results.put(manifest.run_id, out)  # replay returns it (D109)
        draws_uri = put_draws(manifest.run_id, out.draws)
    return result.model_copy(update={"draws_uri": draws_uri}), out


def finish_fit(
    session, result: RunResult, out: FitOutput, workspace_id: str | None = None
) -> dict[str, Any]:
    """Transaction 2: save the result (completes the running row). Returns the envelope data.

    Labels the run: `cache_hit` when the result came from the fit cache, and
    `same_result_as` when an earlier fit in the workspace had the same engine, spec, data
    and result, so it isn't treated as a new model (D164). Paid calls of earlier failed
    attempts at this run (a retried job) stay on it (D163)."""
    from caliper.runs.store import identical_fit, recorded_calls, save_result

    m = result.manifest
    hit = out.extra.get("cache", {}).get("hit") if "cache" in out.extra else None
    m = m.model_copy(
        update={
            "cache_hit": hit,
            "same_result_as": identical_fit(
                session, m, result.result_hash, workspace_id, out.diagnostics
            ),
            "compute_calls": [*recorded_calls(session, m.run_id), *m.compute_calls],
        }
    )
    result = result.model_copy(update={"manifest": m})
    save_result(session, result, workspace_id=workspace_id)
    from caliper import audit

    audit.record(
        session,
        m.started_by,
        "fit.run",
        target=m.run_id,
        reason=m.reason,
        run_ids=[m.run_id],
        payload={
            "engine": m.engine.name,
            "engine_version": m.engine.version,
            "data_snapshot_id": m.data_snapshot_id,
            "spec_hash": m.spec_hash,
            "converged": out.diagnostics.converged,
            "cache_hit": hit,
            "same_result_as": m.same_result_as,
            "estimated_usd": round(sum(c.estimated_usd for c in m.compute_calls), 6),
        },
        workspace_id=workspace_id,
    )
    if m.params.get("readouts") and workspace_id:
        # the tests this fit was calibrated on are recorded as the channels' calibration
        # (their measured ROI and sd; whether the fit converged is on the fit)
        from caliper.experiments.lifecycle import mark_calibrated
        from caliper.experiments.store import readout_rows

        skipped = {
            k["experiment_id"] for k in (m.params.get("calibration") or {}).get("skipped", [])
        }
        used = [
            r
            for r in readout_rows(session, workspace_id, m.params["readouts"])
            if r["experiment_id"] not in skipped
        ]
        mark_calibrated(
            session, workspace_id, m.run_id, used, m.started_by, readouts=m.params["readouts"]
        )
    data = {
        "run_id": m.run_id,
        "engine": m.engine.model_dump(),
        "data_snapshot_id": m.data_snapshot_id,
        "aggregation": m.params.get("aggregation"),
        "result_hash": result.result_hash,
        "diagnostics": out.diagnostics.model_dump(),
        "estimates": [e.model_dump() for e in out.estimates],
        "draws_uri": result.draws_uri,
        "wall_seconds": out.wall_seconds,
        "cache_hit": hit,
        "same_result_as": m.same_result_as,
        "new_model": m.same_result_as is None,
        "compute_calls": [c.model_dump(mode="json") for c in m.compute_calls],
        "estimated_usd": round(sum(c.estimated_usd for c in m.compute_calls), 6),
    }
    return data


def record_fit(session, manifest: RunManifest, workspace_id: str | None = None) -> dict[str, Any]:
    """Fit and save in the caller's transaction (the job worker owns its session)."""
    grant = compute.authorize(session, manifest.started_by, workspace_id, via="job")
    result, out = run_fit(manifest, grant, session=session)
    return finish_fit(session, result, out, workspace_id)


@jobs.handler("fit")
def fit_job(session, payload: dict[str, Any]) -> str:
    """Job payload: {"manifest": RunManifest JSON, "workspace_id": str | None}. Each attempt
    puts the run back to running first (keeping earlier attempts' paid calls)."""
    from caliper.runs.store import save_running

    manifest = RunManifest.model_validate(payload["manifest"])
    save_running(session, manifest, payload.get("workspace_id"))
    record_fit(session, manifest, payload.get("workspace_id"))
    return manifest.run_id


@jobs.on_reclaim("fit")
def fit_job_reclaimed(session, payload: dict[str, Any]) -> None:
    """A worker died while running this fit: record (and cancel) the Modal calls it was
    waiting on before the job is retried or failed, so their cost isn't lost (D163)."""
    from caliper.runs.store import add_calls, save_running

    manifest = RunManifest.model_validate(payload["manifest"])
    save_running(session, manifest, payload.get("workspace_id"))
    add_calls(session, manifest.run_id, compute.reconcile_orphans(session, manifest.run_id))


@jobs.on_failure("fit")
def fit_job_failed(session, payload: dict[str, Any], exc: BaseException, final: bool) -> None:
    """A failed attempt keeps the paid calls it made (D163). The run stays running while
    the job will be retried, and is marked failed (audited as `fit.fail`) only when the
    job has failed for good."""
    from caliper.runs.store import add_calls, mark_failed, save_running

    manifest = RunManifest.model_validate(payload["manifest"])
    save_running(session, manifest, payload.get("workspace_id"))  # the attempt rolled back
    calls = compute.calls_of(exc)
    if not final:
        add_calls(session, manifest.run_id, calls)
        return
    why = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
    mark_failed(session, manifest.run_id, calls, why)


# --- refits -------------------------------------------------------------------


def _channel_axis(arr: np.ndarray, n: int) -> np.ndarray | None:
    a = np.asarray(arr, dtype=float)
    return a if a.ndim == 3 and a.shape[2] == n else None


def compare(
    engine_name: str,
    parent_run_id: str,
    parent_hash: str | None,
    parent: FitOutput | None,
    parent_estimates: list,
    refit: FitOutput,
    refit_hash: str,
    channels: list[str],
) -> RefitComparison:
    """Each refit estimate vs the parent's: |difference| in combined Monte Carlo standard errors
    of the posterior median (`caliper.diagnostics.mcse_quantile`). Not computable without draws."""
    from caliper import diagnostics as cdiag

    by_key = {(e.channel, e.metric): e for e in parent_estimates}
    draws_of = METRIC_DRAWS.get(engine_name, {})
    items: list[dict[str, Any]] = []
    verdicts: list[bool | None] = []
    for e in refit.estimates:
        p = by_key.get((e.channel, e.metric))
        item: dict[str, Any] = {
            "channel": e.channel,
            "metric": e.metric,
            "parent": None if p is None else p.estimate,
            "refit": e.estimate,
            "mcse": None,
            "z": None,
            "within": None,
        }
        name = draws_of.get(e.metric)
        if p is not None and parent is not None and name and e.channel in channels:
            a = (
                _channel_axis(parent.draws.get(name), len(channels))
                if name in parent.draws
                else None
            )
            b = _channel_axis(refit.draws.get(name), len(channels)) if name in refit.draws else None
            if a is not None and b is not None:
                j = channels.index(e.channel)
                se = math.hypot(
                    float(cdiag.mcse_quantile(a[:, :, j], 0.5)),
                    float(cdiag.mcse_quantile(b[:, :, j], 0.5)),
                )
                diff = abs(e.estimate - p.estimate)
                if math.isfinite(se) and se > 0:
                    item.update(mcse=se, z=diff / se, within=bool(diff / se <= REFIT_Z_MAX))
                elif diff == 0:
                    item.update(mcse=se, z=0.0, within=True)
        items.append(item)
        verdicts.append(item["within"])
    within = None if not verdicts or any(v is None for v in verdicts) else all(verdicts)
    return RefitComparison(
        parent_run_id=parent_run_id,
        identical=parent_hash == refit_hash,
        within_mc_error=within,
        z_max=REFIT_Z_MAX,
        items=items,
    )


def refit(run_id: str, actor: Actor | None) -> dict[str, Any]:
    """`caliper replay <run> --no-cache`: refit the run's inputs on Modal as a new run.

    Needs a token that may start paid fits (as `caliper fit` does) and compute
    switched on. The new run records the original as its parent and how it
    compares; the original's stored result and record are untouched.
    """
    from caliper.db import session_scope
    from caliper.db.models import Run, RunOutput
    from caliper.runs.store import mark_failed, save_running

    with session_scope() as s:
        row = s.get(Run, run_id)
        if row is None:
            raise DatasetError(f"no run {run_id}")
        original = RunManifest.model_validate(row.manifest)
        workspace_id, parent_hash = row.workspace_id, row.result_hash
        grant = compute.authorize(s, actor, workspace_id, via="replay")
        compute.require_enabled("A refit without the cache")
        new = build_manifest(
            RunKind.FIT,
            original.engine,
            actor,
            spec=original.spec,
            params={k: v for k, v in original.params.items()},
            seeds=dict(original.seeds),
            data_snapshot_id=original.data_snapshot_id,
            parent_run_id=run_id,
            reason=f"refit of {run_id} without the cache",
        )
        load_fit_data(s, new)  # the snapshot must still verify before anything is spent
        save_running(s, new, workspace_id)
        parent_estimates = [
            _Est(o.channel, o.metric, o.estimate)
            for o in s.query(RunOutput).filter(RunOutput.run_id == run_id)
        ]
    try:
        result, out = run_fit(new, grant, use_cache=False, use_stored=False)
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        with session_scope() as s:
            mark_failed(s, new.run_id, compute.calls_of(exc), why)
        raise
    parent_out = results.get(run_id)
    estimates = parent_out.estimates if parent_out is not None else parent_estimates
    comparison = compare(
        original.engine.name,
        run_id,
        parent_hash,
        parent_out,
        estimates,
        out,
        result.result_hash,
        [c.name for c in original.spec.channels],
    )
    result = result.model_copy(
        update={"manifest": result.manifest.model_copy(update={"comparison": comparison})}
    )
    with session_scope() as s:
        data = finish_fit(s, result, out, workspace_id)
    return {
        **data,
        "parent_run_id": run_id,
        "original_hash": parent_hash,
        "refit_hash": result.result_hash,
        "match": comparison.identical,
        "within_mc_error": comparison.within_mc_error,
        "comparison": comparison.model_dump(mode="json"),
    }


class _Est:
    """An estimate read back from app.run_outputs (enough for `compare`)."""

    def __init__(self, channel: str | None, metric: str, estimate: float) -> None:
        self.channel, self.metric, self.estimate = channel, metric, estimate


# Registered the way the Caliper engine registers itself (caliper.engines.caliper_rust):
# a fit-engine factory, a replay runner and an engine instance; plus a refitter, since
# reference refits aren't bit-reproducible (D109).
for _name, _cls in ENGINE_CLASSES.items():
    register_fit_engine(_name, _cls)
    caliper_runs.register(_name)(_runner)
    caliper_runs.REFITTERS[_name] = refit
    if _name not in ENGINES:
        register(_cls())
