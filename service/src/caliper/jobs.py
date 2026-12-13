"""Postgres-backed job queue. Workers claim with FOR UPDATE SKIP LOCKED, so many
workers can share one table safely. Long CLI and MCP operations return a job id.

Execution options a caller chose (`caliper fit --async --no-cache`) travel in the
payload as `options` and are applied by the worker around that job only, never
to the jobs before or after it (D104).

Status transitions (D165): `queued` -> `running` -> `succeeded`, or back to
`queued` for a retry, or `failed`. `caliper jobs work` claims a job in its own
committed transaction, so `caliper jobs status` shows `running` while the handler
works. A job that knows its run id at submit time (a fit) carries it from the start.

- Retries: a refusal (bad input, access, the compute gate: `NON_RETRYABLE`) is final
  at once, because it gives the same answer every time; anything else is retried up
  to `MAX_ATTEMPTS`.
- Orphans: while a job runs, its worker touches `heartbeat_at` every
  `HEARTBEAT_SECONDS`. A `running` job whose heartbeat is older than `STALE_AFTER` was
  left by a dead worker: it is claimed again if it has attempts left, and failed if
  not, so a job that kills its worker can't be rerun forever.
- Ownership: an outcome is recorded only by the worker holding the job's current
  attempt. A worker whose job was reclaimed meanwhile rolls its work back.
- Failure hooks (`on_failure`) run on every failed attempt, told whether it was the
  last, in the transaction that records the failure."""

from __future__ import annotations

import contextlib
import os
import traceback
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from caliper.db.models import Job

Handler = Callable[[Session, dict[str, Any]], str | None]  # returns a run_id, if any
HANDLERS: dict[str, Handler] = {}
#: Called when a job's attempt fails, after its work was rolled back, in the transaction
#: that records the failure: fn(session, payload, exc, final). `final` is True when the
#: job won't be tried again. E.g. a fit keeps the paid calls of every attempt, and is
#: marked failed only on the last (D163).
FailureHook = Callable[[Session, dict[str, Any], BaseException, bool], None]
ON_FAILURE: dict[str, FailureHook] = {}
#: Called when a job left `running` by a dead worker is taken over (to retry it, or to fail
#: it with no attempts left), before anything else, in the claiming transaction:
#: fn(session, payload). E.g. a fit records and cancels the paid calls the dead worker was
#: waiting on, so a retry doesn't lose them (D163).
ReclaimHook = Callable[[Session, dict[str, Any]], None]
ON_RECLAIM: dict[str, ReclaimHook] = {}
MAX_ATTEMPTS = 3
#: How often a worker touches a running job's heartbeat.
HEARTBEAT_SECONDS = 15.0
#: A running job whose heartbeat is older than this was left by a dead worker.
STALE_AFTER = timedelta(minutes=5)


class LostClaimError(RuntimeError):
    """The job was reclaimed by another worker while this one ran it."""


class WorkerLostError(RuntimeError):
    """A worker stopped responding while it ran this job (it crashed or was killed)."""


def handler(kind: str) -> Callable[[Handler], Handler]:
    def deco(fn: Handler) -> Handler:
        HANDLERS[kind] = fn
        return fn

    return deco


def on_reclaim(kind: str) -> Callable[[ReclaimHook], ReclaimHook]:
    def deco(fn: ReclaimHook) -> ReclaimHook:
        ON_RECLAIM[kind] = fn
        return fn

    return deco


def _reclaimed(session: Session, job: Job) -> None:
    """Run the kind's reclaim hook for an orphaned job (plugins loaded first)."""
    _load_handlers()
    hook = ON_RECLAIM.get(job.kind)
    if hook is not None:
        with session.begin_nested():
            hook(session, job.payload)


def on_failure(kind: str) -> Callable[[FailureHook], FailureHook]:
    def deco(fn: FailureHook) -> FailureHook:
        ON_FAILURE[kind] = fn
        return fn

    return deco


def _non_retryable() -> tuple[type[BaseException], ...]:
    from caliper.decisions import DecisionError
    from caliper.engines.errors import FitInputError
    from caliper.workspaces import AccessError

    # FitInputError covers every refused fit request (spec, dataset, calendar, geo
    # variation, unobserved KPI); AccessError the access and compute gates
    # (ComputeDisabledError is one).
    return (FitInputError, AccessError, DecisionError, LostClaimError)


def retryable(exc: BaseException) -> bool:
    """Whether trying again could help. A refusal gives the same answer every time; a
    transient error (a dropped database connection, a 5xx) may not. Decided by type:
    other exceptions carry `code` attributes too (SQLAlchemy's, urllib's HTTPError)."""
    return not isinstance(exc, _non_retryable())


#: Execution options a job payload may carry, and the environment variable each sets
#: for the duration of the job. `no_cache`: reference fits refit instead of reading
#: the fit cache (caliper_adapters.cache reads CALIPER_NO_CACHE).
OPTION_ENV: dict[str, str] = {"no_cache": "CALIPER_NO_CACHE"}


@contextlib.contextmanager
def execution_options(options: dict[str, Any] | None) -> Iterator[None]:
    """Apply a job's options to this process for the duration of the job, then restore
    the environment exactly. An option set to false clears the variable for the job, so
    a job asks for what it was submitted with whatever the worker was started with."""
    options = options or {}
    unknown = sorted(set(options) - set(OPTION_ENV))
    if unknown:
        raise ValueError(f"unknown job options {unknown}; known: {sorted(OPTION_ENV)}")
    saved = {OPTION_ENV[k]: os.environ.get(OPTION_ENV[k]) for k in options}
    try:
        for k, v in options.items():
            if v:
                os.environ[OPTION_ENV[k]] = "1"
            else:
                os.environ.pop(OPTION_ENV[k], None)
        yield
    finally:
        for var, old in saved.items():
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old


def enqueue(
    session: Session, kind: str, payload: dict[str, Any] | None = None, run_id: str | None = None
) -> str:
    """Queue a job. `run_id`, when the run's id is known up front (a fit), is shown from the
    start; otherwise the handler's return value sets it."""
    job = Job(
        id=f"job_{uuid.uuid4().hex[:12]}",
        kind=kind,
        payload=payload or {},
        status="queued",
        attempts=0,
        run_id=run_id,
        created_at=datetime.now(UTC),
    )
    session.add(job)
    session.flush()
    return job.id


def _fail_exhausted(session: Session, stale: datetime, kinds: list[str] | None) -> None:
    """Fail orphaned jobs that have used every attempt, with their failure hooks."""
    q = (
        select(Job)
        .where(Job.status == "running", _quiet_since(stale), Job.attempts >= MAX_ATTEMPTS)
        .with_for_update(skip_locked=True)
    )
    if kinds:
        q = q.where(Job.kind.in_(kinds))
    exhausted = session.scalars(q).all()
    if exhausted:
        _load_handlers()  # a fresh worker: the failure hooks live in plugins
    for job in exhausted:
        _reclaimed(session, job)
        exc = WorkerLostError(
            f"the worker running attempt {job.attempts} stopped responding (no heartbeat "
            f"since {_iso(job.heartbeat_at or job.started_at)}); no attempts are left"
        )
        _record_failure(session, job, _handler(job.kind), exc, final=True)


def _quiet_since(stale: datetime):  # noqa: ANN202 - a SQL expression
    return func.coalesce(Job.heartbeat_at, Job.started_at) < stale


def claim(session: Session, kinds: list[str] | None = None) -> Job | None:
    """Take the oldest queued job, or one a dead worker left running with attempts left."""
    now = datetime.now(UTC)
    stale = now - STALE_AFTER
    _fail_exhausted(session, stale, kinds)
    q = (
        select(Job)
        .where(
            or_(
                Job.status == "queued",
                (Job.status == "running") & _quiet_since(stale) & (Job.attempts < MAX_ATTEMPTS),
            )
        )
        .order_by(Job.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if kinds:
        q = q.where(Job.kind.in_(kinds))
    job = session.scalar(q)
    if job is None:
        return None
    if job.status == "running":  # orphaned by a dead worker: settle what it left first
        _reclaimed(session, job)
    job.status = "running"
    job.attempts += 1
    job.started_at = now
    job.heartbeat_at = now
    job.finished_at = None
    session.flush()
    return job


def _owned(session: Session, job_id: str, attempt: int) -> Job:
    """The job, locked, if this worker still holds `attempt`; else LostClaimError."""
    job = session.scalar(
        select(Job)
        .where(Job.id == job_id)
        .with_for_update()
        .execution_options(populate_existing=True)  # this attempt's view may be stale
    )
    if job is None or job.status != "running" or job.attempts != attempt:
        raise LostClaimError(
            f"job {job_id} was reclaimed by another worker during attempt {attempt}"
        )
    return job


@contextlib.contextmanager
def _heartbeat(job_id: str, attempt: int) -> Iterator[None]:
    """Touch the job's heartbeat from a background thread while the block runs."""
    import threading

    from sqlalchemy import update

    from caliper.db import session_scope

    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            # a missed beat is retried next time
            with contextlib.suppress(Exception), session_scope() as s:
                s.execute(
                    update(Job)
                    .where(Job.id == job_id, Job.attempts == attempt, Job.status == "running")
                    .values(heartbeat_at=datetime.now(UTC))
                )

    t = threading.Thread(target=beat, name=f"heartbeat-{job_id}", daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=HEARTBEAT_SECONDS)


def _load_handlers() -> None:
    """Import the plugins that register job handlers and failure hooks (e.g. the fit job,
    from caliper-adapters)."""
    from caliper.plugins import load_plugins

    load_plugins()


def _handler(kind: str) -> Handler | None:
    fn = HANDLERS.get(kind)
    if fn is None or kind not in ON_FAILURE:
        _load_handlers()
        fn = HANDLERS.get(kind)
    return fn


def _run(session: Session, job: Job, fn: Handler | None) -> None:
    if fn is None:
        raise KeyError(f"no handler for job kind {job.kind!r}")
    with execution_options(job.payload.get("options")):
        run_id = fn(session, job.payload)
    job.run_id = run_id or job.run_id


def _record_failure(
    session: Session,
    job: Job,
    fn: Handler | None,
    exc: BaseException,
    final: bool | None = None,
) -> None:
    job.error = "".join(traceback.format_exception(exc, limit=5))
    if final is None:
        final = fn is None or not retryable(exc) or job.attempts >= MAX_ATTEMPTS
    job.status = "failed" if final else "queued"
    job.finished_at = datetime.now(UTC)
    hook = ON_FAILURE.get(job.kind)
    if hook is not None:
        try:
            with session.begin_nested():
                hook(session, job.payload, exc, final)
        except Exception:  # noqa: BLE001 - the job's own failure is what gets reported
            job.error += "\n(the failure hook failed too)\n" + traceback.format_exc(limit=3)


def run_one(session: Session, kinds: list[str] | None = None) -> Job | None:
    """Claim and run one job in the caller's transaction (tests; `work_one` is the worker's).
    Failures are retried up to MAX_ATTEMPTS, refusals are not."""
    from caliper import costs

    job = claim(session, kinds)
    if job is None:
        return None
    fn = _handler(job.kind)
    try:
        with costs.recording(), session.begin_nested():
            _run(session, job, fn)
        job.status = "succeeded"
        job.finished_at = datetime.now(UTC)
    except Exception as exc:  # noqa: BLE001 - recorded on the job
        _record_failure(session, job, fn, exc)
    return job


def work_one(kinds: list[str] | None = None) -> dict[str, Any] | None:
    """What `caliper jobs work` does per job, in three transactions: claim (committed, so the
    job reads `running` while it works), run the handler and save its outcome, or record
    the failure. The paid calls of the whole attempt, including a failed final commit,
    ride on the exception to the failure hook (`caliper.costs`). Returns the job's status
    (as `get` gives it), or None when nothing is queued."""
    from caliper import costs
    from caliper.db import session_scope

    with session_scope() as s:
        job = claim(s, kinds)
        if job is None:
            return None
        job_id, attempt, kind = job.id, job.attempts, job.kind
    fn = _handler(kind)
    try:
        with costs.recording(), _heartbeat(job_id, attempt), session_scope() as s:
            job = s.get(Job, job_id)
            _run(s, job, fn)
            job = _owned(s, job_id, attempt)  # locks the row: nobody reclaims it now
            job.status = "succeeded"
            job.finished_at = datetime.now(UTC)
    except Exception as exc:  # noqa: BLE001 - recorded on the job
        with session_scope() as s:
            try:
                job = _owned(s, job_id, attempt)
            except LostClaimError:
                job = None  # another worker holds the job now: its outcome is theirs
            if job is not None:
                _record_failure(s, job, fn, exc)
    with session_scope() as s:
        return get(s, job_id)


def get(session: Session, job_id: str) -> dict[str, Any] | None:
    j = session.get(Job, job_id)
    if j is None:
        return None
    return {
        "job_id": j.id,
        "kind": j.kind,
        "status": j.status,
        "attempts": j.attempts,
        "run_id": j.run_id,
        "created_at": _iso(j.created_at),
        "started_at": _iso(j.started_at),
        "finished_at": _iso(j.finished_at),
        "heartbeat_at": _iso(j.heartbeat_at),
        "error": j.error,
    }


def _iso(v: datetime | None) -> str | None:
    if v is None:
        return None
    return (v if v.tzinfo else v.replace(tzinfo=UTC)).isoformat()
