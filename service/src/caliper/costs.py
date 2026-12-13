"""Collecting the paid compute calls made during a block of work (D163).

A failed run still records what it cost. `caliper_adapters.compute.record_call` notes
every Modal call here, and every `recording()` block that is open at that moment sees
it. A fit opens one, and the job worker opens one around a whole attempt, including
the commit that saves the result. When a block raises, its calls are attached to the
exception, so the code that marks the run failed can record them, even when the
failure came after the fit itself (e.g. the commit).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

_OPEN: ContextVar[tuple[list[Any], ...]] = ContextVar("caliper_compute_calls", default=())


@contextlib.contextmanager
def recording() -> Iterator[list[Any]]:
    """Collect every call noted inside the block, successful or not. If the block raises,
    the calls are attached to the exception (read them with `calls_of`); an outer block
    attaches its own, which include the inner block's."""
    calls: list[Any] = []
    token = _OPEN.set((*_OPEN.get(), calls))
    try:
        yield calls
    except BaseException as exc:
        with contextlib.suppress(AttributeError, TypeError):
            exc.caliper_compute_calls = list(calls)  # type: ignore[attr-defined]
        raise
    finally:
        _OPEN.reset(token)


def note(call: Any) -> None:
    """Record a paid call in every open `recording()` block."""
    for calls in _OPEN.get():
        calls.append(call)


def calls_of(exc: BaseException) -> list[Any]:
    """The paid calls a failed block made before it failed (empty if none)."""
    return list(getattr(exc, "caliper_compute_calls", None) or [])


# --- dispatches: a paid call written down before Caliper waits on it ---------------

_RUN: ContextVar[str | None] = ContextVar("caliper_dispatch_run", default=None)


@contextlib.contextmanager
def for_run(run_id: str) -> Iterator[None]:
    """Paid calls dispatched inside the block belong to `run_id`."""
    token = _RUN.set(run_id)
    try:
        yield
    finally:
        _RUN.reset(token)


def begin_dispatch(function: str, variant: str, started_at, provider: str = "modal") -> str | None:  # noqa: ANN001
    """Write a dispatch record and commit it, before the caller waits on the remote call.
    None outside a run (e.g. a direct engine call in a test)."""
    import uuid

    from caliper.db import session_scope
    from caliper.db.models import ComputeDispatch

    run_id = _RUN.get()
    if run_id is None:
        return None
    did = f"dsp_{uuid.uuid4().hex[:16]}"
    with session_scope() as s:
        s.add(
            ComputeDispatch(
                id=did,
                run_id=run_id,
                provider=provider,
                function=function,
                variant=variant,
                status="dispatched",
                started_at=started_at,
                detail={},
            )
        )
    return did


def dispatch_started(
    dispatch_id: str | None, provider_ref: str | None, call_ref: str | None
) -> None:
    """Record the provider's references (app id, call id) as soon as they're known."""
    from caliper.db import session_scope
    from caliper.db.models import ComputeDispatch

    if dispatch_id is None:
        return
    with session_scope() as s:
        row = s.get(ComputeDispatch, dispatch_id)
        if row is not None:
            row.provider_ref, row.call_ref = provider_ref, call_ref


def open_dispatches(session, run_id: str) -> list:  # noqa: ANN001
    from sqlalchemy import select

    from caliper.db.models import ComputeDispatch

    return list(
        session.scalars(
            select(ComputeDispatch)
            .where(ComputeDispatch.run_id == run_id, ComputeDispatch.status == "dispatched")
            .order_by(ComputeDispatch.started_at)
            .with_for_update()
        )
    )


def close_dispatches(session, run_id: str, status: str = "recorded") -> None:  # noqa: ANN001
    """The run now records its calls: its open dispatches are accounted for. In the same
    transaction as the run's update, so a rollback leaves them open for reconciling."""
    from datetime import UTC, datetime

    for row in open_dispatches(session, run_id):
        row.status = status
        row.finished_at = datetime.now(UTC)
    session.flush()
