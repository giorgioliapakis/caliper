"""Paid compute: who may start a Modal call, whether compute is switched on, and what it cost (D105).

Every remote fit goes through `ModalEngine.fit`, which calls `require_remote()`
before `remote_fit`. That is the one boundary; callers can't reach Modal around it:

1. `[compute] modal_enabled` in caliper.toml must be true, else H_COMPUTE_DISABLED
   (a person has to switch it on). Cached fits are still served when it's off.
2. The caller must hold a `Grant`, made by `authorize()` from a resolved actor:
   people need the analyst, approver or admin role in the workspace; agents and
   schedules may fit (D71). `caliper fit`, the `fit` job handler and
   `caliper replay` each authorise and enter `granted(...)` around the fit.

Each call is recorded with its estimated cost (wall time x Modal's list rates)
and, when Modal's billing report has it, the actual cost; also appended to
`<cache>/compute/ledger.jsonl` whether or not the call succeeded.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from caliper import costs
from caliper.contracts import Actor, ComputeCall
from caliper.workspaces import AccessError

log = logging.getLogger("caliper.compute")

#: People need one of these roles to start a paid fit (same as `caliper fit`, D71).
FIT_ROLES = {"analyst", "approver", "admin"}
#: Actor kinds that may start one without a role (D71).
MACHINE_KINDS = {"agent", "schedule"}

#: Modal list prices, USD per second (modal.com/pricing, checked 2026-10-16).
CPU_CORE_USD_S = 0.0000131
MEMORY_GIB_USD_S = 0.00000222
T4_USD_S = 0.000164
#: Resources per variant, as requested in adapters/modal_apps/*.py.
RESOURCES = {
    "cpu": {"cores": 8, "memory_gib": 16, "t4": 0},
    "gpu": {"cores": 4, "memory_gib": 16, "t4": 1},
}

ENABLE_HINT = (
    "Paid compute is off for this install. A person with access to the server sets "
    "`[compute] modal_enabled = true` in caliper.toml (the file CALIPER_CONFIG points to, "
    "or the nearest one above the working directory). Cached fits are still served."
)


class ComputeDisabledError(AccessError):
    def __init__(self, what: str) -> None:
        super().__init__(
            "H_COMPUTE_DISABLED", f"{what} needs Modal, which is disabled.", ENABLE_HINT
        )


@dataclass(frozen=True)
class Grant:
    """Permission to spend on remote compute, for one actor in one workspace."""

    actor: Actor
    workspace_id: str | None
    via: str  # fit | job | replay


#: A grant, or a function that authorises on first need (replay authorises only if it must
#: actually call Modal, so viewers can still replay runs whose results are stored).
GrantLike = Grant | Callable[[], Grant] | None
_GRANT: ContextVar[GrantLike] = ContextVar("caliper_compute_grant", default=None)


def authorize(session, actor: Actor | None, workspace_id: str | None, via: str) -> Grant:
    """Check that `actor` may start paid fits in `workspace_id`. Raises AccessError."""
    from caliper.workspaces import require_role

    if actor is None:
        raise AccessError(
            "E_UNAUTHENTICATED",
            "A paid fit on Modal needs a valid API token.",
            hint="Pass --token (an analyst, approver or admin token, or an agent token).",
        )
    if actor.kind in MACHINE_KINDS:
        return Grant(actor=actor, workspace_id=workspace_id, via=via)
    if actor.kind != "user":
        raise AccessError("E_FORBIDDEN", f"{actor.kind} actors can't start paid fits.")
    if workspace_id is None:
        raise AccessError(
            "E_FORBIDDEN",
            "This run has no workspace, so no role can authorise a paid fit for it.",
        )
    require_role(session, workspace_id, actor, FIT_ROLES)
    return Grant(actor=actor, workspace_id=workspace_id, via=via)


@contextlib.contextmanager
def granted(grant: GrantLike) -> Iterator[None]:
    token = _GRANT.set(grant)
    try:
        yield
    finally:
        _GRANT.reset(token)


def current_grant() -> Grant | None:
    g = _GRANT.get()
    return g() if callable(g) else g


def modal_enabled() -> bool:
    from caliper.config import load_config

    return bool(load_config().compute.modal_enabled)


def require_enabled(what: str = "This fit") -> None:
    if not modal_enabled():
        raise ComputeDisabledError(what)


def require_remote(what: str) -> Grant:
    """The gate in front of every remote call: compute switched on, and an authorised caller."""
    require_enabled(what)
    grant = current_grant()
    if grant is None:
        raise AccessError(
            "E_UNAUTHENTICATED",
            f"{what} isn't cached and needs a paid Modal call, which needs an authorised caller.",
            hint="Pass --token: people need the analyst, approver or admin role; agent tokens may fit.",
        )
    return grant


# --- cost --------------------------------------------------------------------


def estimate_usd(variant: str, seconds: float) -> float:
    r = RESOURCES[variant]
    per_s = r["cores"] * CPU_CORE_USD_S + r["memory_gib"] * MEMORY_GIB_USD_S + r["t4"] * T4_USD_S
    return round(per_s * max(seconds, 0.0), 6)


def actual_usd(app_id: str | None, started: datetime, ended: datetime) -> float | None:
    """Modal's billed cost for an ephemeral app, if its billing report already has it.

    Reports are hourly and lag the run, so this is usually None straight after a
    fit; the app id is recorded so it can be reconciled with `modal billing report`.
    """
    if not app_id:
        return None
    try:
        import modal

        hour = started.replace(minute=0, second=0, microsecond=0)
        items = modal.Workspace.from_context().billing.report(
            start=hour, end=ended + timedelta(hours=1), resolution="h"
        )
        total = sum(float(i.cost) for i in items if i.object_id == app_id)
    except Exception:  # noqa: BLE001 - billing is best effort; never fail a fit over it
        return None
    return total or None


#: Calls recorded while a run executes (`recording()`), so a run that fails after a paid
#: call still records what it cost (D163).
# Calls are collected per block of work in `caliper.costs` (D163); re-exported here.
recording = costs.recording
calls_of = costs.calls_of


def _cancel_remote(call_ref: str) -> bool:
    """Cancel a Modal function call that may still be running; False if it can't be."""
    try:
        import modal

        modal.FunctionCall.from_id(call_ref).cancel()
        return True
    except Exception:  # noqa: BLE001 - not installed, no credentials, already finished
        return False


def reconcile_orphans(session, run_id: str) -> list[ComputeCall]:
    """Paid calls a dead worker dispatched for `run_id` and never recorded: each is
    cancelled if it may still be running, and recorded with its cost estimated from its
    start until now (an upper bound: the call may have ended sooner) and its provider
    reference, so `modal billing report` can settle it. Call before retrying (D163)."""
    calls = []
    end = now()
    for row in costs.open_dispatches(session, run_id):
        cancelled = _cancel_remote(row.call_ref) if row.call_ref else False
        started = row.started_at if row.started_at.tzinfo else row.started_at.replace(tzinfo=UTC)
        wall = round(max((end - started).total_seconds(), 0.0), 3)
        calls.append(
            ComputeCall(
                provider=row.provider,
                function=row.function,
                variant=row.variant,
                started_at=started,
                wall_seconds=wall,
                estimated_usd=estimate_usd(row.variant, wall),
                provider_ref=row.provider_ref,
            )
        )
        row.status = "reconciled"
        row.finished_at = end
        row.detail = {
            **(row.detail or {}),
            "reason": "the worker stopped while waiting on this call",
            "cancelled": cancelled,
            "call_ref": row.call_ref,
        }
    session.flush()
    return calls


def ledger_path():
    from caliper_adapters import cache

    return cache.cache_root() / "compute" / "ledger.jsonl"


def record_call(
    *,
    function: str,
    variant: str,
    started_at: datetime,
    wall_seconds: float,
    app_id: str | None = None,
    actual: float | None = None,
    grant: Grant | None = None,
    ok: bool = True,
    extra: dict[str, Any] | None = None,
) -> ComputeCall:
    # cost from the recorded (rounded) time, so the record is self-consistent
    wall = round(wall_seconds, 3)
    call = ComputeCall(
        function=function,
        variant=variant,
        started_at=started_at,
        wall_seconds=wall,
        estimated_usd=estimate_usd(variant, wall),
        actual_usd=actual,
        provider_ref=app_id,
    )
    costs.note(call)
    entry = {
        **call.model_dump(mode="json"),
        "ok": ok,
        "actor": None if grant is None else grant.actor.model_dump(),
        "workspace_id": None if grant is None else grant.workspace_id,
        "via": None if grant is None else grant.via,
        **(extra or {}),
    }
    try:
        path = ledger_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
    except OSError as exc:  # pragma: no cover - the run record still carries the call
        log.warning("couldn't append to the compute ledger: %s", exc)
    log.info(
        "modal call %s (%s): %.1f s, estimated $%.4f%s",
        function,
        variant,
        wall_seconds,
        call.estimated_usd,
        "" if actual is None else f", actual ${actual:.4f}",
    )
    return call


def now() -> datetime:
    return datetime.now(UTC)


# --- status, for `caliper doctor` -----------------------------------------------

#: How long `caliper doctor` waits for Modal to confirm the credentials.
VERIFY_TIMEOUT_S = 8.0


def _verify_credentials(server_url: str, token_id: str, token_secret: str) -> bool | None:
    """True if Modal accepts the credentials, False if it refuses them, None if it can't be
    reached in time."""
    import concurrent.futures

    import modal.client
    from modal.exception import AuthError

    def go() -> bool:
        try:
            modal.client.Client.verify(server_url, (token_id, token_secret))
        except AuthError:
            return False
        return True

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(go).result(timeout=VERIFY_TIMEOUT_S)
    except Exception:  # noqa: BLE001 - unreachable, timed out: unknown, not refused
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def status(verify: bool = True) -> dict[str, Any]:
    """Whether paid compute is switched on, whether Modal credentials are configured, and
    (with `verify`) whether Modal accepts them. Never spends anything."""
    out: dict[str, Any] = {
        "modal_enabled": modal_enabled(),
        "credentials": False,
        "authenticated": None,
    }
    try:
        from modal.config import config
    except ImportError:
        out["installed"] = False
        return out
    out["installed"] = True
    token_id, token_secret = config.get("token_id"), config.get("token_secret")
    out["credentials"] = bool(token_id and token_secret)
    if verify and out["credentials"]:
        out["authenticated"] = _verify_credentials(config.get("server_url"), token_id, token_secret)
    return out
