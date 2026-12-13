"""Heavy SBC batches on Modal, behind the lab's budget guard (D336).

Every batch is recorded in the lab's spend ledger (`caliper_sim.lab.budget`), tagged
`"sbc": true`. SBC has its own share of the lab cap, `SBC_SHARE_USD`: a batch is
refused if SBC's committed spend plus the batch's projection would pass the share,
or if everything committed plus the projection would pass the lab cap. As in the lab:
the projection comes from measured fits (a run must have a measured pilot first),
each chunk is sized so its worst case (every call hitting the hour) fits under the
cap, progress is written after every call, and a call that returns nothing is charged
at the full timeout.
"""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from caliper_sim.lab import budget

#: SBC's share of the lab's Modal cap (the owner's allotment for this package).
SBC_SHARE_USD = 8.0
#: Calls dispatched at once at most (each chunk is re-checked against the cap).
CHUNK = 40
#: A call that returns nothing is charged at Modal's hour.
TIMEOUT_S = 3600.0


class SbcBudgetError(budget.BudgetError):
    pass


def sbc_committed(led: dict[str, Any]) -> float:
    f = budget.overhead(led)
    return sum(budget.batch_cost(b, f) for b in led["batches"] if b.get("sbc"))


def cap_for(led: dict[str, Any], share: float = SBC_SHARE_USD) -> float:
    """The lab-wide cap a batch is checked against: everyone else's committed spend plus
    SBC's share, never above the lab cap."""
    share = min(budget._finite(share, "the SBC share"), SBC_SHARE_USD)
    others = budget.committed(led) - sbc_committed(led)
    return min(budget.CAP_USD, others + share)


def usd_per_second() -> float:
    return budget.usd_per_container_second()


class ModalBackend:
    """The SBC Modal app: `session()` starts it and yields its app id; `map(fn, args)`
    yields results (or exceptions) as calls finish."""

    def __init__(self) -> None:
        from caliper_sim.sbc import modal_app

        self.mod = modal_app

    @contextlib.contextmanager
    def session(self):
        with self.mod.app.run():
            yield self.mod.app.app_id

    def map(self, fn: str, args: list[dict]):
        return getattr(self.mod, fn).map(args, return_exceptions=True, order_outputs=False)


def dispatch(
    fn: str,
    jobs: list[dict[str, Any]],
    seconds_per_job: list[float],
    on_result: Callable[[dict[str, Any]], float],
    *,
    note: str,
    share: float = SBC_SHARE_USD,
    log=print,
    backend=None,
) -> dict[str, Any]:
    """Run `jobs` through Modal function `fn`. `seconds_per_job` is each job's projected
    container time (measured fits x a platform margin); `on_result(result)` stores a
    result and returns the container seconds it measured."""
    if len(jobs) != len(seconds_per_job):
        raise ValueError("one projection per job")
    rate = usd_per_second()
    led = budget.load_ledger()
    factor = budget.overhead(led)
    cap = cap_for(led, share)
    proj = sum(seconds_per_job) * rate * factor
    g = budget.guard(proj, led, cap)  # a first check, before starting an app

    def limit(ledger: dict[str, Any]) -> float:
        return cap_for(ledger, share)

    log(
        f"sbc: projected ${proj:.2f} for {len(jobs)} calls (SBC committed "
        f"${sbc_committed(led):.2f} of its ${share:.2f}; lab committed ${g['spent_usd']:.2f}, "
        f"cap for this batch ${cap:.2f})"
    )
    worst = TIMEOUT_S * rate * factor
    backend = backend or ModalBackend()
    batch_id = f"sbc_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}"
    measured_s = 0.0
    done = failed = 0
    stopped = None
    with backend.session() as app_id:
        budget.reserve(
            {
                "batch_id": batch_id,
                "app_id": app_id,
                "sbc": True,
                "started": datetime.now(UTC).isoformat(),
                "ended": None,
                "n_tasks": len(jobs),
                "actual_usd": None,
                "note": note,
            },
            proj,
            budget.CAP_USD,
            limit=limit,
        )
        i = 0
        while i < len(jobs):

            def rest(n: int, i: int = i) -> float:
                return sum(seconds_per_job[i + n :]) * rate * factor

            # SBC's cap (others' committed + its share, never above the lab cap) is
            # computed inside the reservation's lock: others' spend moves it, and it can't
            # go stale between a read and the reservation (D339).
            n, committed = budget.reserve_chunk(
                batch_id,
                measured_s * rate,
                min(CHUNK, len(jobs) - i),
                worst,
                rest,
                budget.CAP_USD,
                limit=limit,
            )
            if n == 0:
                stopped = (
                    f"the next call's worst case (${worst:.2f}) would pass SBC's "
                    f"${share:.2f} share or the lab cap (lab committed ${committed:.2f})"
                )
                log(f"sbc: stopping early: {stopped}")
                break
            in_flight = n
            for res in backend.map(fn, jobs[i : i + n]):
                in_flight -= 1
                if isinstance(res, BaseException):
                    failed += 1
                    measured_s += TIMEOUT_S
                    log(f"  call failed (no result, charged at the hour): {res!r}"[:300])
                else:
                    measured_s += float(on_result(res))
                    done += 1
                budget.update_batch(
                    batch_id,
                    measured_usd=round(measured_s * rate, 4),
                    reserved_usd=round(max(in_flight, 0) * worst + rest(n), 4),
                    n_done=done,
                    n_failed=failed,
                    container_seconds=round(measured_s, 1),
                )
            i += n
            log(f"  {done + failed}/{len(jobs)} calls done; measured ${measured_s * rate:.2f}")
    budget.update_batch(
        batch_id,
        ended=datetime.now(UTC).isoformat(),
        measured_usd=round(measured_s * rate, 4),
        reserved_usd=0.0,
        n_done=done,
        n_failed=failed,
        container_seconds=round(measured_s, 1),
        stopped=stopped,
    )
    return {
        "batch_id": batch_id,
        "app_id": app_id,
        "calls": done,
        "failed_calls": failed,
        "measured_usd": measured_s * rate,
        "projected_usd": proj,
        "stopped": stopped,
    }
