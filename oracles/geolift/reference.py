"""Calls into the GeoLift reference app on Modal (adapters/modal_apps/geolift_reference_app.py),
through the shared spend ledger (`caliper_sim.lab.budget`).

GeoLift and augsynth never run locally. Every call is charged to the lab's locked
ledger, tagged `"geolift": true`, as the SBC and head-to-head batches are: the
batch is reserved before the app starts and fails closed if GeoLift's committed
spend plus the batch's worst case would pass GeoLift's share (`SHARE_USD`), or if
everything committed would pass the lab cap. Each chunk reserves its worst case
(every call hitting the function timeout), progress is written after every call,
a call that returns nothing is charged at the full timeout, and the time spent
starting the app (the image build, on a first run) is charged at the container
rate too.

Numbers cross as base64 little-endian float64 (`enc`/`dec`), so fixtures hold
exactly the doubles R computed.
"""

from __future__ import annotations

import base64
import importlib.util
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from caliper_sim.lab import budget

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "adapters" / "modal_apps" / "geolift_reference_app.py"

#: GeoLift's share of the lab's Modal cap (the owner's allotment for this port).
SHARE_USD = 5.0
#: The reference container: 2 cores, 4 GiB (geolift_reference_app.py).
CORES, MEM_GIB = 2.0, 4.0
#: A call that returns nothing is charged at the function timeout.
TIMEOUT_S = 1800.0
#: Calls dispatched at once at most.
CHUNK = 8


class GeoLiftBudgetError(budget.BudgetError):
    pass


def enc(x: Any) -> str:
    return base64.b64encode(np.ascontiguousarray(x, dtype="<f8").tobytes()).decode()


def dec(s: str | dict) -> np.ndarray:
    if isinstance(s, dict):
        s = s["b64"]
    return np.frombuffer(base64.b64decode(s), dtype="<f8").copy()


def usd_per_second() -> float:
    return (CORES * budget.CPU_CORE_HOUR + MEM_GIB * budget.MEM_GIB_HOUR) / 3600.0


def committed_geolift(led: dict[str, Any]) -> float:
    f = budget.overhead(led)
    return sum(budget.batch_cost(b, f) for b in led["batches"] if b.get("geolift"))


def cap_for(led: dict[str, Any], share: float = SHARE_USD) -> float:
    """Everyone else's committed spend plus GeoLift's share, never above the lab cap."""
    share = min(budget._finite(share, "the GeoLift share"), SHARE_USD)
    others = budget.committed(led) - committed_geolift(led)
    return min(budget.CAP_USD, others + share)


def _module():
    spec = importlib.util.spec_from_file_location("geolift_reference_app", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def call(
    payloads: Sequence[dict],
    seconds_per_payload: Sequence[float],
    *,
    note: str,
    share: float = SHARE_USD,
    build_s: float = 900.0,
    log=print,
) -> list[dict | None]:
    """Run payloads on Modal and return their outputs in order (None for a failed
    call). `seconds_per_payload` is each call's projected container time;
    `build_s` the projected image build and app start."""
    payloads = list(payloads)
    secs = [float(s) for s in seconds_per_payload]
    if len(secs) != len(payloads):
        raise ValueError("one projection per payload")
    rate = usd_per_second()
    led = budget.load_ledger()
    factor = budget.overhead(led)
    proj = (sum(secs) + build_s) * rate * factor
    g = budget.guard(proj, led, cap_for(led, share))  # fails closed before any start
    log(
        f"geolift: projected ${proj:.2f} for {len(payloads)} calls (GeoLift committed "
        f"${committed_geolift(led):.2f} of its ${share:.2f}; lab committed "
        f"${g['spent_usd']:.2f})"
    )

    def limit(ledger: dict[str, Any]) -> float:
        return cap_for(ledger, share)

    mod = _module()  # before reserving: a broken app file reserves nothing
    worst = TIMEOUT_S * rate * factor
    batch_id = f"geolift_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}"
    budget.reserve(
        {
            "batch_id": batch_id,
            "app_id": None,
            "geolift": True,
            "started": datetime.now(UTC).isoformat(),
            "ended": None,
            "n_tasks": len(payloads),
            "actual_usd": None,
            "note": note,
        },
        proj,
        budget.CAP_USD,
        limit=limit,
    )
    out: list[dict | None] = [None] * len(payloads)
    measured_s = 0.0
    done = failed = 0
    stopped = None
    t_start = time.perf_counter()
    started = False
    try:
        with mod.app.run():
            started = True
            measured_s += time.perf_counter() - t_start  # image build and app start
            budget.update_batch(
                batch_id, app_id=mod.app.app_id, measured_usd=round(measured_s * rate, 4)
            )
            i = 0
            while i < len(payloads):

                def rest(n: int, i: int = i) -> float:
                    return sum(secs[i + n :]) * rate * factor

                n, lab = budget.reserve_chunk(
                    batch_id,
                    measured_s * rate,
                    min(CHUNK, len(payloads) - i),
                    worst,
                    rest,
                    budget.CAP_USD,
                    limit=limit,
                )
                if n == 0:
                    stopped = (
                        f"the next call's worst case (${worst:.2f}) would pass GeoLift's "
                        f"${share:.2f} share or the lab cap (lab committed ${lab:.2f})"
                    )
                    log(f"geolift: stopping early: {stopped}")
                    break
                in_flight = n
                for k, res in enumerate(mod.run.map(payloads[i : i + n], return_exceptions=True)):
                    in_flight -= 1
                    if isinstance(res, BaseException):
                        failed += 1
                        measured_s += TIMEOUT_S
                        log(f"  call failed (charged at the timeout): {res!r}"[:2000])
                    else:
                        out[i + k] = res
                        measured_s += float(res.get("container_seconds", TIMEOUT_S)) + 5.0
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
                log(f"  {done + failed}/{len(payloads)} calls; measured ${measured_s * rate:.3f}")
    finally:
        if not started:  # a failed image build is billed too
            measured_s += time.perf_counter() - t_start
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
    log(f"geolift: batch {batch_id} measured ${measured_s * rate:.3f}")
    return out
