"""Running batches of world units locally or on Modal, resumably, within the budget.

    from caliper_sim.lab import runner
    runner.run(tasks, settings, target="local")            # tiny batches on this machine
    runner.run(tasks, settings, target="modal", cap=50)     # scale, behind the guard

Local runs are for a handful of worlds (one at a time, 4 sampler threads; the
build Mac runs at most two heavy jobs). Modal runs dispatch in chunks; after
each chunk the guard re-checks spend with the time actually measured, so a
batch that turns out dearer than projected stops before the cap.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
import uuid
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from caliper_sim.lab import budget, experiments
from caliper_sim.lab.grid import WorldTask
from caliper_sim.lab.settings import Settings
from caliper_sim.lab.store import Store, platform_tag, task_key

CHUNK = 150


def _versions() -> dict[str, str]:
    from caliper_sim.lab.loop import versions

    return versions()


def pending(
    tasks: list[WorldTask], s: Settings, target: str, store: Store
) -> list[tuple[WorldTask, str]]:
    v, plat = _versions(), platform_tag(target)
    out = []
    for t in tasks:
        k = task_key(t, s, v, plat)
        r = store.get(k)
        # a stored failure (timeout, crash) is retried; a refused world is an outcome
        if r is None or r.get("failed"):
            out.append((t, k))
    return out


def cost_model(s: Settings, store: Store) -> budget.CostModel:
    """Fitted on stored records with the same sampler (time scales with the sampler's
    iterations and with the core fits a record ran, which `budget.size_of` counts, not
    with the rest of the settings; D252)."""
    want = s.sampler.model_dump()
    recs = [
        r
        for r in store.all()
        if not r.get("failed") and r.get("fits") is not None and r.get("sampler", want) == want
    ]
    return budget.CostModel.fit(recs, s.sampler.warmup + s.sampler.draws)


def estimate(
    tasks: list[WorldTask], s: Settings, target: str = "modal", store: Store | None = None
) -> dict[str, Any]:
    store = store or Store()
    todo = pending(tasks, s, target, store)
    model = cost_model(s, store)
    led = budget.load_ledger()
    proj = budget.project(
        [t for t, _ in todo],
        model,
        s.sampler.warmup + s.sampler.draws,
        experiments.future_days(s),
        budget.overhead(led),
        s,
    )
    return {
        "tasks": len(tasks),
        "already_done": len(tasks) - len(todo),
        **proj,
        "cost_model": {"a": model.a, "b": model.b, "resid_sd": model.resid_sd, "n": model.n},
        "overhead_factor": budget.overhead(led),
        "spent_usd": budget.spent(led),
        "cap_usd": budget.CAP_USD,
    }


def run(
    tasks: list[WorldTask],
    s: Settings,
    *,
    target: str = "local",
    cap: float = budget.CAP_USD,
    store: Store | None = None,
    note: str = "",
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    # progress goes to stderr: stdout is the JSON envelope's
    log = log or (lambda m: print(m, file=sys.stderr, flush=True))
    store = store or Store()
    todo = pending(tasks, s, target, store)
    log(
        f"lab: {len(tasks)} tasks, {len(tasks) - len(todo)} already stored, {len(todo)} to run "
        f"({target})"
    )
    if not todo:
        return {"ran": 0, "failed": 0, "skipped": len(tasks)}
    if target == "local":
        return _run_local(todo, s, store, log)
    if target == "modal":
        return _run_modal(todo, s, store, log, cap=cap, note=note)
    raise ValueError(f"unknown target {target!r} (local or modal)")


def _run_local(todo, s: Settings, store: Store, log) -> dict[str, Any]:
    from caliper_sim.lab.loop import run_world

    ran = failed = 0
    for t, k in todo:
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                rec = run_world(t, s)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                log(f"  failed {t}: {exc}")
                continue
        rec["runtime"] = {"target": "local", "platform": platform_tag("local")}
        store.put(k, rec)
        ran += 1
        log(
            f"  {t.business_model}/{t.profile}/{t.variant}/{t.index}: "
            f"{time.perf_counter() - t0:.1f}s fit {rec['fit'].get('status')} "
            f"converged {rec['fit'].get('converged')}"
        )
    return {"ran": ran, "failed": failed}


class ModalBackend:
    """The Modal app: `session()` starts it and yields its app id; `map()` runs world units
    and yields their records (or exceptions) as they finish."""

    def __init__(self) -> None:
        from caliper_sim.lab.modal_app import app, world_unit

        self.app, self.fn = app, world_unit

    @contextlib.contextmanager
    def session(self):
        with self.app.run():
            yield self.app.app_id

    def map(self, args: list[dict], settings_json: str):
        return self.fn.map(
            args,
            kwargs={"settings_json": settings_json},
            return_exceptions=True,
            order_outputs=False,
        )


def _run_modal(
    todo, s: Settings, store: Store, log, *, cap: float, note: str, backend=None
) -> dict[str, Any]:
    cap = budget.check_cap(cap)
    led = budget.load_ledger()
    factor = budget.overhead(led)
    model = cost_model(s, store)
    draws = s.sampler.warmup + s.sampler.draws
    fut = experiments.future_days(s)
    worst = budget.worst_case_usd_per_world(factor)
    rate = budget.usd_per_container_second()

    def projected(tasks) -> float:
        return (
            budget.project(tasks, model, draws, fut, factor, s)["projected_usd"] if tasks else 0.0
        )

    proj = projected([t for t, _ in todo])
    g = budget.guard(proj, led, cap)  # refuse before starting an app at all
    log(
        f"lab: projected ${proj:.2f} for {len(todo)} worlds "
        f"(spent ${g['spent_usd']:.2f}, cap ${cap:.0f}, ledger {budget.ledger_path()}); "
        "dispatching"
    )
    backend = backend or ModalBackend()
    batch_id = f"lab_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}"
    measured_s = 0.0
    ran = failed = 0
    stopped = None
    settings_json = s.model_dump_json()
    by_key = {k: t for t, k in todo}
    keys = list(by_key)
    with backend.session() as app_id:
        budget.reserve(
            {
                "batch_id": batch_id,
                "app_id": app_id,
                "started": datetime.now(UTC).isoformat(),
                "ended": None,
                "settings_hash": s.settings_hash(),
                "n_tasks": len(todo),
                "actual_usd": None,
                "note": note,
            },
            proj,
            cap,
        )
        i = 0
        while i < len(keys):
            # size the next chunk so its worst case (every world hitting the timeout) fits
            # under the cap, with the rest of the batch still projected; checked and
            # reserved in one locked step, so concurrent batches can't share headroom
            n, committed = budget.reserve_chunk(
                batch_id,
                measured_s * rate,
                min(CHUNK, len(keys) - i),
                worst,
                lambda n, i=i: projected([by_key[k] for k in keys[i + n :]]),
                cap,
            )
            if n == 0:
                stopped = (
                    f"the next world's worst case (${worst:.2f}) would take spend past the "
                    f"${cap:.0f} cap (committed ${committed:.2f})"
                )
                log(f"lab: stopping early: {stopped}")
                break
            chunk = keys[i : i + n]
            in_flight = n
            rest_usd = projected([by_key[k] for k in keys[i + n :]])
            key_of = {_tid(by_key[k].to_dict()): k for k in chunk}
            seen: set[str] = set()
            errs: list[str] = []
            for rec in backend.map([by_key[k].to_dict() for k in chunk], settings_json):
                in_flight -= 1
                if isinstance(rec, BaseException):
                    failed += 1
                    errs.append(f"{type(rec).__name__}: {rec}"[:500])
                    log(f"  failed (no record): {rec!r}"[:300])
                    measured_s += float(budget.FUNCTION_TIMEOUT_S)
                else:
                    k = key_of[_tid(rec["task"])]
                    seen.add(k)
                    rec["runtime"] = {
                        "target": "modal",
                        "platform": platform_tag("modal"),
                        "batch_id": batch_id,
                        "app_id": app_id,
                    }
                    if rec.get("failed"):
                        failed += 1
                        log(f"  failed {by_key[k]}: {rec['failed'][-300:]}")
                        measured_s += float(rec.get("timing", {}).get("total") or 0)
                    else:
                        measured_s += float(rec["timing"].get("function") or rec["timing"]["total"])
                        ran += 1
                    store.put(k, rec)
                # progress after every world, so a dead client leaves its exposure counted
                budget.update_batch(
                    batch_id,
                    measured_usd=round(measured_s * rate, 4),
                    reserved_usd=round(max(in_flight, 0) * worst + rest_usd, 4),
                    n_done=ran,
                    n_failed=failed,
                    container_seconds=round(measured_s, 1),
                )
            # worlds that returned nothing (Modal timeout, container crash): unordered
            # outputs don't say which input an exception belongs to, so they are the
            # chunk's tasks without a result (billed above at the timeout). Stored as
            # failed, so the atlas counts them and a rerun retries them.
            for k in chunk:
                if k not in seen and errs:
                    store.put(
                        k,
                        {
                            "task": by_key[k].to_dict(),
                            "settings_hash": s.settings_hash(),
                            "failed": "no result from Modal: " + "; ".join(sorted(set(errs))),
                            "timing": {"total": float(budget.FUNCTION_TIMEOUT_S)},
                            "runtime": {
                                "target": "modal",
                                "platform": platform_tag("modal"),
                                "batch_id": batch_id,
                                "app_id": app_id,
                            },
                        },
                    )
            i += n
            log(f"  {ran + failed}/{len(keys)} done; measured ${measured_s * rate:.2f}")
    budget.update_batch(
        batch_id,
        ended=datetime.now(UTC).isoformat(),
        measured_usd=round(measured_s * rate, 4),
        reserved_usd=0.0,
        n_done=ran,
        n_failed=failed,
        container_seconds=round(measured_s, 1),
        stopped=stopped,
    )
    return {
        "ran": ran,
        "failed": failed,
        "batch_id": batch_id,
        "app_id": app_id,
        "measured_usd": measured_s * rate,
        "stopped": stopped,
    }


def _tid(d: dict) -> tuple:
    return (d["business_model"], d["profile"], d["variant"], d["seed"])


def dumps(x: Any) -> str:
    return json.dumps(x, indent=1, default=str)
