"""Fixes from the Codex review of PR #26: the budget guard under failure, Monte Carlo
errors that respect shared worlds, the history-window marginal truth, record keys,
retries and stderr progress (D225)."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from caliper_sim.lab import atlas, budget, grid, runner
from caliper_sim.lab.settings import DEFAULT
from caliper_sim.lab.store import Store, platform_tag, task_key


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    return p


# --- budget guard -------------------------------------------------------------------


@pytest.mark.parametrize("cap", [math.nan, math.inf, -1.0, budget.CAP_USD + 0.01])
def test_guard_rejects_non_finite_negative_and_raised_caps(cap) -> None:
    with pytest.raises(budget.BudgetError):
        budget.guard(1.0, {"batches": []}, cap)


@pytest.mark.parametrize("proj", [math.nan, math.inf, -0.5])
def test_guard_rejects_non_finite_projections(proj) -> None:
    with pytest.raises(budget.BudgetError):
        budget.guard(proj, {"batches": []}, 50.0)


def test_reserve_counts_the_projection_until_the_batch_reports(ledger) -> None:
    first, second = 0.6 * budget.CAP_USD, 0.5 * budget.CAP_USD  # $30 and $25 at a $50 cap
    budget.reserve(
        {"batch_id": "a", "app_id": "ap-a", "started": "2026-10-17T00:00:00+00:00"}, first
    )
    led = budget.load_ledger()
    assert budget.spent(led) == pytest.approx(first)
    # a second batch can't take the remaining headroom twice
    with pytest.raises(budget.BudgetError):
        budget.reserve({"batch_id": "b", "app_id": "ap-b", "started": "x"}, second)


def test_a_killed_client_leaves_its_exposure_counted_and_reconcile_closes_it(ledger) -> None:
    t0 = datetime(2026, 10, 17, tzinfo=UTC)
    budget.reserve({"batch_id": "a", "app_id": "ap-a", "started": t0.isoformat()}, 10)
    budget.update_batch("a", measured_usd=1.0, reserved_usd=8.0)  # progress, then death
    led = budget.load_ledger()
    assert budget.spent(led) == pytest.approx(1.0 * budget.DEFAULT_OVERHEAD + 8.0)
    # soon after: still treated as running
    budget.reconcile(now=datetime.now(UTC), billed=lambda *a: 3.0)
    assert not budget.load_ledger()["batches"][0].get("ended")
    # long after: closed as interrupted, billed, final, reservation released
    late = datetime.now(UTC) + budget.ABANDONED_AFTER + budget.BILLING_SETTLE + timedelta(hours=1)
    budget.reconcile(now=late, billed=lambda *a: 3.0)
    b = budget.load_ledger()["batches"][0]
    assert b["interrupted"] and b["billing_final"] and b["reserved_usd"] == 0
    assert budget.spent(budget.load_ledger()) == pytest.approx(3.0)


def test_billing_counts_at_the_larger_figure_until_it_settles(ledger) -> None:
    ended = datetime(2026, 10, 17, 10, tzinfo=UTC)
    budget.record_batch(
        {
            "batch_id": "a",
            "app_id": "ap-a",
            "started": (ended - timedelta(hours=1)).isoformat(),
            "ended": ended.isoformat(),
            "measured_usd": 4.0,
        }
    )
    budget.reconcile(now=ended + timedelta(minutes=30), billed=lambda *a: 1.0)  # lagging
    b = budget.load_ledger()["batches"][0]
    assert b["actual_usd"] == 1.0 and not b.get("billing_final")
    assert budget.spent(budget.load_ledger()) == pytest.approx(4.0 * budget.DEFAULT_OVERHEAD)
    budget.reconcile(now=ended + timedelta(hours=3), billed=lambda *a: 5.5)  # refreshed
    b = budget.load_ledger()["batches"][0]
    assert b["actual_usd"] == 5.5 and b["billing_final"]
    assert budget.spent(budget.load_ledger()) == pytest.approx(5.5)


class FakeBackend:
    """Modal stand-in: every world times out (the worst case), recording chunk sizes."""

    def __init__(self) -> None:
        self.chunks: list[int] = []
        self.ledger_seen: list[float] = []

    @contextmanager
    def session(self):
        yield "ap-fake"

    def map(self, args, settings_json):
        self.chunks.append(len(args))
        self.ledger_seen.append(budget.spent(budget.load_ledger()))
        for _ in args:
            yield TimeoutError("hit its timeout of 3600s")


def test_chunks_are_sized_so_their_worst_case_fits_under_the_cap(ledger, tmp_path, monkeypatch):
    worst = budget.worst_case_usd_per_world(budget.DEFAULT_OVERHEAD)
    tasks = grid.tasks("dev", 6, [("qsr", "small", "sampled"), ("dtc", "small", "sampled")])
    # a cheap projection, so only the worst case limits the chunks
    monkeypatch.setattr(
        budget,
        "project",
        lambda ts, *a, **k: {
            "to_run": len(ts),
            "container_seconds": 0.0,
            "measured_usd": 0.0,
            "projected_usd": 0.0,
        },
    )
    cap = 3.5 * worst
    fake = FakeBackend()
    out = runner._run_modal(
        [(t, f"k{i}") for i, t in enumerate(tasks)],
        DEFAULT,
        Store(tmp_path),
        lambda m: None,
        cap=cap,
        note="test",
        backend=fake,
    )
    # every chunk's worst case fitted in what was left; spend never passed the cap
    assert fake.chunks and all(n * worst <= cap + 1e-9 for n in fake.chunks)
    assert budget.spent(budget.load_ledger()) <= cap + 1e-9
    assert out["stopped"] and "worst case" in out["stopped"]
    assert sum(fake.chunks) == 3  # three timeouts fit under 3.5x the worst case
    st = Store(tmp_path)
    assert all(st.get(f"k{i}")["failed"] for i in range(3))


def test_stored_failures_are_retried_and_refusals_are_not(tmp_path) -> None:
    s = Store(tmp_path)
    t1, t2, t3 = grid.tasks("dev", 3, [("qsr", "small", "sampled")])
    v = runner._versions()
    plat = platform_tag("modal")
    s.put(task_key(t1, DEFAULT, v, plat), {"task": t1.to_dict(), "failed": "timeout"})
    s.put(task_key(t2, DEFAULT, v, plat), {"task": t2.to_dict(), "data_refused": {"codes": []}})
    todo = [t for t, _ in runner.pending([t1, t2, t3], DEFAULT, "modal", s)]
    assert todo == [t1, t3]


def test_progress_goes_to_stderr(tmp_path, capsys) -> None:
    runner.run([], DEFAULT, target="local", store=Store(tmp_path))
    out = capsys.readouterr()
    assert out.out == "" and "lab:" in out.err


# --- record identity ----------------------------------------------------------------


def test_versions_name_the_real_generator_and_the_source() -> None:
    from caliper_sim.lab.loop import versions

    v = versions()
    assert "?" not in v.values()
    assert v["worlds"].startswith("caliper-worlds/")
    assert len(v["source"]) == 16


# --- Monte Carlo errors with shared worlds -------------------------------------------


def test_errors_are_clustered_by_world() -> None:
    rng = np.random.default_rng(1)
    world_effect = rng.normal(size=40)
    keys = np.repeat(np.arange(40), 5)
    x = pd.Series(world_effect[keys] + 0.1 * rng.normal(size=200))
    _, naive, _ = atlas._mean_se(x)
    _, clustered, _ = atlas._mean_se(x, pd.Series(keys))
    # five near-copies per world: the honest error is about sqrt(5) times the naive one
    assert clustered > 1.8 * naive
    # by hand: per-world totals around the mean
    m = x.mean()
    tot = x.groupby(keys).sum()
    cnt = x.groupby(keys).size()
    want = math.sqrt(40 / 39 * ((tot - m * cnt) ** 2).sum()) / 200
    assert clustered == pytest.approx(want)
    # one unit per world: the usual standard error
    _, single, _ = atlas._mean_se(x[:40], pd.Series(np.arange(40)))
    assert single == pytest.approx(x[:40].std(ddof=1) / math.sqrt(40))


def test_median_over_brands_has_a_bootstrap_error() -> None:
    x = pd.Series([0.1, 0.2, 0.3, 5.0, 9.0, 0.25, 0.15])
    med, se = atlas._median_se(x, pd.Series(range(7)))
    assert med == pytest.approx(0.25) and se is not None and se > 0


# --- marginal truth over the history -------------------------------------------------


def test_estimand_mroi_is_the_history_window_finite_difference() -> None:
    """Codex's check: dtc/small seed 2, paid social. +1% of its spend over the history's
    days, the KPI added on those days, per unit of added spend: 5.56 (the generator's
    whole-span mROI, which the first run scored, is 4.84)."""
    import pyarrow.compute as pc

    from caliper.contracts import Intervention
    from caliper_sim.lab import experiments
    from caliper_sim.lab.loop import _history, truth_for
    from caliper_sim.worlds import simulate

    cfg = grid.WorldTask("dev", "dtc", "small", "sampled", seed=2, index=2).config()
    n = cfg.n_days
    full = simulate(cfg.model_copy(update={"n_days": n + experiments.future_days(DEFAULT)}))
    tr = truth_for(_history(full, n), full, n, None)
    geos = [g.geo_id for g in cfg.geos]
    up = simulate(
        full.config,
        [Intervention(channel_id="paid_social", geo_ids=geos, start_day=0, end_day=n,
                      spend_multiplier=1.02)],
    )  # fmt: skip

    def tot(w, col, table, ch=None):
        h = _history(w, n)
        t = getattr(h, table)
        if ch:
            t = t.filter(pc.equal(t["channel_id"], ch))
        return pc.sum(t[col]).as_py()

    fd = (tot(up, "true_value", "kpi") - tot(full, "true_value", "kpi")) / (
        tot(up, "spend", "media", "paid_social") - tot(full, "spend", "media", "paid_social")
    )
    got = tr["estimand"]["paid_social"]["mroi"]
    assert got == pytest.approx(5.56, abs=0.01)
    assert got == pytest.approx(fd, rel=0.01)  # +1% and +2% agree: it is the marginal
    gen = {c.channel_id: c.mroi for c in full.truth.channels}["paid_social"]
    assert abs(gen - got) > 0.5


# --- re-check of the guard: atomic chunk reservations, failed refreshes, effective end


def test_concurrent_chunk_reservations_never_share_headroom(ledger) -> None:
    """Two batches sizing chunks at the same moment: without one locked check-and-reserve
    both see the same headroom and together commit past the cap."""
    import threading
    import time

    worst = 1.0
    for bid in ("a", "b", "c", "d"):
        budget.reserve({"batch_id": bid, "app_id": f"ap-{bid}", "started": "x"}, 0.0, 50)
    start = threading.Barrier(4)
    got = {}

    def slow_rest(n):
        time.sleep(0.01)  # widen the window between the check and the reservation
        return 0.0

    def size(bid):
        start.wait()
        got[bid] = budget.reserve_chunk(bid, 0.0, 30, worst, slow_rest, 50)[0]

    ts = [threading.Thread(target=size, args=(b,)) for b in ("a", "b", "c", "d")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sum(got.values()) == 50
    assert budget.committed(budget.load_ledger()) <= 50 + 1e-9


def test_a_chunk_that_cannot_fit_reserves_nothing(ledger) -> None:
    budget.reserve({"batch_id": "a", "app_id": "ap-a", "started": "x"}, 49.5, 50)
    budget.reserve({"batch_id": "b", "app_id": "ap-b", "started": "x"}, 0.0, 50)
    n, committed = budget.reserve_chunk("b", 0.0, 10, 1.0, lambda n: 0.0, 50)
    assert n == 0 and committed == pytest.approx(49.5)
    b = budget.load_ledger()["batches"][1]
    assert b["reserved_usd"] == 0.0


def test_a_failed_billing_refresh_never_finalises(ledger) -> None:
    ended = datetime(2026, 10, 17, 10, tzinfo=UTC)
    budget.record_batch(
        {
            "batch_id": "a",
            "app_id": "ap-a",
            "started": (ended - timedelta(hours=1)).isoformat(),
            "ended": ended.isoformat(),
            "measured_usd": 2.0,
            "reserved_usd": 3.0,
        }
    )
    budget.reconcile(now=ended + timedelta(minutes=20), billed=lambda *a: 1.0)  # stale bill
    budget.reconcile(now=ended + timedelta(hours=5), billed=lambda *a: None)  # refresh fails
    b = budget.load_ledger()["batches"][0]
    assert not b.get("billing_final") and b["reserved_usd"] == 3.0 and b["actual_usd"] == 1.0
    assert budget.spent(budget.load_ledger()) == pytest.approx(2.0 * budget.DEFAULT_OVERHEAD + 3)
    # the next successful, settled refresh is final
    budget.reconcile(now=ended + timedelta(hours=6), billed=lambda *a: 4.2)
    b = budget.load_ledger()["batches"][0]
    assert b["billing_final"] and b["reserved_usd"] == 0.0
    assert budget.spent(budget.load_ledger()) == pytest.approx(4.2)


def test_an_interrupted_batch_ends_a_timeout_after_its_last_progress(ledger) -> None:
    """Worlds in flight when the client died run on until their timeout, so billing
    settles two hours after last progress plus the timeout, not after last progress."""
    last = datetime(2026, 10, 17, 10, tzinfo=UTC)
    budget.record_batch(
        {
            "batch_id": "a",
            "app_id": "ap-a",
            "started": (last - timedelta(hours=1)).isoformat(),
            "ended": None,
            "measured_usd": 1.0,
            "reserved_usd": 4.0,
            "updated": last.isoformat(),
        }
    )
    timeout = timedelta(seconds=budget.FUNCTION_TIMEOUT_S)
    # abandoned, and two hours past last progress, but not past last progress + timeout
    at = last + max(budget.ABANDONED_AFTER, budget.BILLING_SETTLE) + timedelta(minutes=1)
    assert at - last >= budget.BILLING_SETTLE and at - (last + timeout) < budget.BILLING_SETTLE
    budget.reconcile(now=at, billed=lambda *a: 2.0)
    b = budget.load_ledger()["batches"][0]
    assert b["interrupted"] and b["ended"] == (last + timeout).isoformat()
    assert not b.get("billing_final") and b["reserved_usd"] == 4.0
    budget.reconcile(now=last + timeout + budget.BILLING_SETTLE, billed=lambda *a: 2.5)
    b = budget.load_ledger()["batches"][0]
    assert b["billing_final"] and budget.spent(budget.load_ledger()) == pytest.approx(2.5)


_RECORD_PATH = """
import json, sys
from caliper_sim.lab import grid
from caliper_sim.lab.loop import run_world
from caliper_sim.lab.settings import Sampler, Settings
s = Settings(sampler=Sampler(warmup=30, draws=30), screen_iterations=50, screen_trials=1)
rec = run_world(grid.WorldTask("dev", "qsr", "small", "sampled", seed=3, index=3), s)
assert not rec.get("errors"), rec.get("errors")
mods = {
    m: getattr(sys.modules[m], "__file__", None)
    for m in list(sys.modules)
    if m.split(".")[0] in ("caliper", "caliper_sim")
}
print(json.dumps(mods))
"""


def test_source_hash_covers_the_record_path() -> None:
    """Every `caliper` / `caliper_sim` module that one world unit loads (in a fresh
    process, so other tests' imports don't count) is in the hashed source, so a change
    to any of them (the convergence rule in `caliper.diagnostics`, say) gives new keys."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    from caliper_sim.lab.loop import source_files

    out = subprocess.run(
        [sys.executable, "-c", _RECORD_PATH],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "RAYON_NUM_THREADS": "2"},
        timeout=600,
    )
    loaded = json.loads(out.stdout.strip().splitlines()[-1])
    covered = {p.resolve() for _, p in source_files()}
    missing = sorted(m for m, f in loaded.items() if f and Path(f).resolve() not in covered)
    assert "caliper.diagnostics" in loaded and "caliper.calibration" in loaded
    assert not missing, f"on the record path but not in the source hash: {missing}"
