"""One spend ledger for every worktree of the clone, merged from the branch snapshots
without double counting, safe across processes, and failing closed (D320)."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import textwrap
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from caliper_sim.lab import budget, commands

T0 = "2026-10-22T00:00:00+00:00"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True
    ).stdout


@pytest.fixture
def clone(tmp_path):
    """A repository with two worktrees, like the main checkout and an agent's branch."""
    main = tmp_path / "caliper"
    main.mkdir()
    _git(main, "init", "-q", "-b", "master")
    _git(main, "config", "user.email", "t@example.com")
    _git(main, "config", "user.name", "t")
    (main / "README").write_text("x\n")
    _git(main, "add", "README")
    _git(main, "commit", "-qm", "init")
    wt = tmp_path / "wt" / "coverage"
    _git(main, "worktree", "add", "-q", str(wt), "-b", "coverage")
    return main, wt


@pytest.fixture
def live(clone, monkeypatch):
    """The live (git common dir) ledger, as every real run uses it: no override."""
    monkeypatch.delenv("CALIPER_LAB_LEDGER", raising=False)
    return clone


def _snapshot(root: Path, batches: list[dict]) -> None:
    p = budget.snapshot_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"cap_usd": budget.CAP_USD, "batches": batches}))


def _settled(bid: str, usd: float, at: str = "2026-10-20T10:00:00+00:00") -> dict:
    return {
        "batch_id": bid,
        "started": "2026-10-20T08:00:00+00:00",
        "ended": "2026-10-20T08:30:00+00:00",
        "measured_usd": usd / 2,
        "actual_usd": usd,
        "billed_at": at,
        "billing_final": True,
        "reserved_usd": 0.0,
    }


# --- one ledger for every worktree --------------------------------------------------


def test_two_worktrees_resolve_to_one_ledger_in_the_git_common_dir(clone) -> None:
    main, wt = clone
    a, b = budget.live_ledger_path(main), budget.live_ledger_path(wt)
    assert a == b
    assert a == (main / ".git" / "caliper" / "spend.json").resolve()
    # git doesn't track it: it lives outside both working trees
    assert not a.is_relative_to(wt.resolve()) and (main / ".git").resolve() in a.parents
    snaps = [p.resolve() for p in budget.worktree_snapshots(wt)]
    assert snaps[0] == budget.snapshot_path(wt).resolve()
    assert budget.snapshot_path(main).resolve() in snaps


def test_a_reservation_in_one_worktree_is_seen_by_the_guard_in_another(live, monkeypatch):
    main, wt = live
    monkeypatch.setattr(budget, "ROOT", wt)
    budget.reserve({"batch_id": "a", "app_id": "ap-a", "started": T0}, 0.7 * budget.CAP_USD)
    monkeypatch.setattr(budget, "ROOT", main)
    assert budget.spent(budget.load_ledger()) == pytest.approx(0.7 * budget.CAP_USD)
    with pytest.raises(budget.BudgetError):
        budget.reserve({"batch_id": "b", "app_id": "ap-b", "started": T0}, 0.5 * budget.CAP_USD)
    # neither worktree's committed snapshot was touched by the live ledger
    assert not budget.snapshot_path(wt).exists() and not budget.snapshot_path(main).exists()


# --- concurrent processes -----------------------------------------------------------

_WORKER = textwrap.dedent(
    """
    import os, sys, time
    from pathlib import Path
    from caliper_sim.lab import budget

    name, go, root = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    if root != "-":  # the live ledger of this worktree, as a real run uses it
        budget.ROOT = Path(root)
    while not go.exists():
        time.sleep(0.005)
    t0 = "2026-10-22T00:00:00+00:00"
    n = 0
    for i in range(1000):
        try:
            budget.reserve({"batch_id": f"{name}{i}", "app_id": "ap", "started": t0}, 1.0, 10.0)
        except budget.BudgetError:
            break
        n += 1
    budget.reserve({"batch_id": f"{name}-chunked", "app_id": "ap", "started": t0}, 0.0, 20.0)
    got = budget.reserve_chunk(f"{name}-chunked", 0.0, 30, 1.0, lambda k: 0.0, 20.0)[0]
    print(n, got)
    """
)


def _race(tmp_path, env: dict, roots: list[str]) -> list[tuple[int, int]]:
    go = tmp_path / "go"
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, name, str(go), root],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name, root in zip(("p", "q"), roots, strict=True)
    ]
    time.sleep(0.5)  # both imported and waiting
    go.touch()
    outs = [p.communicate(timeout=120) for p in procs]
    assert all(p.returncode == 0 for p in procs), [o[1] for o in outs]
    return [tuple(int(x) for x in o[0].split()) for o in outs]


def test_reservations_from_two_processes_never_pass_the_cap(tmp_path) -> None:
    led = tmp_path / "shared" / "spend.json"
    got = _race(tmp_path, {**os.environ, "CALIPER_LAB_LEDGER": str(led)}, ["-", "-"])
    # $1 reservations against a $10 cap: exactly ten in all, however they interleaved
    assert sum(n for n, _ in got) == 10
    # then chunks of $1 worlds up to a $20 cap: exactly ten more between them
    assert sum(c for _, c in got) == 10
    final = budget.load_ledger(led)
    assert len(final["batches"]) == 12
    assert budget.committed(final) == pytest.approx(20.0)


def test_two_worktrees_racing_on_the_live_ledger_share_one_cap(live, tmp_path) -> None:
    """The real path: two processes in two worktrees, each with its committed snapshot
    merged in, and no override."""
    main, wt = live
    _snapshot(main, [_settled("old-a", 1.5)])
    _snapshot(wt, [_settled("old-a", 1.5), _settled("old-b", 2.5)])  # a counted once
    env = {k: v for k, v in os.environ.items() if k != "CALIPER_LAB_LEDGER"}
    got = _race(tmp_path, env, [str(main), str(wt)])
    assert sum(n for n, _ in got) == 6  # $4 already spent, $10 cap
    assert sum(c for _, c in got) == 10
    final = budget.load_ledger(budget.live_ledger_path(main))
    assert len(final["batches"]) == 2 + 6 + 2
    assert budget.committed(final) == pytest.approx(20.0)


# --- seeding from the committed snapshots ---------------------------------------------


def test_branch_snapshots_merge_by_batch_id_without_double_counting(live, monkeypatch):
    main, wt = live
    unsettled = {**_settled("a", 2.0), "billing_final": None, "billed_at": None}
    # master's snapshot has a (not yet billed) and b; the branch's has a billed and c
    _snapshot(main, [unsettled, _settled("b", 3.0)])
    _snapshot(wt, [_settled("a", 2.5), _settled("c", 4.0)])
    monkeypatch.setattr(budget, "ROOT", wt)
    led = budget.load_ledger()
    assert sorted(b["batch_id"] for b in led["batches"]) == ["a", "b", "c"]
    assert budget.spent(led) == pytest.approx(2.5 + 3.0 + 4.0)  # a at its final bill
    # opened again, from either worktree, and after an export: still once each
    for root in (main, wt, main):
        monkeypatch.setattr(budget, "ROOT", root)
        assert budget.spent(budget.load_ledger()) == pytest.approx(9.5)
    out = commands.spend(reconcile=False, export=True)
    assert out["exported_to"] == str(budget.snapshot_path(main))
    snap = json.loads(budget.snapshot_path(main).read_text())
    assert sorted(b["batch_id"] for b in snap["batches"]) == ["a", "b", "c"]
    assert out["spent_usd"] == pytest.approx(9.5)
    assert budget.spent(budget.load_ledger()) == pytest.approx(9.5)


def test_a_stale_snapshot_never_rolls_back_the_live_ledger(live, monkeypatch):
    main, _ = live
    monkeypatch.setattr(budget, "ROOT", main)
    old = {
        "batch_id": "a",
        "started": "2026-10-20T08:00:00+00:00",
        "updated": "2026-10-20T08:01:00+00:00",
        "measured_usd": 0.0,
        "reserved_usd": 5.0,
    }
    _snapshot(main, [old])
    budget.load_ledger()
    # the batch ran on and finished in the live ledger (its client never exported)
    budget.update_batch("a", ended="2026-10-20T09:00:00+00:00", measured_usd=1.0, reserved_usd=0)
    led = budget.load_ledger()  # the committed snapshot still holds the old copy
    assert led["batches"][0]["reserved_usd"] == 0
    assert budget.spent(led) == pytest.approx(1.0 * budget.DEFAULT_OVERHEAD)


def test_a_live_batch_progressing_in_an_old_worktree_is_followed(live, monkeypatch):
    """A worktree on a branch from before the shared ledger still writes its own
    `bench/atlas/spend.json`; the guard elsewhere follows that batch as it progresses."""
    main, wt = live
    monkeypatch.setattr(budget, "ROOT", main)
    first = {"batch_id": "x", "started": "2026-10-22T01:00:00+00:00", "reserved_usd": 30.0}
    first["updated"] = "2026-10-22T01:00:00+00:00"
    _snapshot(wt, [first])
    assert budget.spent(budget.load_ledger()) == pytest.approx(30.0)
    later = {**first, "updated": "2026-10-22T01:10:00+00:00", "reserved_usd": 0.0}
    later.update(measured_usd=2.0, ended="2026-10-22T01:10:00+00:00")
    _snapshot(wt, [later])
    led = budget.load_ledger()
    assert len(led["batches"]) == 1
    assert budget.spent(led) == pytest.approx(2.0 * budget.DEFAULT_OVERHEAD)


# --- failing closed -------------------------------------------------------------------


def _no_dispatch(**_):  # the guard must refuse before reserving anything
    return budget.reserve({"batch_id": "z", "app_id": "ap-z", "started": T0}, 0.01)


def test_an_unreadable_ledger_refuses_and_is_left_alone(tmp_path, monkeypatch) -> None:
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    for bad in (
        '{"batches": [',
        '{"batches": {}}',
        "[1, 2]",
        '{"batches": [{"x": 1}]}',
        '{"batches": [{"batch_id": "a", "actual_usd": "1.2"}]}',
        '{"batches": [{"batch_id": "a", "reserved_usd": NaN}]}',
    ):
        p.write_text(bad)
        with pytest.raises(budget.BudgetError):
            _no_dispatch()
        assert p.read_text() == bad


def test_a_merge_conflict_in_a_snapshot_reads_as_both_sides(live, monkeypatch) -> None:
    main, wt = live
    monkeypatch.setattr(budget, "ROOT", main)
    ours = json.dumps({"batches": [_settled("a", 1.0), _settled("b", 2.0)]}, indent=1)
    theirs = json.dumps({"batches": [_settled("a", 1.0), _settled("c", 4.0)]}, indent=1)
    p = budget.snapshot_path(wt)
    p.parent.mkdir(parents=True)
    p.write_text(f"<<<<<<< HEAD\n{ours}\n=======\n{theirs}\n>>>>>>> master\n")
    led = budget.load_ledger()
    assert sorted(b["batch_id"] for b in led["batches"]) == ["a", "b", "c"]
    assert budget.spent(led) == pytest.approx(7.0)


def test_an_unreadable_worktree_snapshot_refuses_new_work(live, monkeypatch) -> None:
    main, wt = live
    monkeypatch.setattr(budget, "ROOT", main)
    p = budget.snapshot_path(wt)
    p.parent.mkdir(parents=True)
    p.write_text("<<<<<<< HEAD\n{\n")  # half a conflict: neither side is readable
    with pytest.raises(budget.BudgetError, match="spend.json"):
        _no_dispatch()


def test_a_snapshot_breaking_mid_batch_doesnt_stop_the_batch(live, monkeypatch) -> None:
    """A batch already running keeps recording progress and its end (else its
    reservation stays held); only new work is refused."""
    main, wt = live
    monkeypatch.setattr(budget, "ROOT", main)
    budget.reserve({"batch_id": "a", "app_id": "ap-a", "started": T0}, 5.0)
    p = budget.snapshot_path(wt)
    p.parent.mkdir(parents=True)
    p.write_text("not json")
    with pytest.warns(RuntimeWarning, match="unreadable snapshot"):
        budget.update_batch("a", measured_usd=1.0, reserved_usd=2.0)
    with pytest.warns(RuntimeWarning):
        budget.update_batch("a", ended=T0, reserved_usd=0.0)
    led = budget.read_ledger_file(budget.live_ledger_path(main))
    assert led["batches"][0]["reserved_usd"] == 0.0 and led["batches"][0]["ended"] == T0
    with pytest.raises(budget.BudgetError):
        _no_dispatch()


_HOLDER = textwrap.dedent(
    """
    import fcntl, sys, time
    with open(sys.argv[1], "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        print("held", flush=True)
        time.sleep(float(sys.argv[2]))
    """
)


def _hold(lock: Path, seconds: float) -> subprocess.Popen:
    lock.parent.mkdir(parents=True, exist_ok=True)
    h = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(lock), str(seconds)], stdout=subprocess.PIPE, text=True
    )
    assert h.stdout.readline().strip() == "held"
    return h


def test_a_ledger_held_by_another_process_refuses_new_work(tmp_path, monkeypatch) -> None:
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    monkeypatch.setattr(budget, "LOCK_TIMEOUT_S", 0.3)
    h = _hold(p.with_name(p.name + ".lock"), 3)
    try:
        with pytest.raises(budget.BudgetError, match="locked"):
            _no_dispatch()
    finally:
        h.kill()
        h.wait()
    assert not p.exists()


def test_progress_waits_out_a_long_held_lock(tmp_path, monkeypatch) -> None:
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    budget.reserve({"batch_id": "a", "app_id": "ap-a", "started": T0}, 5.0)
    monkeypatch.setattr(budget, "LOCK_TIMEOUT_S", 0.3)  # new work gives up quickly...
    h = _hold(p.with_name(p.name + ".lock"), 1.5)
    t = time.monotonic()
    budget.update_batch("a", measured_usd=1.0)  # ...progress waits for the holder
    assert time.monotonic() - t > 0.5
    h.wait()
    assert budget.load_ledger()["batches"][0]["measured_usd"] == 1.0


def test_reconcile_asks_modal_without_holding_the_lock(tmp_path, monkeypatch) -> None:
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    ended = datetime(2026, 10, 17, 10, tzinfo=UTC)
    for bid in ("a", "b"):
        budget.record_batch(
            {"batch_id": bid, "app_id": f"ap-{bid}", "started": ended.isoformat(),
             "ended": ended.isoformat(), "measured_usd": 1.0, "reserved_usd": 0.0}
        )  # fmt: skip
    free = []

    def billed(app_id, *_):
        # another process can take the lock while Modal is asked
        with open(p.with_name(p.name + ".lock"), "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            free.append(app_id)
            fcntl.flock(fh, fcntl.LOCK_UN)
        if app_id == "ap-b":
            time.sleep(5)  # a hung billing call
        return 2.0

    monkeypatch.setattr(budget, "BILLING_TIMEOUT_S", 0.3)
    budget.reconcile(now=ended + timedelta(hours=3), billed=billed)
    a, b = budget.load_ledger()["batches"]
    assert free == ["ap-a", "ap-b"]
    assert a["billing_final"] and a["actual_usd"] == 2.0
    # the hung refresh counts as failed: nothing settles from it
    assert not b.get("billing_final") and b.get("billing_refresh_failed")


def test_reconcile_never_overwrites_a_batch_settled_meanwhile(tmp_path, monkeypatch) -> None:
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    ended = datetime(2026, 10, 17, 10, tzinfo=UTC)
    budget.record_batch(
        {"batch_id": "a", "app_id": "ap-a", "started": ended.isoformat(),
         "ended": ended.isoformat(), "measured_usd": 1.0}
    )  # fmt: skip

    def billed(*_):  # another process settles it while this one asks Modal
        budget.update_batch("a", actual_usd=3.3, billing_final=True)
        return None

    budget.reconcile(now=ended + timedelta(hours=3), billed=billed)
    b = budget.load_ledger()["batches"][0]
    assert b["billing_final"] and b["actual_usd"] == 3.3
    assert not b.get("billing_refresh_failed")


def test_taking_the_lock_again_in_one_thread_fails_at_once(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path / "spend.json"))
    t = time.monotonic()
    with budget.locked(), pytest.raises(budget.BudgetError, match="already locked"):
        budget.load_ledger()
    assert time.monotonic() - t < 5
    budget.load_ledger()  # released after


def test_the_override_is_refused_outside_tests(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path / "spend.json"))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv(budget.TEST_FLAG, raising=False)
    with pytest.raises(budget.BudgetError, match="bypass"):
        _no_dispatch()


def test_export_refuses_a_test_ledger(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path / "spend.json"))
    before = budget.snapshot_path().read_bytes() if budget.snapshot_path().exists() else None
    with pytest.raises(budget.BudgetError, match="export"):
        budget.export_snapshot()
    after = budget.snapshot_path().read_bytes() if budget.snapshot_path().exists() else None
    assert before == after


def test_outside_a_git_checkout_there_is_no_ledger_to_guess(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("CALIPER_LAB_LEDGER", raising=False)
    monkeypatch.setattr(budget, "ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(budget.BudgetError, match="CALIPER_LAB_LEDGER"):
        _no_dispatch()


def test_a_delayed_refresh_never_rolls_back_a_newer_bill(tmp_path, monkeypatch) -> None:
    """Two reconciles at once: the one that asked Modal first lands last with a lower
    bill. The newer, higher bill stays, and the guard still counts it (Codex, PR #35)."""
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    ended = datetime(2026, 10, 17, 10, tzinfo=UTC)
    budget.record_batch(
        {"batch_id": "a", "app_id": "ap-a", "started": ended.isoformat(),
         "ended": ended.isoformat(), "measured_usd": 0.0, "reserved_usd": 0.0}
    )  # fmt: skip
    early, late = ended + timedelta(minutes=20), ended + timedelta(minutes=50)

    def slow(*_):  # while this refresh waits on Modal, a later one lands $10
        budget.reconcile(now=late, billed=lambda *a: 10.0)
        return 5.0

    budget.reconcile(now=early, billed=slow)
    b = budget.load_ledger()["batches"][0]
    assert b["actual_usd"] == 10.0 and b["billed_at"] == late.isoformat()
    # a later refresh with a lower bill so far doesn't lower it either
    budget.reconcile(now=ended + timedelta(minutes=70), billed=lambda *a: 4.0)
    assert budget.load_ledger()["batches"][0]["actual_usd"] == 10.0
    with pytest.raises(budget.BudgetError):
        budget.reserve({"batch_id": "z", "app_id": "ap-z", "started": T0}, budget.CAP_USD - 5.0)


def test_a_snapshot_with_a_bad_timestamp_imports_nothing(live, monkeypatch) -> None:
    main, wt = live
    monkeypatch.setattr(budget, "ROOT", main)
    budget.reserve({"batch_id": "a", "app_id": "ap-a", "started": T0}, 5.0)
    _snapshot(wt, [_settled("ok", 1.0), {**_settled("bad", 1.0), "updated": "garbage"}])
    with pytest.raises(budget.BudgetError, match="garbage"):
        _no_dispatch()
    with pytest.warns(RuntimeWarning, match="garbage"):
        budget.update_batch("a", measured_usd=1.0)  # progress goes on
    with pytest.warns(RuntimeWarning):
        budget.update_batch("a", measured_usd=2.0)  # and again, nothing was imported
    led = budget.read_ledger_file(budget.live_ledger_path(main))
    assert [b["batch_id"] for b in led["batches"]] == ["a"]
    assert led["batches"][0]["measured_usd"] == 2.0


def test_batches_sharing_an_app_share_its_bill(tmp_path, monkeypatch) -> None:
    """D634: the final exam runs every phase in one Modal app. Billed one by one, each
    batch was charged the app's whole bill since its own start (attempt 3's five phases on
    one app would have counted its $7.01 about three times). The app is billed once, the
    final bills of its other batches are taken off, the rest split by measured cost, and
    nothing is final while a batch of the app is still running."""
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    t = datetime(2026, 11, 6, 14, tzinfo=UTC)
    rows = [("export", 0, 1.0, 1), ("fit", 1, 0.0, 1), ("trust", 2, 3.0, 9), ("prep", 9, 1.0, None)]
    for bid, h0, measured, h1 in rows:
        budget.record_batch(
            {"batch_id": bid, "app_id": "ap-exam", "started": (t + timedelta(hours=h0)).isoformat(),
             "measured_usd": measured, "reserved_usd": 0.0,
             "updated": (t + timedelta(hours=h1 if h1 is not None else 11)).isoformat(),
             **({"ended": (t + timedelta(hours=h1)).isoformat()} if h1 is not None else {})}
        )  # fmt: skip
    budget.record_batch(
        {"batch_id": "other", "app_id": "ap-other", "started": t.isoformat(),
         "ended": t.isoformat(), "measured_usd": 1.0, "reserved_usd": 0.0}
    )  # fmt: skip
    asked = []

    def billed(app_id, started, ended):  # noqa: ARG001
        asked.append((app_id, started))
        return {"ap-exam": 10.0, "ap-other": 1.5}[app_id]

    # "prep" is still running (progress an hour ago): nothing of the app settles
    now = t + timedelta(hours=12)
    budget.reconcile(now=now, billed=billed)
    by = {b["batch_id"]: b for b in budget.load_ledger()["batches"]}
    assert ("ap-exam", t.isoformat()) in asked  # once, from the app's first batch
    assert sum(1 for a, _ in asked if a == "ap-exam") == 1
    assert not any(by[k].get("billing_final") for k in ("export", "fit", "trust", "prep"))
    # every unsettled batch, the running one too, counts its share: nothing is dropped
    assert by["export"]["actual_usd"] == pytest.approx(2.0)
    assert by["trust"]["actual_usd"] == pytest.approx(6.0)
    assert by["prep"]["actual_usd"] == pytest.approx(2.0)
    assert by["fit"]["actual_usd"] == 0.0
    assert budget.spent(budget.load_ledger()) >= 10.0 + 1.5
    assert by["other"]["billing_final"] and by["other"]["actual_usd"] == 1.5
    # "prep" ends; three hours later everything of the app settles at shares summing to the bill
    budget.update_batch("prep", ended=(t + timedelta(hours=13)).isoformat())
    later = t + timedelta(hours=16)
    budget.reconcile(now=later, billed=billed)
    by = {b["batch_id"]: b for b in budget.load_ledger()["batches"]}
    app = [by[k] for k in ("export", "fit", "trust", "prep")]
    assert all(b["billing_final"] and b["reserved_usd"] == 0.0 for b in app)
    assert sum(b["actual_usd"] for b in app) == pytest.approx(10.0)
    assert by["trust"]["actual_usd"] == pytest.approx(6.0)
    # a later batch of the same app is billed only what the settled ones weren't
    budget.record_batch(
        {"batch_id": "h2h", "app_id": "ap-exam", "started": later.isoformat(),
         "ended": later.isoformat(), "measured_usd": 0.5, "reserved_usd": 0.0}
    )  # fmt: skip
    budget.reconcile(now=later + timedelta(hours=3), billed=lambda *a: 10.75)
    assert budget.load_ledger()["batches"][-1]["actual_usd"] == pytest.approx(0.75)


def test_a_sibling_settled_while_modal_was_asked_isnt_counted_twice(tmp_path, monkeypatch):
    """Codex review (D634): the final bills of an app's batches are taken off under the lock
    that applies the split, not from the read before Modal was asked."""
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    t = datetime(2026, 11, 6, 14, tzinfo=UTC)
    for bid in ("a", "b"):
        budget.record_batch(
            {"batch_id": bid, "app_id": "ap-x", "started": t.isoformat(),
             "ended": t.isoformat(), "measured_usd": 1.0, "reserved_usd": 0.0}
        )  # fmt: skip

    def billed(app_id, *_):  # another process settles "a" meanwhile
        budget.update_batch("a", actual_usd=5.0, billing_final=True, reserved_usd=0.0)
        return 10.0

    budget.reconcile(now=t + timedelta(hours=3), billed=billed)
    by = {b["batch_id"]: b for b in budget.load_ledger()["batches"]}
    assert by["a"]["actual_usd"] == 5.0
    assert by["b"]["billing_final"] and by["b"]["actual_usd"] == pytest.approx(5.0)
    assert budget.spent(budget.load_ledger()) == pytest.approx(10.0)


def test_shares_of_an_unchanged_bill_still_sum_to_it_when_the_weights_move(tmp_path, monkeypatch):
    """Codex review round 2 (D634): each batch kept its largest share, so a $10 bill whose
    weights went from (1, 0) to (1, 1) was recorded as $15. Shares are now replaced from
    one remainder of the app's bill so far, which itself never falls."""
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    t = datetime(2026, 11, 6, 14, tzinfo=UTC)
    now = t + timedelta(hours=1)
    for bid, m, end in (("a", 1.0, now), ("b", 0.0, None)):  # "b" still running
        budget.record_batch(
            {"batch_id": bid, "app_id": "ap-x", "started": t.isoformat(),
             "updated": now.isoformat(), "measured_usd": m, "reserved_usd": 0.0,
             **({"ended": end.isoformat()} if end else {})}
        )  # fmt: skip

    def total():
        return sum(b["actual_usd"] for b in budget.load_ledger()["batches"])

    budget.reconcile(now=now, billed=lambda *a: 10.0)
    assert total() == pytest.approx(10.0)
    budget.update_batch("b", measured_usd=1.0)
    budget.reconcile(now=now + timedelta(minutes=10), billed=lambda *a: 10.0)
    by = {b["batch_id"]: b["actual_usd"] for b in budget.load_ledger()["batches"]}
    assert by == pytest.approx({"a": 5.0, "b": 5.0})
    budget.reconcile(now=now + timedelta(minutes=20), billed=lambda *a: 8.0)  # a lagging bill
    assert total() == pytest.approx(10.0)


def test_a_ledger_billed_before_the_high_water_mark_keeps_its_bill(tmp_path, monkeypatch):
    """Codex review round 3 (D634): a batch billed one by one before the app's high-water
    mark existed holds its last bill only in `actual_usd`; a lagging lower bill must not
    lower it."""
    p = tmp_path / "spend.json"
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(p))
    t = datetime(2026, 11, 6, 14, tzinfo=UTC)
    now = t + timedelta(hours=1)
    budget.record_batch(
        {"batch_id": "a", "app_id": "ap-x", "started": t.isoformat(), "ended": now.isoformat(),
         "updated": now.isoformat(), "measured_usd": 1.0, "reserved_usd": 0.0,
         "actual_usd": 10.0, "billed_at": now.isoformat()}
    )  # fmt: skip
    budget.reconcile(now=now + timedelta(minutes=10), billed=lambda *a: 8.0)
    (b,) = budget.load_ledger()["batches"]
    assert b["actual_usd"] == pytest.approx(10.0)
    assert b["app_bill_usd"] == pytest.approx(10.0)
