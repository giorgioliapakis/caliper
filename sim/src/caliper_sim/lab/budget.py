"""Modal spend for the atlas: the ledger, the cost model and the guard (D218).

The owner approved a hard cap of $50 of Modal compute for the first atlas
(brief 7.6), raised to $100 on 2026-10-22 (D280), shared by every lab batch.
Every Modal batch the lab runs is appended to the ledger with its measured
container time, the cost that time implies at Modal's list rates, and, once
Modal's hourly billing report has it, the billed cost of its app. Spent so far is
the sum over batches of the billed cost where known, else the estimate times the
measured overhead factor.

The live ledger is one file for the whole clone, in the git common dir
(`<git-common-dir>/caliper/spend.json`), so every worktree and every branch reads
and writes the same spend (D320). `bench/atlas/spend.json` is a published
snapshot of it, written by `caliper lab spend --export` and committed. Each time
the ledger is opened, the snapshot in every worktree of the clone is merged in by
batch id, so spend recorded on any branch is counted once and never lost. The
guard fails closed: a ledger it can't locate, lock or read stops the batch.

Before dispatching, `reserve()` projects the batch's cost from a cost model
fitted on measured records (seconds per world against its size) and, in one
locked read-modify-write of the ledger, refuses if spent so far plus the
projection would exceed the cap, or records the batch with that projection
reserved. A running batch persists its progress after every world (measured
cost, and what is still reserved: the worst case, a timeout, for each world in
flight plus the projection for those not yet dispatched), so a killed client
leaves its exposure counted. Each chunk is sized so that its worst case fits in
what is left under the cap, and is checked before it is dispatched.

Billing lags by an hour or more, so a billed figure is only taken as final two
hours after the batch ended (`BILLING_SETTLE`); until then a batch counts at the
larger of its estimate and its billed cost so far. `reconcile()` refreshes
unsettled batches and closes batches whose client died without ending them.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import subprocess
import threading
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from caliper_sim.lab.store import ROOT


class BudgetError(RuntimeError):
    pass


#: The published snapshot of the live ledger in a worktree (committed; D320).
SNAPSHOT_REL = Path("bench") / "atlas" / "spend.json"
#: How long to wait for another process holding the ledger lock before refusing.
LOCK_TIMEOUT_S = 120.0
#: How long a running batch waits to record its progress: longer, because giving up
#: would stop a batch whose reservation is already counted.
PROGRESS_LOCK_TIMEOUT_S = 900.0
#: How long one Modal billing refresh may take (it runs without the lock held).
BILLING_TIMEOUT_S = 60.0
#: The ledger override is for tests only: honoured under pytest, or with this set.
TEST_FLAG = "CALIPER_LAB_LEDGER_TEST"


def _git(root: Path, *args: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BudgetError(
            f"can't find the shared spend ledger: `git {' '.join(args)}` failed in {root} "
            f"({exc}). Run from a git checkout of Caliper, or set CALIPER_LAB_LEDGER."
        ) from exc
    return out.stdout


def snapshot_path(root: Path | None = None) -> Path:
    """This worktree's published snapshot, `bench/atlas/spend.json`."""
    return (root or ROOT) / SNAPSHOT_REL


def live_ledger_path(root: Path | None = None) -> Path:
    """The live ledger, shared by every worktree of the clone: in the git common dir,
    which git never tracks."""
    root = root or ROOT
    common = (root / _git(root, "rev-parse", "--git-common-dir").strip()).resolve()
    return common / "caliper" / "spend.json"


def worktree_snapshots(root: Path | None = None) -> list[Path]:
    """`bench/atlas/spend.json` in every worktree of the clone (this one first)."""
    root = root or ROOT
    paths = [snapshot_path(root)]
    for line in _git(root, "worktree", "list", "--porcelain").splitlines():
        if line.startswith("worktree "):
            p = Path(line[len("worktree ") :]) / SNAPSHOT_REL
            if p.resolve() not in {q.resolve() for q in paths}:
                paths.append(p)
    return paths


def _override() -> Path | None:
    """`CALIPER_LAB_LEDGER`, a test's own ledger. Outside tests it is refused: a private
    ledger would let a batch dodge the shared cap (D320)."""
    env = os.environ.get("CALIPER_LAB_LEDGER")
    if not env:
        return None
    if not (os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get(TEST_FLAG)):
        raise BudgetError(
            "CALIPER_LAB_LEDGER is set outside the tests; a private ledger would bypass the "
            "shared Modal cap. Unset it (the ledger is shared by every worktree, D320)."
        )
    return Path(env)


def ledger_path() -> Path:
    """The ledger: `CALIPER_LAB_LEDGER` (tests only), else the live ledger in the git
    common dir."""
    return _override() or live_ledger_path()


def _sources(path: Path | None) -> list[Path]:
    """Snapshots merged into the ledger when it's opened: every worktree's, for the live
    ledger; none for an explicit or test ledger."""
    if path is not None or _override() is not None:
        return []
    return worktree_snapshots()


#: The owner's hard cap for all lab Modal spend: $50, raised to $100 on 2026-10-22 (D280),
#: to $125 on 2026-10-31 (D467) and to $142 on 2026-11-09 for final-exam attempt 4 (D634,
#: owner's approval of 2026-11-09: "yep sounds good - go ahead!"), and to $242 on
#: 2026-11-13 for the autopilot's queue (D637, owner: "Happy to raise the cap on modal also").
CAP_USD = 242.0
#: What the owner asked to stay under, leaving headroom for a rerun after ms-core.
TARGET_USD = 40.0

#: Modal list prices (`modal billing rates`, 2026-10-17): CPU core-hour, memory GiB-hour.
CPU_CORE_HOUR = 0.0473
MEM_GIB_HOUR = 0.008
#: Resources each lab container asks for (modal_app.py).
CORES = 4.0
MEM_GIB = 4.0
#: Before a batch is billed, measured function time is scaled by this for container
#: start-up, image load and idle time; replaced by the billed/measured ratio once a
#: batch has been billed.
DEFAULT_OVERHEAD = 1.5
#: Modal's limit on one world unit (seconds); a world that hits it returns nothing.
FUNCTION_TIMEOUT_S = 3600
#: A billed figure is final this long after the batch ended (the report lags ~1 hour).
BILLING_SETTLE = timedelta(hours=2)
#: A batch with no `ended` whose last progress is older than this was abandoned (its
#: client died): every container it started has hit its timeout by then.
ABANDONED_AFTER = timedelta(seconds=FUNCTION_TIMEOUT_S) + timedelta(hours=1)


def usd_per_container_second() -> float:
    return (CORES * CPU_CORE_HOUR + MEM_GIB * MEM_GIB_HOUR) / 3600.0


def worst_case_usd_per_world(factor: float) -> float:
    """What one world can cost at most: the whole function timeout, with overhead."""
    return FUNCTION_TIMEOUT_S * usd_per_container_second() * factor


def _empty() -> dict[str, Any]:
    return {"cap_usd": CAP_USD, "target_usd": TARGET_USD, "batches": []}


_COST_FIELDS = ("measured_usd", "actual_usd", "reserved_usd", "projected_usd")
_TIME_FIELDS = ("updated", "billed_at", "billing_refresh_failed", "ended", "started")


def _conflict_sides(text: str) -> list[str] | None:
    """Both sides of a file with git conflict markers (`<<<<<<<`, `|||||||`, `=======`,
    `>>>>>>>`), or None if it has none. Two branches that each exported a snapshot
    conflict on it; reading both sides and merging them by batch id loses neither."""
    if "\n<<<<<<< " not in "\n" + text:
        return None
    ours, theirs, state = [], [], None
    for line in text.splitlines(keepends=True):
        if line.startswith("<<<<<<< "):
            state = "ours"
        elif line.startswith("||||||| ") and state == "ours":
            state = "base"
        elif line.rstrip("\n") == "=======" and state in ("ours", "base"):
            state = "theirs"
        elif line.startswith(">>>>>>> ") and state == "theirs":
            state = None
        elif state == "ours":
            ours.append(line)
        elif state == "theirs":
            theirs.append(line)
        elif state is None:
            ours.append(line)
            theirs.append(line)
    if state is not None:
        return []  # an unterminated conflict: unreadable
    return ["".join(ours), "".join(theirs)]


def _check(led: Any, path: Path, times: bool = False) -> dict[str, Any]:
    batches = led.get("batches") if isinstance(led, dict) else None
    if not isinstance(batches, list) or not all(
        isinstance(b, dict) and isinstance(b.get("batch_id"), str) for b in batches
    ):
        raise BudgetError(f"the spend ledger {path} has no list of batches with ids")
    for b in batches:
        for k in _COST_FIELDS:
            v = b.get(k)
            if v is not None and (
                isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v)
            ):
                raise BudgetError(f"the spend ledger {path}: batch {b['batch_id']} {k} is {v!r}")
        if times:  # a snapshot's timestamps order the merge, so check them before import
            for k in _TIME_FIELDS:
                if b.get(k):
                    _when(b, k)
    return led


def read_ledger_file(path: Path, times: bool = False) -> dict[str, Any] | None:
    """A ledger or snapshot file, checked; None if there is no file. Anything unreadable
    raises: a ledger that can't be read may hide spend, so the guard fails closed. A
    snapshot left with git conflict markers is read as the merge of both sides."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise BudgetError(f"can't read the spend ledger {path}: {exc}") from exc
    sides = _conflict_sides(text)
    try:
        if sides is None:
            return _check(json.loads(text), path, times)
        if not sides:
            raise json.JSONDecodeError("unterminated conflict markers", text, 0)
        out = _check(json.loads(sides[0]), path, times)
        merge(out, _check(json.loads(sides[1]), path, times))
        return out
    except json.JSONDecodeError as exc:
        raise BudgetError(
            f"the spend ledger {path} isn't valid JSON ({exc}); fix it before any Modal work"
        ) from exc


def _when(b: dict[str, Any], k: str) -> datetime:
    v = b[k]
    try:
        t = datetime.fromisoformat(v)
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"batch {b['batch_id']}: {k} {v!r} isn't an ISO timestamp") from exc
    if t.tzinfo is None:
        raise BudgetError(f"batch {b['batch_id']}: {k} {v!r} has no time zone")
    return t.astimezone(UTC)


def _progress(b: dict[str, Any]) -> datetime:
    """The latest moment a batch record was written."""
    return max(
        (_when(b, k) for k in _TIME_FIELDS if b.get(k)),
        default=datetime.min.replace(tzinfo=UTC),
    )


def newer(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Of two copies of one batch, the more advanced: a settled bill first, then the
    later write, then the larger cost (so a tie never under-counts)."""

    def rank(x: dict[str, Any]) -> tuple:
        return (bool(x.get("billing_final")), _progress(x), batch_cost(x, DEFAULT_OVERHEAD))

    return b if rank(b) > rank(a) else a


def merge(ledger: dict[str, Any], other: dict[str, Any]) -> int:
    """Merge another copy of the ledger into `ledger` by batch id, in place: a batch is
    counted once whichever copies hold it, and the more advanced copy wins. Returns how
    many batches were added or changed."""
    at = {b["batch_id"]: i for i, b in enumerate(ledger["batches"])}
    changed = 0
    for b in other["batches"]:
        i = at.get(b["batch_id"])
        if i is None:
            at[b["batch_id"]] = len(ledger["batches"])
            ledger["batches"].append(dict(b))
            changed += 1
        elif newer(ledger["batches"][i], b) is b and ledger["batches"][i] != b:
            ledger["batches"][i] = dict(b)
            changed += 1
    return changed


def load_ledger(path: Path | None = None) -> dict[str, Any]:
    """The ledger as it stands, read under its lock (with every worktree's snapshot
    merged in, for the live ledger)."""
    with locked(path) as led:
        return led


def save_ledger(ledger: dict[str, Any], path: Path | None = None) -> None:
    path = path or ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(ledger, indent=1) + "\n")
    tmp.replace(path)


_held = threading.local()


def _read_sources(led: dict[str, Any], sources: list[Path], strict: bool) -> None:
    for src in sources:
        try:
            snap = read_ledger_file(src, times=True)
            if snap is not None:
                # merge into a copy: a snapshot that fails part-way imports nothing
                trial = list(led["batches"])
                merge({"batches": trial}, snap)
                led["batches"] = trial
        except BudgetError as exc:
            if strict:
                raise
            # a batch already running keeps recording its progress (stopping it would
            # leave its reservation held); new work is still refused
            warnings.warn(f"skipping an unreadable snapshot: {exc}", RuntimeWarning, stacklevel=4)


@contextlib.contextmanager
def locked(path: Path | None = None, *, strict: bool = True, timeout: float | None = None):
    """The ledger, read and written under an exclusive lock, so two batches (from any
    worktree, any process), or a batch and `caliper lab spend`, never lose each other's
    updates. Fails closed: a ledger that can't be located, locked or read raises
    `BudgetError` and nothing is dispatched. `strict=False` (progress on a batch already
    running) skips an unreadable worktree snapshot with a warning instead; the live
    ledger itself must still be readable. Not re-entrant: taking it again in the same
    thread raises at once rather than waiting on itself."""
    sources = _sources(path)
    path = path or ledger_path()
    held = getattr(_held, "paths", None)
    if held is None:
        held = _held.paths = set()
    key = str(path.resolve())
    if key in held:
        raise BudgetError(f"the spend ledger {path} is already locked by this thread")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(path.with_name(path.name + ".lock"), "a")  # noqa: SIM115
    except OSError as exc:
        raise BudgetError(f"can't open the spend ledger's lock next to {path}: {exc}") from exc
    wait = LOCK_TIMEOUT_S if timeout is None else timeout
    with fh:
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise BudgetError(
                        f"the spend ledger {path} has been locked by another process for "
                        f"{wait:.0f} s; refusing to go on"
                    ) from None
                time.sleep(0.05)
            except OSError as exc:
                raise BudgetError(f"can't lock the spend ledger {path}: {exc}") from exc
        held.add(key)
        try:
            led = read_ledger_file(path) or _empty()
            _read_sources(led, sources, strict)
            led["cap_usd"] = CAP_USD
            yield led
            save_ledger(led, path)
        finally:
            held.discard(key)
            fcntl.flock(fh, fcntl.LOCK_UN)


def export_snapshot(dest: Path | None = None) -> dict[str, Any]:
    """Write the live ledger (with every worktree's snapshot merged in) to this
    worktree's `bench/atlas/spend.json`, the copy that is committed. Refused with a test
    ledger set, which would overwrite the real snapshot with a test's."""
    if dest is None and _override() is not None:
        raise BudgetError("refusing to export a test ledger over bench/atlas/spend.json")
    with locked() as led:
        out = {**led, "batches": sorted(led["batches"], key=lambda b: str(b.get("started")))}
        save_ledger(out, dest or snapshot_path())
    return out


def _finite(x: float, what: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"{what} is not a number: {x!r}") from exc
    if not math.isfinite(v) or v < 0:
        raise BudgetError(f"{what} must be a finite, non-negative amount, not {x!r}")
    return v


def check_cap(cap: float) -> float:
    """The cap a caller asked for: finite, and never above the owner's cap (`CAP_USD`)."""
    c = _finite(cap, "the cap")
    if c > CAP_USD:
        raise BudgetError(f"the cap ${c:.2f} is above the owner's ${CAP_USD:.0f} lab cap")
    return c


def overhead(ledger: dict[str, Any]) -> float:
    """Billed cost over measured-time cost, over batches that have been billed. A batch
    whose measured time misses work it was billed for (a killed client loses results it
    computed) is flagged `exclude_from_overhead` and left out."""
    billed = [
        b
        for b in ledger["batches"]
        if b.get("actual_usd")
        and b.get("billing_final")
        and b.get("measured_usd")
        and not b.get("exclude_from_overhead")
    ]
    if not billed:
        return DEFAULT_OVERHEAD
    return max(1.0, sum(b["actual_usd"] for b in billed) / sum(b["measured_usd"] for b in billed))


def batch_cost(b: dict[str, Any], factor: float) -> float:
    """Final billed cost once settled; until then the larger of the billed cost so far and
    the estimate (measured time x overhead, plus whatever is still reserved)."""
    actual = b.get("actual_usd")
    if actual is not None and b.get("billing_final"):
        return float(actual)
    est = float(b.get("measured_usd") or 0.0) * factor + float(b.get("reserved_usd") or 0.0)
    return max(est, float(actual or 0.0))


def spent(ledger: dict[str, Any]) -> float:
    f = overhead(ledger)
    return sum(batch_cost(b, f) for b in ledger["batches"])


# --- cost model -------------------------------------------------------------------


def size_of(world: dict[str, Any], draws_total: int, n_fits: float = 1.0) -> float:
    """What a world unit's time scales with: geo-weeks x channels x sampler iterations x
    core fits (the main fit plus the calibrated and count arms' refits, D252)."""
    g = max(int(world.get("n_geos") or 1), 1)
    w = max(int(world.get("history_weeks") or 1), 1)
    c = max(int(world.get("n_channels") or 1), 1)
    return g * w * c * draws_total * max(n_fits, 1.0) / 1000.0


def fits_run(record: dict[str, Any]) -> int:
    """Core fits a stored world unit ran (records from before D250 ran one)."""
    f = record.get("fits") or {}
    n = 1 + int(f.get("calibrated_refits") or 0)
    if (f.get("count") or {}).get("status") in ("ok", "too_slow"):
        n += 1
    from caliper_sim.lab import scenarios

    for sc in scenarios.SCENARIOS:
        info = ((record.get("scenarios") or {}).get(sc.name) or {}).get("info") or {}
        if info.get("status") == "ok":
            n += getattr(sc, "n_fits", 0)
    return n


def fits_planned(task, s) -> int:
    """Core fits a world unit will run at most, from its task and the settings."""
    from caliper_sim.lab.loop import extra_fits_allowed

    if s is None or not extra_fits_allowed(task, s):
        return 1
    from caliper_sim.lab import scenarios

    count = 0 if task.config().kpi_is_revenue else 1
    scen = sum(getattr(sc, "n_fits", 0) for sc in scenarios.SCENARIOS if sc.applies(task))
    return 1 + count + len(s.calibrated.programmes) + scen


@dataclass
class CostModel:
    """log(seconds) = a + b log(size), from measured records; a floor for the work every
    world does whatever its size (simulation, load, screen, experiments)."""

    a: float
    b: float
    resid_sd: float
    n: int

    def seconds(self, size: float) -> float:
        # mean of a log-normal: exp(mu + sd^2/2)
        return float(math.exp(self.a + self.b * math.log(max(size, 1e-6)) + self.resid_sd**2 / 2))

    @classmethod
    def fit(cls, records: list[dict[str, Any]], draws_total: int) -> CostModel:
        xs, ys = [], []
        for r in records:
            t = (r.get("timing") or {}).get("total")
            if t and r.get("world"):
                xs.append(math.log(size_of(r["world"], draws_total, fits_run(r))))
                ys.append(math.log(t))
        if len(xs) < 5:
            # no measurements yet: deliberately pessimistic (60 s for a typical world)
            return cls(a=math.log(60.0) - 0.8 * math.log(500.0), b=0.8, resid_sd=0.5, n=0)
        X = np.column_stack([np.ones(len(xs)), xs])
        coef, *_ = np.linalg.lstsq(X, np.array(ys), rcond=None)
        resid = np.array(ys) - X @ coef
        return cls(a=float(coef[0]), b=float(coef[1]), resid_sd=float(resid.std()), n=len(xs))


def world_size(task, draws_total: int, future_days: int, s=None) -> float:
    cfg = task.config()
    return size_of(
        {
            "n_geos": len(cfg.geos),
            "history_weeks": cfg.n_days // 7,
            "n_channels": len(cfg.channels),
        },
        draws_total,
        fits_planned(task, s),
    )


def project(
    tasks, model: CostModel, draws_total: int, future_days: int, factor: float, s=None
) -> dict[str, float]:
    secs = [model.seconds(world_size(t, draws_total, future_days, s)) for t in tasks]
    measured = sum(secs) * usd_per_container_second()
    return {
        "to_run": len(tasks),
        "container_seconds": float(sum(secs)),
        "measured_usd": measured,
        "projected_usd": measured * factor,
    }


def committed(ledger: dict[str, Any], exclude: str | None = None) -> float:
    """Spent plus reserved over every batch; `exclude`'s own reservation and measured
    cost are left out (the caller adds its own)."""
    f = overhead(ledger)
    return sum(batch_cost(b, f) for b in ledger["batches"] if b["batch_id"] != exclude)


def guard(
    projected_usd: float,
    ledger: dict[str, Any],
    cap: float = CAP_USD,
    exclude: str | None = None,
) -> dict[str, float]:
    """Refuse work that would take total atlas spend over the cap. The cap can't be
    raised past `CAP_USD` here, whatever the caller passes; `exclude` leaves one batch's own
    reservation out (when that batch re-checks itself)."""
    cap = check_cap(cap)
    projected_usd = _finite(projected_usd, "the projected cost")
    so_far = committed(ledger, exclude)
    total = so_far + projected_usd
    out = {"spent_usd": so_far, "projected_usd": projected_usd, "total_usd": total, "cap_usd": cap}
    if not total <= cap:
        raise BudgetError(
            f"refusing to dispatch: spent ${so_far:.2f} + projected ${projected_usd:.2f} = "
            f"${total:.2f} would exceed the ${cap:.2f} atlas cap. Run fewer worlds "
            "(--per-cell), cheaper settings, or ask the owner to raise the cap."
        )
    return out


def _limited(cap: float, limit, led: dict[str, Any]) -> float:
    """`cap`, lowered by `limit(ledger)` when given (e.g. a package's share of the cap),
    computed from the ledger read under the lock."""
    if limit is None:
        return cap
    return min(cap, _finite(limit(led), "the batch's limit"))


def reserve(
    entry: dict[str, Any],
    projected_usd: float,
    cap: float = CAP_USD,
    path: Path | None = None,
    limit=None,
) -> dict[str, float]:
    """Check the guard and record the batch with its projection reserved, atomically.
    `limit(ledger)`, if given, lowers the cap inside the same lock."""
    cap = check_cap(cap)
    with locked(path) as led:
        g = guard(projected_usd, led, _limited(cap, limit, led))
        led["batches"].append(
            {
                **entry,
                "projected_usd": round(projected_usd, 4),
                "reserved_usd": round(projected_usd, 4),
                "measured_usd": 0.0,
                "updated": datetime.now(UTC).isoformat(),
            }
        )
    return g


def reserve_chunk(
    batch_id: str,
    measured_usd: float,
    n_max: int,
    worst: float,
    rest_usd,
    cap: float = CAP_USD,
    path: Path | None = None,
    limit=None,
) -> tuple[int, float]:
    """Size the batch's next chunk and reserve it, in one locked read-modify-write.

    The chunk is the largest `n <= n_max` whose worst case (every world in it hitting
    the timeout) plus `rest_usd(n)` (the projection of the batch's worlds after it) fits
    under the cap with everything other batches have committed. The batch's
    reservation becomes that worst case plus the rest. Returns `(n, committed)`; `n`
    is 0 when not even one world fits, and nothing is reserved then. Two batches
    sizing chunks at once can't both take the same headroom. `limit(ledger)`, if given,
    lowers the cap from the same locked read (a share can't go stale between reads)."""
    cap = check_cap(cap)
    with locked(path) as led:
        cap = _limited(cap, limit, led)
        f = overhead(led)
        committed_usd = committed(led, exclude=batch_id) + _finite(measured_usd, "cost") * f
        n = n_max
        while n > 0:
            rest = _finite(rest_usd(n), "the projected cost")
            if committed_usd + n * worst + rest <= cap:
                break
            n -= 1
        if n > 0:
            for b in led["batches"]:
                if b["batch_id"] == batch_id:
                    b.update(
                        reserved_usd=round(n * worst + rest, 4),
                        updated=datetime.now(UTC).isoformat(),
                    )
    return n, committed_usd


def record_batch(entry: dict[str, Any], path: Path | None = None) -> None:
    with locked(path) as led:
        led["batches"].append(entry)


def update_batch(batch_id: str, path: Path | None = None, **fields: Any) -> None:
    """Progress (or the end) of a batch already reserved. It waits longer for the lock and
    skips an unreadable worktree snapshot, so a running batch isn't stopped by them.

    Also how a mistaken record is corrected: there is no deletion (a batch would come
    back from any snapshot that holds it); set its true figures here, e.g.
    `actual_usd=0, billing_final=True, note=...`. The fresh `updated` makes this copy
    win over every older one (D320)."""
    with locked(path, strict=False, timeout=PROGRESS_LOCK_TIMEOUT_S) as led:
        for b in led["batches"]:
            if b["batch_id"] == batch_id:
                b.update(fields, updated=datetime.now(UTC).isoformat())


def billed_usd(app_id: str, started: str, ended: str) -> float | None:
    """Modal's billed cost of an app, from the hourly billing report (lags ~1 hour)."""
    try:
        import modal

        t0 = datetime.fromisoformat(started).replace(minute=0, second=0, microsecond=0)
        t1 = datetime.fromisoformat(ended) + timedelta(hours=1)
        items = modal.Workspace.from_context().billing.report(start=t0, end=t1, resolution="h")
        total = sum(float(i.cost) for i in items if i.object_id == app_id)
    except Exception:  # noqa: BLE001 - billing is best effort
        return None
    return total or None


def reconcile(
    path: Path | None = None, now: datetime | None = None, billed=None
) -> list[dict[str, Any]]:
    """Refresh billed costs until they settle, and close abandoned batches.

    - A batch with no `ended` whose last progress is older than `ABANDONED_AFTER` was
      abandoned by a dead client. Worlds it had in flight may run on until their
      timeout, so its effective end is its last progress plus the timeout; it is
      marked `interrupted`, and its reservation stays counted until billing settles.
    - Every batch with an app id whose billing isn't final gets its billed cost so far.
      A refresh that fails changes nothing (the batch keeps counting at the larger of
      its estimate and its last bill). A successful refresh taken two hours or more
      after the batch's end is final, and releases the batch's reservation, since the
      bill now covers everything it ran.
    - Batches that share one app (the final exam runs every phase in one app) share its
      bill (D634: billed one by one, each batch was charged the app's whole bill since its
      own start). The app is billed once, from its first batch's start; under the lock
      that applies it, the bills already final for its batches are taken off and the rest
      is split among all its unsettled batches, a running one included, in proportion to
      their measured cost (equally if none has any), every share replaced from the one
      remainder of the app's bill so far (its high-water mark, `app_bill_usd`: a bill only
      grows), so the shares always sum to it. They are final only when every unsettled
      batch of the app ended `BILLING_SETTLE` ago. An app whose batches changed since it
      was billed (an earlier start, a later refresh) is left for the next run."""
    now = now or datetime.now(UTC)
    billed = billed or billed_usd
    # 1. under the lock: close abandoned batches, and list the apps to bill
    apps: dict[str, str] = {}
    with locked(path, strict=False) as led:
        for b in led["batches"]:
            if b.get("billing_final") or not b.get("app_id"):
                continue
            if not b.get("ended"):
                last = datetime.fromisoformat(b.get("updated") or b["started"])
                if now - last < ABANDONED_AFTER:
                    continue  # still running, or recently: its reservation counts
                # worlds in flight when the client died may run on until their timeout
                b["ended"] = (last + timedelta(seconds=FUNCTION_TIMEOUT_S)).isoformat()
                b["last_progress"] = last.isoformat()
                b["interrupted"] = True
            apps[b["app_id"]] = ""
        for app in apps:
            apps[app] = _app_start(led, app)
    # 2. without it: ask Modal, each refresh bounded, so no batch waits on billing
    bills = {app: _bounded(billed, app, start, now.isoformat()) for app, start in apps.items()}
    # 3. under it again: split each app's bill over its batches as they are now
    changed = []
    with locked(path, strict=False, timeout=PROGRESS_LOCK_TIMEOUT_S) as led:
        for app, bill in bills.items():
            mine = [b for b in led["batches"] if b.get("app_id") == app]
            open_ = [b for b in mine if not b.get("billing_final")]
            if not open_ or _app_start(led, app) != apps[app]:
                continue  # settled meanwhile, or a batch started earlier: stale
            if any(b.get("billed_at") and _when(b, "billed_at") > now.astimezone(UTC)
                   for b in mine):  # fmt: skip
                continue  # a later refresh (another process) already landed: this one is stale
            if bill is None:
                # a failed refresh says nothing about the bill: keep counting the larger
                # of the estimate (with what's reserved) and the last bill, unsettled
                for b in open_:
                    if b.get("ended"):
                        b["billing_refresh_failed"] = now.isoformat()
                        changed.append(b)
                continue
            final_usd = sum(float(b.get("actual_usd") or 0.0) for b in mine
                            if b.get("billing_final"))  # fmt: skip
            # the app's bill so far only grows: its high-water mark, kept on its batches.
            # A batch billed before D634 holds the app's whole bill since its own start (at
            # most the app's bill), so its `actual_usd` is a floor for the mark too.
            high = max([float(bill), *(float(b.get("app_bill_usd") or 0.0) for b in mine),
                        *(float(b.get("actual_usd") or 0.0) for b in mine
                          if b.get("billed_at") and "app_bill_usd" not in b)])  # fmt: skip
            rest = max(0.0, high - final_usd)
            w = [float(b.get("measured_usd") or 0.0) for b in open_]
            tot = sum(w)
            # final only from a successful refresh taken after billing settled, for every
            # unsettled batch of the app
            settled = all(
                b.get("ended") and now - datetime.fromisoformat(b["ended"]) >= BILLING_SETTLE
                for b in open_
            )
            # every share is replaced from the one remainder, so the shares always sum to
            # the app's bill however the weights move between refreshes
            for b, x in zip(open_, w, strict=True):
                b["actual_usd"] = round(rest * (x / tot if tot > 0 else 1.0 / len(open_)), 4)
                b["app_bill_usd"] = round(high, 4)
                b["billed_at"] = now.isoformat()
                b.pop("billing_refresh_failed", None)
                if settled:
                    b["billing_final"] = True
                    b["reserved_usd"] = 0.0
                changed.append(b)
    return changed


def _app_start(led: dict[str, Any], app: str) -> str:
    """When the app's first batch started (its bill is read from that hour)."""
    starts = [b["started"] for b in led["batches"] if b.get("app_id") == app]
    return min(starts, key=_iso)


def _iso(t: str) -> datetime:
    try:
        return datetime.fromisoformat(t)
    except (TypeError, ValueError):
        return datetime.max.replace(tzinfo=UTC)


def _bounded(fn, *args) -> float | None:
    """`fn(*args)` with at most `BILLING_TIMEOUT_S`; None (a failed refresh) past it."""
    out: list[float | None] = [None]

    def call() -> None:
        with contextlib.suppress(Exception):
            out[0] = fn(*args)

    t = threading.Thread(target=call, daemon=True)
    t.start()
    t.join(BILLING_TIMEOUT_S)
    return None if t.is_alive() else out[0]
