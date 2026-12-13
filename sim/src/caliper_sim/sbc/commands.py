"""What `caliper sbc` runs. Each function returns `(data, warnings)`; errors raise
`SbcError` with a code and a hint, which the CLI turns into the envelope.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from caliper_sim.sbc import analysis, brand, designs, exact

#: Replicates one local run may fit (the build machine runs one worker; more go to Modal).
LOCAL_MAX_FITS = 100
#: Modal Linux containers against this Mac's measured fit time (a margin, not a guess
#: at a speed-up: the projection should overestimate). Measured: Modal ran 2-3x slower per
#: fit; saas/typical informative projected $0.40 at 1.5 and billed $1.23 (D336).
PLATFORM_MARGIN = 3.5
#: Replicates per Modal call.
EXACT_CHUNK = 20
#: Seconds to build a lab design in a container (export, validate, conform), measured
#: locally at about 19 s.
LAB_DESIGN_SECONDS = 40.0
#: Replicates measured locally before a Modal projection.
PILOT_REPS = 3


class SbcError(RuntimeError):
    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code, self.hint = code, hint


def parse_design(text: str) -> dict[str, Any]:
    """`synthetic`, `synthetic:GxTxM` (geos x weeks x channels), or
    `lab:<business model>/<profile>/<seed>[/<variant>]`."""
    if text == "synthetic":
        return {"kind": "synthetic"}
    if text.startswith("synthetic:"):
        try:
            g, t, m = (int(x) for x in text.split(":", 1)[1].split("x"))
        except ValueError:
            raise SbcError(
                "E_SBC_DESIGN",
                f"can't read {text!r}",
                hint="Use synthetic:GxTxM, e.g. synthetic:5x104x3.",
            ) from None
        knots = max(2, t // 13)
        return {"kind": "synthetic", "n_geos": g, "n_times": t, "n_channels": m, "knots": knots,
                "max_lag": 8 if t >= 52 else 3}  # fmt: skip
    if text.startswith("lab:"):
        parts = text.split(":", 1)[1].split("/")
        if len(parts) not in (3, 4) or not parts[2].isdigit():
            raise SbcError(
                "E_SBC_DESIGN",
                f"can't read {text!r}",
                hint="Use lab:<business model>/<profile>/<seed>[/<variant>], e.g. lab:dtc/typical/500.",
            )
        spec = {
            "kind": "lab",
            "business_model": parts[0],
            "profile": parts[1],
            "seed": int(parts[2]),
        }
        spec["variant"] = parts[3] if len(parts) == 4 else "sampled"
        return spec
    raise SbcError(
        "E_SBC_DESIGN",
        f"unknown design {text!r}",
        hint="Use synthetic, synthetic:GxTxM or lab:<business model>/<profile>/<seed>.",
    )


def _design(spec: dict[str, Any]) -> designs.Design:
    try:
        return designs.from_spec(spec)
    except Exception as exc:  # noqa: BLE001 - a refused or unknown world
        raise SbcError("E_SBC_DESIGN", f"can't build the design: {exc}"[:400]) from exc


def run_exact(
    design: str,
    prior_set: str,
    reps: int,
    seed: int,
    *,
    target: str = "local",
    chains: int = 4,
    warmup: int = 500,
    draws: int = 500,
    n_post: int = 99,
    share: float | None = None,
    note: str = "",
    log=print,
    backend=None,
) -> tuple[dict[str, Any], list[str]]:
    if prior_set not in designs.PRIOR_SETS:
        raise SbcError(
            "E_SBC_PRIORS", f"unknown prior set {prior_set!r}", hint=f"One of {designs.PRIOR_SETS}."
        )
    if reps < 1 or n_post < 9 or n_post > chains * draws:
        raise SbcError(
            "E_SBC_SETTINGS",
            "need at least one replicate, and 9 <= n_post <= chains x draws",
        )
    if target not in ("local", "modal"):
        raise SbcError("E_SBC_TARGET", f"unknown target {target!r}", hint="local or modal.")
    d = _design(parse_design(design))
    s = designs.settings(d, prior_set, chains=chains, warmup=warmup, draws=draws, n_post=n_post)
    name = exact.run_name(d.spec, prior_set, seed, s)
    run = exact.load(name) or exact.new_run(d, prior_set, seed, s)
    todo = exact.missing(run, reps)
    warnings: list[str] = []
    if target == "local":
        if len(todo) > LOCAL_MAX_FITS:
            raise SbcError(
                "E_SBC_LOCAL_LIMIT",
                f"{len(todo)} fits to run locally; this machine runs at most {LOCAL_MAX_FITS} at a time",
                hint="Run fewer replicates (--reps), or --target modal for a full run.",
            )
        run = exact.run_local(d, prior_set, reps, seed, s, log=log)
    else:
        run = _exact_modal(d, prior_set, reps, seed, s, run, share, note, log, backend)
    run["replicates"] = [r for r in run["replicates"] if r["index"] < reps]
    summ = analysis.summarise_exact(run)
    if summ.get("n_ok", 0) < reps:
        warnings.append(f"{reps - summ.get('n_ok', 0)} of {reps} replicates did not run or failed")
    return {"summary": summ, "cache": str(exact.path_for(name))}, warnings


def _exact_modal(d, prior_set, reps, seed, s, run, share, note, log, backend):
    from caliper_sim.sbc import remote

    # a measured pilot first, here (small), so the projection rests on measured fits
    have = [r for r in run["replicates"] if r["status"] == "ok"]
    if len(have) < PILOT_REPS:
        log(f"sbc: measuring a local pilot of {PILOT_REPS} replicates first")
        run = exact.run_local(d, prior_set, PILOT_REPS, seed, s, log=log)
        have = [r for r in run["replicates"] if r["status"] == "ok"]
    if not have:
        raise SbcError("E_SBC_PILOT", "every pilot replicate failed; not dispatching")
    sec = statistics.median(r["seconds"] for r in have) * PLATFORM_MARGIN
    build = LAB_DESIGN_SECONDS if d.spec["kind"] == "lab" else 2.0
    todo = exact.missing(run, reps)
    jobs = [
        {"design": d.spec, "settings": s, "seed": seed, "start": a, "count": c}
        for a, c in exact.chunks(todo, EXACT_CHUNK)
    ]
    if not jobs:
        return run
    proj = [j["count"] * sec + build for j in jobs]

    def store(res: dict) -> float:
        if res.get("failed"):
            log(f"  chunk {res['job']['start']} failed: {res['failed'][-300:]}")
        else:
            run["replicates"].extend(res["replicates"])
            exact.save(run)
        return float(res.get("seconds") or 0.0)

    try:
        out = remote.dispatch(
            "exact_chunk",
            jobs,
            proj,
            store,
            note=note or f"sbc exact {run['name']}",
            share=remote.SBC_SHARE_USD if share is None else share,
            log=log,
            backend=backend,
        )
    except remote.budget.BudgetError as exc:
        raise SbcError(
            "H_SBC_BUDGET", str(exc), hint="Fewer replicates, or ask the owner."
        ) from exc
    run.setdefault("batches", []).append(out)
    exact.save(run)
    return run


# --- brand-shaped ----------------------------------------------------------------


def brand_dir() -> Path:
    return exact.cache_dir() / "brand"


def _brand_path(task: dict[str, Any]) -> Path:
    h = hashlib.sha256(brand.key(task).encode()).hexdigest()[:16]
    return (
        brand_dir()
        / f"{task['business_model']}-{task['profile']}-{task['variant']}-{task['seed']}-{h}.json"
    )


def brand_records(tasks: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    if tasks is None:
        return [json.loads(p.read_text()) for p in sorted(brand_dir().glob("*.json"))]
    return [json.loads(_brand_path(t).read_text()) for t in tasks if _brand_path(t).exists()]


def _save_brand(rec: dict[str, Any]) -> None:
    p = _brand_path(rec["task"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, separators=(",", ":")))


def parse_cells(text: str) -> list[tuple[str, str, str]]:
    """`dtc/typical,saas/small/off_model,...` (variant defaults to sampled)."""
    out = []
    for c in text.split(","):
        parts = c.strip().split("/")
        if len(parts) not in (2, 3):
            raise SbcError(
                "E_SBC_CELLS",
                f"can't read cell {c!r}",
                hint="Use <business model>/<profile>[/<variant>].",
            )
        out.append((parts[0], parts[1], parts[2] if len(parts) == 3 else "sampled"))
    return out


def run_brand(
    cells: str,
    per_cell: int,
    *,
    target: str = "local",
    seed_base: int = brand.SEED_BASE,
    share: float | None = None,
    note: str = "",
    log=print,
    backend=None,
) -> tuple[dict[str, Any], list[str]]:
    tasks = brand.tasks(parse_cells(cells), per_cell, seed_base)
    todo = [t for t in tasks if not _brand_path(t).exists()]
    if target == "local":
        if len(todo) > LOCAL_MAX_FITS:
            raise SbcError(
                "E_SBC_LOCAL_LIMIT",
                f"{len(todo)} worlds to fit locally; at most {LOCAL_MAX_FITS}",
                hint="Fewer worlds (--per-cell), or --target modal.",
            )
        for t in todo:
            rec = brand.world(**t)
            _save_brand(rec)
            log(
                f"sbc brand: {t['business_model']}/{t['profile']} {t['seed']}: {rec['status']} in {rec['seconds']:.0f}s"
            )
    elif target == "modal":
        _brand_modal(todo, share, note, log, backend)
    else:
        raise SbcError("E_SBC_TARGET", f"unknown target {target!r}", hint="local or modal.")
    recs = brand_records(tasks)
    summ = analysis.summarise_brand(recs)
    warnings = []
    if summ["n_ok"] < len(tasks):
        warnings.append(f"{len(tasks) - summ['n_ok']} of {len(tasks)} worlds did not give a fit")
    return {"summary": summ, "cache": str(brand_dir())}, warnings


def _brand_modal(todo, share, note, log, backend):
    from caliper_sim.sbc import remote

    if not todo:
        return
    measured = [r["seconds"] for r in brand_records() if r.get("status") == "ok"]
    if not measured:
        raise SbcError(
            "E_SBC_PILOT",
            "no brand-shaped world has been measured yet",
            hint="Run a few locally first (--target local --per-cell 1), so the projection rests on measured fits.",
        )
    # per world: the slowest measured world of its profile, else the slowest overall. A
    # world measured on Modal counts as is; one measured here carries the platform margin.
    by_prof: dict[str, float] = {}
    worst_seen = 0.0
    for r in brand_records():
        if r.get("status") == "ok":
            p = r["task"]["profile"]
            on_modal = str(r.get("platform", "")).startswith("Linux")
            s = r["seconds"] * (1.0 if on_modal else PLATFORM_MARGIN)
            by_prof[p] = max(by_prof.get(p, 0.0), s)
            worst_seen = max(worst_seen, s)
    proj = [by_prof.get(t["profile"], worst_seen) for t in todo]

    def store(res: dict) -> float:
        _save_brand(res["record"])
        return float(res.get("seconds") or 0.0)

    try:
        remote.dispatch(
            "brand_world",
            [{"task": t} for t in todo],
            proj,
            store,
            note=note or f"sbc brand {len(todo)} worlds",
            share=remote.SBC_SHARE_USD if share is None else share,
            log=log,
            backend=backend,
        )
    except remote.budget.BudgetError as exc:
        raise SbcError("H_SBC_BUDGET", str(exc), hint="Fewer worlds, or ask the owner.") from exc


# --- self-check ------------------------------------------------------------------


def selfcheck(reps: int = 500, n_post: int = 99, seed: int = 1) -> tuple[dict[str, Any], list[str]]:
    """SBC on the conjugate normal model: exact posterior draws must pass, broken ones
    must be flagged with the right shape. Runs in a second."""
    import _caliper_engine as eng

    cases = [
        ("exact", {"kind": "exact"}, "calibrated"),
        ("too narrow (sd x 0.6)", {"kind": "scaled", "factor": 0.6}, "too_narrow"),
        ("too wide (sd x 1.8)", {"kind": "scaled", "factor": 1.8}, "too_wide"),
        ("shifted up 0.5 sd", {"kind": "shifted", "sds": 0.5}, "biased_high"),
        ("wrong prior mean (+1.5)", {"kind": "wrong_prior", "delta": 1.5}, "biased_high"),
    ]
    rows = []
    for label, post, want in cases:
        ranks = eng.sbc_conjugate(reps, n_post, json.dumps(post), seed)
        rep = json.loads(
            eng.sbc_analyze(json.dumps([{"name": "theta", "ranks": list(ranks)}]), n_post + 1, None)
        )
        q = rep["quantities"][0]
        rows.append(
            {
                "case": label,
                "expected": want,
                "verdict": q["verdict"],
                "ok": q["verdict"] == want,
                "p_adjusted": q["p_adjusted"],
                "coverage_90": next(
                    c["observed"] for c in q["coverage"] if abs(c["level"] - 0.9) < 1e-9
                ),
            }
        )
    bad = [
        f"{r['case']} gave {r['verdict']}, expected {r['expected']}" for r in rows if not r["ok"]
    ]
    if bad:
        raise SbcError(
            "E_SBC_SELFCHECK",
            "SBC's own check failed: " + "; ".join(bad),
            hint="The rank tests are broken; don't trust any SBC result until this passes.",
        )
    return {"cases": rows, "passed": True}, []
