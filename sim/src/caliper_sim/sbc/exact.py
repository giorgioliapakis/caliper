"""Exact SBC runs: the model's own prior and likelihood, on a fixed design.

A run is (design spec, prior set, SbcSettings, seed). Replicate i is a pure function
of those and i (`caliper_sbc::mmm::replicate`), so a run can be split into chunks that
run anywhere (locally, or in Modal containers) and be resumed. Full replicate records
are kept under `data/cache/sbc/` (not committed); `analysis.summarise` turns a run
into the compact summary committed under `bench/sbc/results/`.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from caliper_sim.sbc import designs

#: The checkout (in a Modal container the package sits higher up; nothing there uses it).
_P = Path(__file__).resolve().parents
ROOT = _P[4] if len(_P) > 4 else _P[-1]


def cache_dir() -> Path:
    return Path(os.environ.get("CALIPER_SBC_DIR", ROOT / "data" / "cache" / "sbc"))


def run_name(spec: dict[str, Any], prior_set: str, seed: int, settings: dict[str, Any]) -> str:
    """A run's name: what it ran on, its prior set and seed, plus a short hash of the
    settings, so changed settings never mix with stored replicates."""
    import hashlib

    if spec["kind"] == "synthetic":
        where = f"synthetic-{spec['n_geos']}x{spec['n_times']}x{spec['n_channels']}"
    else:
        where = f"{spec['business_model']}-{spec['profile']}-{spec['variant']}-{spec['seed']}"
    body = json.dumps({"spec": spec, "settings": settings}, sort_keys=True)
    h = hashlib.sha256(body.encode()).hexdigest()[:8]
    return f"exact-{where}-{prior_set}-s{seed}-{h}"


def _engine():
    import _caliper_engine

    return _caliper_engine


def new_run(
    design: designs.Design, prior_set: str, seed: int, settings: dict[str, Any]
) -> dict[str, Any]:
    eng = _engine()
    names = eng.sbc_names(json.dumps(settings), **_args(design))
    return {
        "kind": "exact",
        "name": run_name(design.spec, prior_set, seed, settings),
        "design": design.spec,
        "design_label": design.label,
        "channels": design.channels,
        "design_meta": design.meta,
        "prior_set": prior_set,
        "settings": settings,
        "seed": seed,
        "names": list(names),
        "sbc_version": eng.sbc_version,
        "replicates": [],
    }


def _args(design: designs.Design) -> dict[str, Any]:
    keep = ("kpi", "population", "media", "spend", "controls", "revenue_per_kpi", "kpi_observed")
    return {k: design.arrays.get(k) for k in keep if design.arrays.get(k) is not None}


def replicates(
    design: designs.Design, settings: dict[str, Any], seed: int, start: int, count: int
) -> list[dict[str, Any]]:
    """Run replicates `start..start+count` here, tagged with the platform they ran on."""
    eng = _engine()
    out = json.loads(eng.sbc_run(json.dumps(settings), seed, start, count, **_args(design)))
    plat = f"{platform.system()}-{platform.machine()}"
    for r in out:
        r["platform"] = plat
    return out


def path_for(name: str) -> Path:
    return cache_dir() / f"{name}.json"


def load(name: str) -> dict[str, Any] | None:
    p = path_for(name)
    return json.loads(p.read_text()) if p.exists() else None


def save(run: dict[str, Any]) -> Path:
    p = path_for(run["name"])
    p.parent.mkdir(parents=True, exist_ok=True)
    run["replicates"].sort(key=lambda r: r["index"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(run, separators=(",", ":")))
    tmp.replace(p)
    return p


def missing(run: dict[str, Any], n: int) -> list[int]:
    have = {r["index"] for r in run["replicates"]}
    return [i for i in range(n) if i not in have]


def chunks(indices: list[int], size: int) -> list[tuple[int, int]]:
    """Contiguous (start, count) runs of `indices`, at most `size` long."""
    out: list[tuple[int, int]] = []
    for i in sorted(indices):
        if out and out[-1][0] + out[-1][1] == i and out[-1][1] < size:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((i, 1))
    return out


def run_local(
    design: designs.Design,
    prior_set: str,
    n: int,
    seed: int,
    settings: dict[str, Any],
    log=print,
    chunk: int = 10,
) -> dict[str, Any]:
    """Run (or resume) `n` replicates in this process, saving after every chunk."""
    run = load(run_name(design.spec, prior_set, seed, settings)) or new_run(
        design, prior_set, seed, settings
    )
    todo = missing(run, n)
    for start, count in chunks(todo, chunk):
        t0 = time.perf_counter()
        run["replicates"].extend(replicates(design, settings, seed, start, count))
        save(run)
        log(f"sbc: replicates {start}-{start + count - 1} in {time.perf_counter() - t0:.1f}s")
    run["replicates"] = [r for r in run["replicates"] if r["index"] < n]
    return run
