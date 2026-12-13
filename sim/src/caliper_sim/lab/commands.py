"""What `caliper lab ...` does (the CLI in caliper.cli.main wraps these in the envelope).

- `plan`: the grid and the projected cost of a set;
- `freeze`: write the eval manifest (worlds by seed and config hash, settings hash);
- `run`: run a set's worlds locally or on Modal, resumably, behind the budget guard;
- `atlas`: aggregate the eval set's records into `bench/atlas/`;
- `spend`: the ledger, with billed costs filled in from Modal's report.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from caliper_sim.lab import arms, budget, grid
from caliper_sim.lab.settings import DEFAULT, Settings
from caliper_sim.lab.store import ROOT, Store, platform_tag, task_key

ATLAS_DIR = ROOT / "bench" / "atlas"
MANIFEST = ATLAS_DIR / "eval_manifest.json"
MANIFEST_VERSION = "1"


class LabError(RuntimeError):
    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code, self.hint = code, hint


def parse_cells(spec: str | None) -> list[tuple[str, str, str]] | None:
    """`dtc/typical/sampled,saas/*/*` -> the matching world cells."""
    if not spec:
        return None
    out = []
    for part in spec.split(","):
        bits = (part.strip().split("/") + ["*", "*", "*"])[:3]
        for c in grid.world_cells():
            if all(b in ("*", v) for b, v in zip(bits, c, strict=True)):
                out.append(c)
    if not out:
        raise LabError(
            "E_LAB_CELLS",
            f"no world cell matches {spec!r}",
            "Use business_model/profile/variant with * wildcards, e.g. saas/*/sampled.",
        )
    return list(dict.fromkeys(out))


def _manifest_hash(m: dict) -> str:
    keys = ["manifest_version", "salt", "settings_hash", "worlds"]
    if "scenarios" in m:  # version 2 on (D255): the scenario programmes are frozen too
        keys.append("scenarios")
    if "retired_salts" in m:  # version 3 on (D259): the seed sets it must not reuse
        keys.append("retired_salts")
    body = {k: m[k] for k in keys}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def load_manifest(path: Path = MANIFEST) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _world_entry(t: grid.WorldTask) -> dict:
    return {
        "business_model": t.business_model,
        "profile": t.profile,
        "variant": t.variant,
        "index": t.index,
        "seed": t.seed,
        "world_hash": t.config().world_hash(),
    }


def _write_manifest(m: dict, path: Path) -> dict[str, Any]:
    m["manifest_hash"] = _manifest_hash(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=1) + "\n")
    return {
        "path": str(path),
        "manifest_version": m["manifest_version"],
        "worlds": len(m["worlds"]),
        "manifest_hash": m["manifest_hash"],
        "settings_hash": m["settings_hash"],
    }


def _retired_seeds(salts: list[str], per_cell: int) -> set[int]:
    """Every eval seed the retired salts drew (or would draw) for today's cells."""
    return {
        grid.seed_for("eval", c, i, salt)
        for salt in salts
        for c in grid.world_cells()
        for i in range(per_cell)
    }


def freeze(
    per_cell: int,
    s: Settings = DEFAULT,
    path: Path = MANIFEST,
    force: bool = False,
    reason: str = "",
    fresh: bool = False,
) -> dict[str, Any]:
    """Freeze the eval set. `force` replaces a frozen one with a new manifest version
    (needs a DECISIONS entry, `reason` says which). Without `fresh` the seeds come from
    the frozen salt, so every cell keeps its worlds; what changes is the settings
    (chosen on the dev set) and any cells added since (D255). `fresh`: a new
    evaluation set, drawn from `grid.EVAL_SALT`, which must be a salt never used before;
    its seeds are checked disjoint from every retired set's and from dev's (D259)."""
    from caliper_sim.lab import scenarios

    old = load_manifest(path)
    if old is not None and not force:
        raise LabError(
            "E_LAB_FROZEN",
            f"the eval set is already frozen ({old['manifest_hash'][:12]}, "
            f"{len(old['worlds'])} worlds)",
            "Freezing again replaces the evaluation set; that needs a new manifest version "
            "and a DECISIONS.md entry. Pass --force only for that, or --extend to add new "
            "cells or scenarios without changing anything frozen.",
        )
    if old is not None and not reason:
        raise LabError(
            "E_LAB_FREEZE_REASON",
            "re-freezing needs a reason (the DECISIONS entry that justifies it)",
            "Pass --reason 'D255: ...'.",
        )
    retired = list((old or {}).get("retired_salts", []))
    if fresh and old is not None:
        retired = [*retired, old["salt"]]
        if grid.EVAL_SALT in retired:
            raise LabError(
                "E_LAB_SALT_REUSED",
                f"the eval salt {grid.EVAL_SALT!r} drew an earlier set",
                "A fresh set needs a new salt: bump grid.EVAL_SALT.",
            )
    salt = grid.EVAL_SALT if (fresh or old is None) else old["salt"]
    worlds = [_world_entry(t) for t in grid.tasks("eval", per_cell, salt=salt)]
    if fresh:
        seen = _retired_seeds(retired, max(per_cell, (old or {}).get("per_cell", 0)))
        seen |= {w["seed"] for w in (old or {}).get("worlds", [])}
        clash = [w for w in worlds if w["seed"] in seen or w["seed"] < 2**31]
        if clash:
            raise LabError(
                "E_LAB_SEEDS_OVERLAP",
                f"{len(clash)} fresh eval seed(s) are in a retired set or in dev's range",
                "Choose another salt.",
            )
    m = {
        "manifest_version": str(int(old["manifest_version"]) + 1) if old else MANIFEST_VERSION,
        "created": datetime.now(UTC).isoformat(),
        "salt": salt,
        "per_cell": per_cell,
        "programmes": list(grid.PROGRAMME_IDS),
        "scenarios": scenarios.names(),
        "settings": json.loads(s.canonical_json()),
        "settings_hash": s.settings_hash(),
        "worlds": worlds,
        **({"retired_salts": retired} if retired else {}),
        "history": [
            *(old or {}).get("history", []),
            *(
                [
                    {
                        "manifest_version": old["manifest_version"],
                        "manifest_hash": old["manifest_hash"],
                        "settings_hash": old["settings_hash"],
                        "salt": old["salt"],
                        "n_worlds": len(old["worlds"]),
                        "replaced": datetime.now(UTC).isoformat(),
                        "reason": reason,
                        **({"fresh": True} if fresh else {}),
                    }
                ]
                if old
                else []
            ),
        ],
    }
    if old is not None and not fresh:
        # the same salt draws the same worlds: check it, so a re-freeze can't swap them
        before = {
            (w["business_model"], w["profile"], w["variant"], w["index"]): w for w in old["worlds"]
        }
        for w in m["worlds"]:
            k = (w["business_model"], w["profile"], w["variant"], w["index"])
            if k in before and before[k] != w:
                raise LabError(
                    "E_LAB_WORLD_CHANGED",
                    f"eval world {k} would change on re-freezing",
                    "The world sampler changed; that is a new evaluation set (--fresh), not a "
                    "re-freeze.",
                )
    return _write_manifest(m, path)


def extend(path: Path = MANIFEST, s: Settings = DEFAULT, reason: str = "") -> dict[str, Any]:
    """Add the world cells and scenario programmes that exist in the code but not in the
    frozen manifest (a new business model, a scale-up scenario), `per_cell` worlds each,
    without touching a frozen world or the settings (D255). A new manifest version."""
    from caliper_sim.lab import scenarios

    old = load_manifest(path)
    if old is None:
        raise LabError("E_LAB_NOT_FROZEN", "the eval set isn't frozen yet", "Run freeze first.")
    if _manifest_hash(old) != old["manifest_hash"]:
        raise LabError("E_LAB_MANIFEST", "the eval manifest doesn't match its own hash")
    if s.settings_hash() != old["settings_hash"]:
        raise LabError(
            "E_LAB_SETTINGS_CHANGED",
            "the lab settings differ from the frozen ones; --extend never changes settings",
            "Tune on --set dev; changing settings is a re-freeze (--force) with a DECISIONS entry.",
        )
    if not reason:
        raise LabError("E_LAB_FREEZE_REASON", "extending needs a reason", "Pass --reason.")
    have = {(w["business_model"], w["profile"], w["variant"]) for w in old["worlds"]}
    new_cells = [c for c in grid.world_cells() if c not in have]
    new_scen = [n for n in scenarios.names() if n not in old.get("scenarios", [])]
    if not new_cells and not new_scen:
        raise LabError(
            "E_LAB_NOTHING_TO_EXTEND",
            "every world cell and scenario in the code is already in the manifest",
        )
    added = (
        [_world_entry(t) for t in grid.tasks("eval", old["per_cell"], new_cells, salt=old["salt"])]
        if new_cells
        else []
    )
    m = {
        **{k: v for k, v in old.items() if k != "manifest_hash"},
        "manifest_version": str(int(old["manifest_version"]) + 1),
        "created": datetime.now(UTC).isoformat(),
        "programmes": list(grid.PROGRAMME_IDS),
        "scenarios": [*old.get("scenarios", []), *new_scen],
        "worlds": [*old["worlds"], *added],
        "history": [
            *old.get("history", []),
            {
                "manifest_version": old["manifest_version"],
                "manifest_hash": old["manifest_hash"],
                "settings_hash": old["settings_hash"],
                "replaced": datetime.now(UTC).isoformat(),
                "reason": reason,
                "added_cells": ["/".join(c) for c in new_cells],
                "added_scenarios": new_scen,
            },
        ],
    }
    if list(grid.PROGRAMME_IDS) != old["programmes"]:
        raise LabError(
            "E_LAB_PROGRAMMES_CHANGED",
            "the geo-test programmes differ from the frozen ones",
            "Programmes are part of what is evaluated; changing them is a re-freeze.",
        )
    out = _write_manifest(m, path)
    return {
        **out,
        "added_cells": m["history"][-1]["added_cells"],
        "added_scenarios": new_scen,
        "added_worlds": len(added),
    }


def eval_tasks(
    m: dict, cells: list | None = None, limit: int | None = None
) -> list[grid.WorldTask]:
    """The frozen eval worlds, checked against their recorded config hashes."""
    if _manifest_hash(m) != m["manifest_hash"]:
        raise LabError(
            "E_LAB_MANIFEST",
            "the eval manifest doesn't match its own hash",
            "It was edited by hand; restore it from git.",
        )
    from caliper_sim.lab import scenarios

    if "scenarios" in m and m["scenarios"] != scenarios.names():
        raise LabError(
            "E_LAB_SCENARIOS_CHANGED",
            f"the code's scenarios {scenarios.names()} differ from the frozen {m['scenarios']}",
            "Add a new scenario to the manifest with `caliper lab freeze --extend`.",
        )
    out = []
    for w in m["worlds"]:
        cell = (w["business_model"], w["profile"], w["variant"])
        if cells and cell not in cells:
            continue
        if limit is not None and w["index"] >= limit:
            continue
        t = grid.WorldTask("eval", *cell, seed=w["seed"], index=w["index"])
        out.append((t, w["world_hash"]))
    tasks = []
    for t, h in out:
        if t.config().world_hash() != h:
            raise LabError(
                "E_LAB_WORLD_CHANGED",
                f"eval world {t.cell}/{t.index} no longer matches its frozen config hash",
                "The world sampler changed. Rerunning the eval set on different worlds needs a "
                "new manifest version (and a DECISIONS.md entry).",
            )
        tasks.append(t)
    return tasks


def eval_settings(m: dict, current: Settings = DEFAULT) -> Settings:
    """The frozen settings; refuses if the code's settings were changed after freezing
    (tuning must happen on the dev set)."""
    frozen = Settings.model_validate(m["settings"])
    if frozen.settings_hash() != m["settings_hash"]:
        raise LabError("E_LAB_MANIFEST", "the manifest's settings don't match its settings hash")
    if current.settings_hash() != frozen.settings_hash():
        raise LabError(
            "E_LAB_SETTINGS_CHANGED",
            "the lab settings differ from the ones frozen with the eval set",
            "Tune on the dev set only. Changing the eval settings needs a new manifest "
            "version and a DECISIONS.md entry.",
        )
    return frozen


def resolve(
    set_: str,
    per_cell: int | None,
    cells: str | None,
    limit: int | None,
    overrides: dict | None = None,
) -> tuple[list[grid.WorldTask], Settings]:
    picked = parse_cells(cells)
    if set_ == "eval":
        m = load_manifest()
        if m is None:
            raise LabError(
                "E_LAB_NOT_FROZEN",
                "the eval set isn't frozen yet",
                "Run `caliper lab freeze --per-cell N` after tuning on the dev set.",
            )
        if overrides:
            raise LabError(
                "E_LAB_SETTINGS_CHANGED",
                "settings can't be overridden on the eval set",
                "Tune on --set dev.",
            )
        s = eval_settings(m)
        return eval_tasks(m, picked, limit), s
    s = DEFAULT
    if overrides:
        data = json.loads(DEFAULT.canonical_json())
        for k, v in overrides.items():
            if v is None:
                continue
            if k in ("warmup", "draws", "chains"):
                data["sampler"][k] = v
            else:
                data[k] = v
        s = Settings.model_validate(data)
    return grid.tasks("dev", per_cell or 1, picked), s


def plan(
    set_: str,
    per_cell: int | None,
    cells: str | None,
    limit: int | None,
    target: str = "modal",
    overrides: dict | None = None,
) -> dict[str, Any]:
    from caliper_sim.lab import runner

    tasks, s = resolve(set_, per_cell, cells, limit, overrides)
    est = runner.estimate(tasks, s, target)
    return {
        "set": set_,
        "world_cells": len({t.cell for t in tasks}),
        "programmes": len(grid.PROGRAMMES),
        "arms_run": list(arms.RUN),
        "arms_pending": arms.pending(),
        "settings_hash": s.settings_hash(),
        "estimate": est,
    }


def run(
    set_: str,
    per_cell: int | None,
    cells: str | None,
    limit: int | None,
    target: str,
    cap: float,
    note: str = "",
    overrides: dict | None = None,
) -> dict[str, Any]:
    from caliper_sim.lab import runner

    tasks, s = resolve(set_, per_cell, cells, limit, overrides)
    if target == "local" and len(tasks) > 40:
        raise LabError(
            "E_LAB_TOO_BIG_FOR_LOCAL",
            f"{len(tasks)} worlds is too many for this machine",
            "Local runs are for tiny batches; use --target modal.",
        )
    try:
        out = runner.run(tasks, s, target=target, cap=cap, note=note)
    except budget.BudgetError as exc:
        raise LabError(
            "E_LAB_BUDGET",
            str(exc),
            "See `caliper lab plan` for the projection and `caliper lab spend`.",
        ) from exc
    return {"set": set_, "settings_hash": s.settings_hash(), **out}


def records_for(set_: str, target: str = "modal") -> list[dict]:
    """The stored records of a set's tasks under its settings (eval: the frozen manifest)."""
    from caliper_sim.lab.loop import versions

    store = Store()
    if set_ == "eval":
        m = load_manifest()
        if m is None:
            raise LabError("E_LAB_NOT_FROZEN", "the eval set isn't frozen yet")
        tasks, s = eval_tasks(m), eval_settings(m)
    else:
        h = DEFAULT.settings_hash()
        return [
            r
            for r in store.all()
            if r.get("task", {}).get("set") == "dev" and r.get("settings_hash") == h
        ]
    v, plat = versions(), platform_tag(target)
    out = []
    for t in tasks:
        r = store.get(task_key(t, s, v, plat))
        if r is not None:
            out.append(r)
    if out:
        return out
    # Nothing under the installed code's versions (the core was upgraded since the run):
    # the eval records of the newest code version that has any, never a mix of versions.
    want = {(t.business_model, t.profile, t.variant, t.seed) for t in tasks}
    by_version: dict[str, list[dict]] = {}
    failures: list[dict] = []
    for r in store.all():
        t = r.get("task") or {}
        if (
            t.get("set") == "eval"
            and r.get("settings_hash") == s.settings_hash()
            and (r.get("runtime") or {}).get("platform", plat) == plat
            and (t["business_model"], t["profile"], t["variant"], t["seed"]) in want
        ):
            if r.get("versions"):
                by_version.setdefault(json.dumps(r["versions"], sort_keys=True), []).append(r)
            else:
                failures.append(r)  # failed calls carry no versions
    if not by_version:
        return failures
    best = max(by_version.values(), key=len)
    done = {json.dumps(r["task"], sort_keys=True) for r in best}
    return best + [r for r in failures if json.dumps(r["task"], sort_keys=True) not in done]


def upgrade_records(recs: list[dict], s: Settings | None = None) -> list[dict]:
    """Rescore records made before a truth or scoring fix (`rescore.upgrade`, no fits),
    writing each upgraded record back to the store so it's done once."""
    from caliper_sim.lab import rescore

    m = load_manifest()
    s = s or (eval_settings(m) if m else DEFAULT)
    store = Store()
    out = []
    for r in recs:
        u = rescore.upgrade(r, s)
        if u is not r and r.get("key"):
            store.put(r["key"], u)
        out.append(u)
    return out


def spend(reconcile: bool = True, export: bool = False) -> dict[str, Any]:
    """The shared ledger (D320); `export` also writes it to this worktree's
    `bench/atlas/spend.json`, the snapshot that gets committed."""
    try:
        if reconcile:
            budget.reconcile()
        led = budget.export_snapshot() if export else budget.load_ledger()
        where = str(budget.ledger_path())
    except budget.BudgetError as exc:
        raise LabError(
            "E_LAB_LEDGER", str(exc), "Fix or unlock the ledger; nothing is dispatched until then."
        ) from exc
    return {
        "ledger": where,
        "exported_to": str(budget.snapshot_path()) if export else None,
        "cap_usd": budget.CAP_USD,
        "target_usd": budget.TARGET_USD,
        "spent_usd": round(budget.spent(led), 4),
        "overhead_factor": round(budget.overhead(led), 3),
        "batches": led["batches"],
    }


def scale_up(
    world: str, profile: str, seeds: str, target: float, out: Path | None = None
) -> dict[str, Any]:
    """`caliper lab scenario scale-up`: the scale-up scenario on dev worlds (D236)."""
    from caliper_sim.lab import scaleup
    from caliper_sim.worlds.business import BUSINESS_MODELS, PROFILES

    if world not in BUSINESS_MODELS:
        raise LabError("E_LAB_BAD_WORLD", f"unknown business model {world!r}",
                       f"Choose from {', '.join(sorted(BUSINESS_MODELS))}.")  # fmt: skip
    if profile not in PROFILES:
        raise LabError("E_LAB_BAD_WORLD", f"unknown profile {profile!r}",
                       f"Choose from {', '.join(sorted(PROFILES))}.")  # fmt: skip
    try:
        picked: list[int] = []
        for part in seeds.split(","):
            a, _, b = part.strip().partition("-")
            picked += list(range(int(a), int(b) + 1)) if b else [int(a)]
    except ValueError:
        raise LabError(
            "E_LAB_BAD_SEEDS", f"can't read seeds {seeds!r}", "Use e.g. 0-7 or 0,3,5."
        ) from None
    if not picked or min(picked) < 0:
        raise LabError("E_LAB_BAD_SEEDS", f"no seeds in {seeds!r}", "Use e.g. 0-7 or 0,3,5.")
    if not target > 0:
        raise LabError("E_LAB_BAD_TARGET", "the target must be positive", None)
    res = scaleup.run(world, profile, picked, target)
    if out is not None:
        Path(out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
        res["written"] = str(out)
    return res
