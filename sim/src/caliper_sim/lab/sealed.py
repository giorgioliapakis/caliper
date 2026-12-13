"""Seeds no study may touch: the sealed final exam's, and the registry of every used seed.

The final exam (docs/FINAL-EXAM.md, D600-D619) is a set of worlds frozen before the last
improvement work, so it can't be tuned to. Its seeds are public (they are in
`bench/final-exam/attempt-<n>/manifest.json`), so two things keep dev work off them:

- **The registry.** `used_seeds()` is every seed a committed bench manifest uses (its
  `worlds`, and the seeds it looked at and `skipped`) plus the sealed ones. A study that
  freezes a fresh set checks its seeds against it, as every bench `freeze` already does
  for `bench/**/*manifest*.json`.
- **The tripwire.** `guard(seed, family)` raises `SealedSeedError` when a sealed seed is
  about to be simulated, unless the exam itself is running (`UNSEAL_ENV` set to the seal's
  manifest hash). `caliper_sim.worlds.business.sample` (under every sampler) and the
  exam's independent generator call it,
  so a dev run that copies an exam seed stops before it sees the world.

The sealed list ships inside the package (`sealed_seeds.json`), so it reaches every image a
study runs in (Modal too), not only checkouts that have the bench directory. It is a
tripwire against mistakes, not a lock: anyone can set the variable. Unsealing outside the
exam runner is a breach of the pre-registration and must be reported (D605).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

SEALED_PATH = Path(__file__).with_name("sealed_seeds.json")
#: The variable the exam runner sets to the seal's manifest hash while it runs.
UNSEAL_ENV = "CALIPER_FINAL_EXAM_UNSEAL"


class SealedSeedError(RuntimeError):
    """A sealed final-exam seed was about to be simulated outside the exam."""


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> dict:  # noqa: ARG001 - mtime keys the cache
    body = json.loads(Path(path).read_text())
    return {
        "manifest_hash": body.get("manifest_hash"),
        "seeds": {(str(f), int(s)) for f, seeds in body.get("seeds", {}).items() for s in seeds},
    }


def sealed(path: Path = SEALED_PATH) -> dict:
    """{manifest_hash, seeds: {(family, seed)}}; empty when nothing is sealed."""
    if not path.exists():
        return {"manifest_hash": None, "seeds": set()}
    return _load(str(path), path.stat().st_mtime)


def is_sealed(seed: int, family: str = "caliper-sim", path: Path = SEALED_PATH) -> bool:
    return (family, int(seed)) in sealed(path)["seeds"]


def unsealed(path: Path = SEALED_PATH) -> bool:
    """True while the exam runner runs (the variable holds the seal's manifest hash)."""
    h = sealed(path)["manifest_hash"]
    return h is not None and os.environ.get(UNSEAL_ENV) == h


def guard(seed: int, family: str = "caliper-sim", path: Path = SEALED_PATH) -> None:
    """Refuse to build a sealed exam world outside the exam (D605)."""
    if is_sealed(seed, family, path) and not unsealed(path):
        raise SealedSeedError(
            f"seed {seed} ({family}) belongs to the sealed final exam (docs/FINAL-EXAM.md); "
            "dev work may not simulate it. Use dev seeds (the index) or a fresh salt."
        )


def _manifest_seeds(body: object, where: str, out: dict[int, str]) -> None:
    if not isinstance(body, dict):
        return
    for key in ("worlds", "skipped"):
        for w in body.get(key) or []:
            if isinstance(w, dict) and isinstance(w.get("seed"), int):
                out.setdefault(int(w["seed"]), where)


def bench_manifests(bench: Path) -> list[Path]:
    """Every `*manifest*.json` under `bench`, skipping a final-exam attempt's `work/`
    directory: it holds the exam's private copies of the repo, whose (untracked)
    manifests are duplicates of the real ones and would make every set overlap itself."""

    def in_exam_work(p: Path) -> bool:
        parts = p.relative_to(bench).parts
        return (
            len(parts) > 3
            and parts[0] == "final-exam"
            and parts[1].startswith("attempt-")
            and parts[2] == "work"
        )

    return [p for p in sorted(bench.glob("**/*manifest*.json")) if not in_exam_work(p)]


def used_seeds(root: Path | None = None) -> dict[int, str]:
    """Every seed a committed bench manifest uses or looked at, and the sealed exam's,
    with where it is used. Dev seeds are the index (< 2^31) and aren't listed."""
    from caliper_sim.lab.store import ROOT

    base = (root or ROOT) / "bench"
    out: dict[int, str] = {}
    for p in bench_manifests(base):
        try:
            body = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        _manifest_seeds(body, str(p.relative_to(base.parent)), out)
    for _family, s in sorted(sealed()["seeds"]):
        out.setdefault(s, "sealed final exam (caliper_sim/lab/sealed_seeds.json)")
    return out
