"""Content-addressed, resumable storage of world-unit records (D217).

A record's key is the SHA-256 of everything that determines it: the task
(business model, profile, variant, seed), the world's config hash, the lab
settings hash, the code versions (lab, Rust core, geo engine, world generator)
and the platform it ran on (floating point can differ between Linux and macOS).
Records live in `data/cache/lab/records/<key[:2]>/<key>.json`; a batch skips
every task whose key is already stored, so an interrupted run resumes where it
stopped and a finished one costs nothing to rerun.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path
from typing import Any

from caliper_sim.lab.grid import WorldTask
from caliper_sim.lab.settings import Settings

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DIR = ROOT / "data" / "cache" / "lab"


def store_dir() -> Path:
    return Path(os.environ.get("CALIPER_LAB_DIR", DEFAULT_DIR))


def platform_tag(target: str = "local") -> str:
    if target == "modal":
        return "Linux-x86_64"
    return f"{platform.system()}-{platform.machine()}"


def task_key(task: WorldTask, s: Settings, versions: dict[str, str], plat: str) -> str:
    body = {
        "business_model": task.business_model,
        "profile": task.profile,
        "variant": task.variant,
        "seed": task.seed,
        "world_hash": task.config().world_hash(),
        "settings_hash": s.settings_hash(),
        "versions": versions,
        "platform": plat,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class Store:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or store_dir()) / "records"

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def get(self, key: str) -> dict[str, Any] | None:
        p = self.path(key)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, key: str, record: dict[str, Any]) -> Path:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({**record, "key": key}, separators=(",", ":")))
        tmp.replace(p)
        return p

    def all(self):
        if not self.root.exists():
            return
        for p in sorted(self.root.glob("*/*.json")):
            yield json.loads(p.read_text())
