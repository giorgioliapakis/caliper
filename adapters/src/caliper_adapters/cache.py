"""Local cache of reference fits, so nothing is ever recomputed (brief section 12).

Layout: data/cache/reference_fits/<engine>/<engine_version>/<key>.npz where
key = sha256(spec_hash + dataset_hash + seed + compute variant + adapter version).
The spec already contains the seed; it is added explicitly so the key reads as
"world, model, seed". The compute variant (cpu/gpu) is part of the key because
the same seed gives different draws on different hardware. The adapter version
is part of the key so a change to how an adapter maps or summarises a model
invalidates old entries.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from caliper.contracts import ModelSpec
from caliper.manifest import repo_root

#: Bump when adapter mapping or summaries change in a way that alters results.
ADAPTER_VERSION = "1"
NO_CACHE_ENV = "CALIPER_NO_CACHE"


def cache_root() -> Path:
    if p := os.environ.get("CALIPER_CACHE_DIR"):
        return Path(p)
    root = repo_root() or Path.cwd()
    return root / "data" / "cache"


def cache_key(spec: ModelSpec, data_hash: str, variant: str = "cpu") -> str:
    parts = [spec.spec_hash(), data_hash, str(spec.sampler.seed), variant, ADAPTER_VERSION]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def fit_path(engine: str, engine_version: str, key: str) -> Path:
    return cache_root() / "reference_fits" / engine / engine_version / f"{key}.npz"


def cache_disabled() -> bool:
    return os.environ.get(NO_CACHE_ENV, "") not in ("", "0", "false")


def contains(engine: str, engine_version: str, key: str) -> bool:
    return not cache_disabled() and fit_path(engine, engine_version, key).is_file()


def read(engine: str, engine_version: str, key: str) -> bytes | None:
    path = fit_path(engine, engine_version, key)
    return path.read_bytes() if path.is_file() else None


def get(engine: str, engine_version: str, key: str) -> bytes | None:
    """The cached entry, unless CALIPER_NO_CACHE is set."""
    return None if cache_disabled() else read(engine, engine_version, key)


def put(engine: str, engine_version: str, key: str, blob: bytes, *, replace: bool = True) -> Path:
    """Write an entry. With replace=False an existing entry is kept (a refit never overwrites)."""
    path = fit_path(engine, engine_version, key)
    if not replace and path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return path
