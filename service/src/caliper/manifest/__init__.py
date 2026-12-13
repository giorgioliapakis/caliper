"""Build run manifests and hash results (brief section 6.10).

A manifest records exactly what produced a run: code version, lockfiles,
engine, spec, inputs, seeds and machine. `caliper replay` uses it to rerun
and compare result hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from caliper.contracts import (
    Actor,
    EngineInfo,
    Estimate,
    MachineInfo,
    ModelSpec,
    RunKind,
    RunManifest,
)

LOCKFILES = ("uv.lock", "Cargo.lock", "app/pnpm-lock.yaml")


def repo_root(start: Path | None = None) -> Path | None:
    here = (start or Path.cwd()).resolve()
    for d in [here, *here.parents]:
        if (d / ".git").exists():
            return d
    return None


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_state(root: Path | None = None) -> tuple[str | None, bool]:
    """Current commit SHA and whether the working tree has uncommitted changes."""
    root = root or repo_root()
    if root is None:
        return None, False
    sha = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    return sha, bool(status)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lockfile_hashes(root: Path | None = None) -> dict[str, str]:
    root = root or repo_root()
    if root is None:
        return {}
    return {
        name: sha256_bytes((root / name).read_bytes())
        for name in LOCKFILES
        if (root / name).is_file()
    }


def machine_info() -> MachineInfo:
    return MachineInfo(
        platform=f"{platform.system()}-{platform.machine()}",
        python=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        hostname_hash=sha256_bytes(socket.gethostname().encode())[:16],
    )


def new_run_id(kind: RunKind) -> str:
    return f"{kind.value}_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"


def build_manifest(
    kind: RunKind,
    engine: EngineInfo,
    started_by: Actor,
    *,
    spec: ModelSpec | None = None,
    params: dict[str, Any] | None = None,
    seeds: dict[str, int] | None = None,
    data_snapshot_id: str | None = None,
    parent_run_id: str | None = None,
    reason: str | None = None,
) -> RunManifest:
    sha, dirty = git_state()
    return RunManifest(
        run_id=new_run_id(kind),
        kind=kind,
        created_at=datetime.now(UTC),
        git_commit=sha,
        git_dirty=dirty,
        lockfile_hashes=lockfile_hashes(),
        engine=engine,
        spec=spec,
        spec_hash=spec.spec_hash() if spec else None,
        params=params or {},
        data_snapshot_id=data_snapshot_id,
        seeds=seeds or {},
        machine=machine_info(),
        started_by=started_by,
        parent_run_id=parent_run_id,
        reason=reason,
    )


def result_hash(estimates: list[Estimate], ndigits: int = 10) -> str:
    """Hash estimates after rounding, so replay compares numbers, not float noise."""
    rows = sorted(
        (
            e.metric,
            e.channel or "",
            e.geo or "",
            round(e.estimate, ndigits),
            round(e.ci_low, ndigits),
            round(e.ci_high, ndigits),
            e.ci_level,
        )
        for e in estimates
    )
    return sha256_bytes(json.dumps(rows, separators=(",", ":")).encode())


def runtime_python() -> str:
    return sys.version.split()[0]
