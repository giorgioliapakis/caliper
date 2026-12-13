"""Modal app for the scenario lab: world units on Linux CPUs (D219).

The Rust engine is the only engine here (no reference engines): the image
builds the `_caliper_engine` wheel from this checkout's `engine/` with maturin
once (cached by Modal until the Rust sources change), and the Python packages
`caliper` and `caliper_sim` are added from the checkout at run time, so Python
changes don't rebuild Rust. Ephemeral (`app.run()`), like the other apps.

Each call runs one world unit with 4 CPUs (the core's 4 chains in parallel)
and returns its record; the dispatcher (`caliper_sim.lab.runner`) stores it.
"""

from __future__ import annotations

from pathlib import Path

import modal

#: The checkout (only meaningful where the app is defined; in the container the
#: image layers below are already built).
ROOT = Path(__file__).resolve().parents[4] if modal.is_local() else Path("/")

app = modal.App("caliper-lab")

#: Third-party packages caliper and caliper_sim import, pinned as in uv.lock.
REQUIREMENTS = [
    "numpy==2.4.6",
    "pyarrow==26.0.0",
    "pandas==3.0.6",
    "pydantic==2.14.1",
    "duckdb==1.5.6",
    "pyyaml==6.0.3",
    "sqlalchemy==2.1.4",
    "alembic==1.20.0",
    "psycopg[binary]==3.3.6",
    "typer==0.27.3",
    "httpx==0.28.1",
    "obstore==0.12.0",
    "openpyxl==3.1.5",
    "fastapi==0.143.2",
    "uvicorn==0.54.0",
    "graphql-core==3.3.0",
    "python-multipart==0.0.32",
]

_IGNORE = ["**/target", "**/__pycache__", "**/*.pyc", "**/.pytest_cache"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "curl", "pkg-config")
    .run_commands(
        "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.98.1"
    )
    .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin", "CARGO_BUILD_JOBS": "8"})
    .uv_pip_install(*REQUIREMENTS, "maturin==1.15.0")
    .add_local_file(ROOT / "Cargo.toml", "/build/Cargo.toml", copy=True)
    .add_local_file(ROOT / "Cargo.lock", "/build/Cargo.lock", copy=True)
    .add_local_dir(ROOT / "engine", "/build/engine", copy=True, ignore=_IGNORE)
    .run_commands(
        "cd /build && maturin build --release -m engine/py/Cargo.toml -o /wheels -q",
        "pip install /wheels/*.whl",
        gpu=None,
    )
    .env({"PYTHONPATH": "/app", "OMP_NUM_THREADS": "1"})
    .add_local_dir(ROOT / "service" / "src" / "caliper", "/app/caliper", ignore=_IGNORE)
    .add_local_dir(ROOT / "sim" / "src" / "caliper_sim", "/app/caliper_sim", ignore=_IGNORE)
)


@app.function(
    image=image,
    cpu=4.0,
    memory=4096,
    timeout=3600,  # = budget.FUNCTION_TIMEOUT_S
    retries=0,
    max_containers=50,
)
def world_unit(task: dict, settings_json: str) -> dict:
    import time
    import traceback
    import warnings

    warnings.simplefilter("ignore")
    from caliper_sim.lab.grid import WorldTask
    from caliper_sim.lab.loop import run_world
    from caliper_sim.lab.settings import Settings

    t0 = time.perf_counter()
    try:
        rec = run_world(WorldTask.from_dict(task), Settings.model_validate_json(settings_json))
    except Exception:  # noqa: BLE001 - report, don't lose the batch
        return {
            "task": task,
            "failed": traceback.format_exc()[-2000:],
            "timing": {"total": time.perf_counter() - t0},
        }
    rec["timing"]["function"] = time.perf_counter() - t0
    return rec
