"""Modal app: Robyn 3.12.1 (R) reference runs for the screening oracles.

Robyn is a reference engine, so it never runs locally (AGENTS.md). This app
installs R 4.6.1, Robyn 3.12.1 and its dependencies (glmnet, prophet,
lares...) as binaries from a dated Posit Package Manager snapshot, and
nevergrad 1.0.12 for reticulate. Each call runs `oracles/screen/robyn_ref.R`
on a JSON payload and returns its JSON output:

- `fixed`: Robyn's own pipeline at fixed hyperparameters (transforms, ridge,
  decomposition, objectives, lift calibration), observed with trace();
- `transforms`, `glmnet`: the transforms and glmnet on given inputs;
- `search`: a full `robyn_run` (Nevergrad) plus `robyn_outputs` (Pareto
  fronts, clusters), timed, for the statistical match and the benchmark.

Ephemeral (`app.run()`), called by `oracles/screen/generate_fixtures.py`,
`oracles/screen/search_reference.py` and `bench/screen/bench_screen.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
R_SCRIPT = HERE.parent.parent / "oracles" / "screen" / "robyn_ref.R"
# Posit Package Manager snapshot: Robyn 3.12.1, glmnet 5.1, prophet 1.1.7.
P3M = "https://p3m.dev/cran/__linux__/noble/2026-10-01"
NEVERGRAD = "1.0.12"

app = modal.App("caliper-robyn-reference")

image = (
    modal.Image.from_registry("rocker/r-ver:4.6.1", add_python="3.12")
    .apt_install("python3", "python3-venv", "python3-dev", "libcurl4-openssl-dev", "libssl-dev")
    .run_commands(
        "python3 -m venv /opt/ngenv",
        f"/opt/ngenv/bin/pip install --no-cache-dir nevergrad=={NEVERGRAD} numpy==2.3.4",
        f"""Rscript -e 'options(repos = c(CRAN = "{P3M}")); """
        """install.packages(c("Robyn", "jsonlite"), Ncpus = 4); """
        """stopifnot(packageVersion("Robyn") == "3.12.1")'""",
    )
    .env({"RETICULATE_PYTHON": "/opt/ngenv/bin/python", "OMP_NUM_THREADS": "1"})
    .add_local_file(str(R_SCRIPT), "/opt/caliper/robyn_ref.R")
)


def _run(payload: dict) -> dict:
    import subprocess
    import tempfile
    import time

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.json", Path(d) / "out.json"
        src.write_text(json.dumps(payload))
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["Rscript", "/opt/caliper/robyn_ref.R", str(src), str(dst)],
            capture_output=True,
            text=True,
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"robyn_ref.R failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-6000:]}")
        out = json.loads(dst.read_text())
    out["wall_seconds"] = wall
    return out


@app.function(image=image, cpu=2, memory=4096, timeout=1800)
def run_small(payload: dict) -> dict:
    """Fixed-hyperparameter, transform and glmnet tasks."""
    return _run(payload)


@app.function(image=image, cpu=8, memory=8192, timeout=7200)
def run_search(payload: dict) -> dict:
    """A full Robyn search on 8 CPUs (payload["cores"] workers)."""
    import os

    out = _run(payload)
    out["cpu_count"] = os.cpu_count()
    return out
