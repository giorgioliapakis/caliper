"""Modal app: GeoLift 2.7.5 and augsynth 0.2.0 (R) reference runs for the synthetic
control oracles (`oracles/test_geolift.py`, DECISIONS D430-D439).

GeoLift and augsynth are reference engines, so they never run locally (AGENTS.md).
This app installs R 4.6.1, GeoLift's and augsynth's CRAN dependencies as binaries
from a dated Posit Package Manager snapshot, quadprog (the exact solver of the
"exact" runs, D433), and GeoLift and augsynth themselves from GitHub at pinned
commits (augsynth isn't on CRAN; GeoLift's README installs both from GitHub). Each
call runs `oracles/geolift/geolift_ref.R` on a JSON payload and returns its JSON.

Ephemeral (`app.run()`), called by `oracles/geolift/generate_fixtures.py` through
the shared spend ledger (`oracles/geolift/reference.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
R_SCRIPT = HERE.parent.parent / "oracles" / "geolift" / "geolift_ref.R"
# Posit Package Manager snapshot (CRAN binaries for Ubuntu noble).
P3M = "https://p3m.dev/cran/__linux__/noble/2026-10-01"
GEOLIFT_SHA = "db34ea4299ff0e28515ebac502b78c076c93c905"  # GeoLift 2.7.5
AUGSYNTH_SHA = (
    "65c5a6f34f4e4a8b1011182fe12309ef022d992f"  # augsynth 0.2.0, master as of GeoLift 2.7.5 (D432)
)
CORES = 2.0
MEMORY_MIB = 4096
TIMEOUT_S = 1800

DEPS = [
    "remotes",
    "jsonlite",
    "quadprog",
    "osqp",
    "dplyr",
    "tidyr",
    "magrittr",
    "ggplot2",
    "MASS",
    "LiblineaR",
    "Formula",
    "Matrix",
    "rlang",
    "purrr",
    "FNN",
    "scales",
    "directlabels",
    "doParallel",
    "foreach",
    "gridExtra",
    "gsynth",
    "knitr",
    "lifecycle",
    "panelView",
    "progress",
    "stringr",
    "tibble",
    "MarketMatching",
]

app = modal.App("caliper-geolift-reference")

_r_deps = ", ".join(f'"{d}"' for d in DEPS)
image = (
    modal.Image.from_registry("rocker/r-ver:4.6.1", add_python="3.12")
    .apt_install("libcurl4-openssl-dev", "libssl-dev", "libxml2-dev", "git")
    .run_commands(
        f"""Rscript -e 'options(repos = c(CRAN = "{P3M}")); """
        f"""install.packages(c({_r_deps}), Ncpus = 4); """
        """if (!requireNamespace("MarketMatching", quietly = TRUE)) """
        """remotes::install_github("klarsen1/MarketMatching", upgrade = "never")'""",
        f"""Rscript -e 'options(repos = c(CRAN = "{P3M}")); """
        f"""remotes::install_github("ebenmichael/augsynth@{AUGSYNTH_SHA}", """
        """dependencies = FALSE, upgrade = "never"); """
        f"""remotes::install_github("facebookincubator/GeoLift@{GEOLIFT_SHA}", """
        """dependencies = FALSE, upgrade = "never"); """
        """stopifnot(packageVersion("GeoLift") == "2.7.5", """
        """packageVersion("augsynth") == "0.2.0")'""",
    )
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    .add_local_file(str(R_SCRIPT), "/opt/caliper/geolift_ref.R")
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
            ["Rscript", "/opt/caliper/geolift_ref.R", str(src), str(dst)],
            capture_output=True,
            text=True,
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"geolift_ref.R failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-6000:]}"
            )
        out = json.loads(dst.read_text())
    out["container_seconds"] = wall
    return out


@app.function(image=image, cpu=CORES, memory=MEMORY_MIB, timeout=TIMEOUT_S)
def run(payload: dict) -> dict:
    """One payload of tasks (GeoLift readouts, power, market selection, numerics)."""
    return _run(payload)
