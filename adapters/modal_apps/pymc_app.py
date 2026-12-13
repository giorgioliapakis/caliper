"""Modal app: PyMC-Marketing reference fits (multidimensional MMM, nutpie sampler), CPU.

Called by `caliper_adapters.pymc.PymcMarketingEngine` (ephemeral `app.run()`), or
by hand:  modal run adapters/modal_apps/pymc_app.py::freeze

Wire: fit(spec_json, dataset_npz_bytes) -> result npz bytes (see caliper_adapters.wire).
The image is pinned by adapters/modal_apps/requirements/pymc-cpu.txt.
nutpie samples on CPU, so there is no GPU variant.
"""

from __future__ import annotations

from pathlib import Path

import modal

PYMC_MARKETING_VERSION = "1.2.0"
NUTPIE_VERSION = "0.16.11"
HERE = Path(__file__).parent
REQ = HERE / "requirements"

app = modal.App("caliper-pymc-marketing")


def _image() -> modal.Image:
    lock = REQ / "pymc-cpu.txt"
    img = modal.Image.debian_slim(python_version="3.12").apt_install("g++")
    if lock.is_file():
        img = img.uv_pip_install(requirements=[str(lock)])
    else:  # first build, before the lock exists
        img = img.uv_pip_install(
            f"pymc-marketing=={PYMC_MARKETING_VERSION}", f"nutpie=={NUTPIE_VERSION}", "numba"
        )
    return img.env({"PYTENSOR_FLAGS": "base_compiledir=/tmp/pytensor"}).add_local_python_source(
        "caliper", "caliper_adapters"
    )


image = _image()


def _fit(spec_json: str, dataset_npz: bytes) -> bytes:
    from caliper.contracts import ModelSpec
    from caliper_adapters.pymc.fit import fit_pymc
    from caliper_adapters.wire import dataset_from_npz, fit_to_npz

    spec = ModelSpec.model_validate_json(spec_json)
    return fit_to_npz(fit_pymc(spec, dataset_from_npz(dataset_npz)))


@app.function(image=image, cpu=8, memory=16384, timeout=3 * 3600)
def fit_cpu(spec_json: str, dataset_npz: bytes) -> bytes:
    return _fit(spec_json, dataset_npz)


@app.function(image=image, cpu=1, memory=2048, timeout=600)
def freeze_cpu() -> str:
    from importlib.metadata import distributions

    # Only what the image installed; Modal's own runtime deps live under /__modal.
    pins = {
        d.metadata["Name"].lower().replace("_", "-"): d.version
        for d in distributions()
        if str(d.locate_file("")).startswith("/usr/local/")
    }
    return "\n".join(f"{n}=={v}" for n, v in sorted(pins.items()))


@app.local_entrypoint()
def freeze() -> None:
    """Write the resolved package list of the image to requirements/pymc-cpu.txt."""
    text = freeze_cpu.remote()
    REQ.mkdir(exist_ok=True)
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("caliper")]
    (REQ / "pymc-cpu.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} pins")
