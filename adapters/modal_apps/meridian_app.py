"""Modal app: Meridian 2.1 (JAX) reference fits, CPU and T4 GPU variants.

Called by `caliper_adapters.meridian.MeridianEngine` (ephemeral `app.run()`), or
by hand:  modal run adapters/modal_apps/meridian_app.py::freeze

Wire: fit(spec_json, dataset_npz_bytes) -> result npz bytes (see caliper_adapters.wire).
Images are pinned by the lock files in adapters/modal_apps/requirements/.
"""

from __future__ import annotations

from pathlib import Path

import modal

MERIDIAN_VERSION = "2.1.0"
HERE = Path(__file__).parent
REQ = HERE / "requirements"

app = modal.App("caliper-meridian")


def _image(variant: str) -> modal.Image:
    lock = REQ / f"meridian-{variant}.txt"
    extra = "[and-cuda]" if variant == "gpu" else ""
    img = modal.Image.debian_slim(python_version="3.12")
    if lock.is_file():
        img = img.uv_pip_install(requirements=[str(lock)])
    else:  # first build, before the lock exists
        img = img.uv_pip_install(f"google-meridian{extra}=={MERIDIAN_VERSION}", "pydantic>=2.8")
    return img.env(
        {"MERIDIAN_BACKEND": "jax", "TF_CPP_MIN_LOG_LEVEL": "2"}
    ).add_local_python_source("caliper", "caliper_adapters")


cpu_image = _image("cpu")
gpu_image = _image("gpu")


def _fit(spec_json: str, dataset_npz: bytes) -> bytes:
    from caliper.contracts import ModelSpec
    from caliper_adapters.meridian.fit import fit_meridian
    from caliper_adapters.wire import dataset_from_npz, fit_to_npz

    spec = ModelSpec.model_validate_json(spec_json)
    out = fit_meridian(spec, dataset_from_npz(dataset_npz))
    return fit_to_npz(out)


def _freeze() -> str:
    from importlib.metadata import distributions

    # Only what the image installed; Modal's own runtime deps live under /__modal.
    pins = {
        d.metadata["Name"].lower().replace("_", "-"): d.version
        for d in distributions()
        if str(d.locate_file("")).startswith("/usr/local/")
    }
    return "\n".join(f"{n}=={v}" for n, v in sorted(pins.items()))


@app.function(image=cpu_image, cpu=8, memory=16384, timeout=3 * 3600)
def fit_cpu(spec_json: str, dataset_npz: bytes) -> bytes:
    return _fit(spec_json, dataset_npz)


@app.function(image=gpu_image, gpu="T4", cpu=4, memory=16384, timeout=3 * 3600)
def fit_gpu(spec_json: str, dataset_npz: bytes) -> bytes:
    return _fit(spec_json, dataset_npz)


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=600)
def freeze_cpu() -> str:
    return _freeze()


@app.function(image=gpu_image, cpu=1, memory=2048, timeout=600)
def freeze_gpu() -> str:
    return _freeze()


@app.local_entrypoint()
def freeze(variant: str = "cpu") -> None:
    """Write the resolved package list of an image to requirements/meridian-<variant>.txt."""
    text = (freeze_cpu if variant == "cpu" else freeze_gpu).remote()
    REQ.mkdir(exist_ok=True)
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith(("caliper", "-e "))]
    (REQ / f"meridian-{variant}.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} pins")
