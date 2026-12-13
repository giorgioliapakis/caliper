"""Modal app for SBC (D336): exact-SBC replicate chunks and brand-shaped worlds on
Linux CPUs, with the Rust engine only (no reference engines).

The image is the scenario lab's (`caliper_sim.lab.modal_app.image`: the `_caliper_engine`
wheel built from this checkout's `engine/`, plus `caliper` and `caliper_sim`), so a
replicate here computes what it computes locally. A separate app, so its billing is
its own. Driven by `caliper_sim.sbc.remote`; never called by hand.
"""

from __future__ import annotations

import modal

from caliper_sim.lab.modal_app import image

app = modal.App("caliper-sbc")

#: Resources per call: the core's 4 chains in parallel, as in the lab.
CPU = 4.0
MEMORY_MIB = 4096
#: Modal's hour; `remote.TIMEOUT_S` charges a call that returns nothing at this.
TIMEOUT_S = 3600


@app.function(
    image=image, cpu=CPU, memory=MEMORY_MIB, timeout=TIMEOUT_S, retries=0, max_containers=40
)
def exact_chunk(job: dict) -> dict:
    """Replicates `job["start"]..+job["count"]` of an exact SBC run."""
    import time
    import traceback

    t0 = time.perf_counter()
    try:
        from caliper_sim.sbc import designs, exact

        d = designs.from_spec(job["design"])
        reps = exact.replicates(d, job["settings"], job["seed"], job["start"], job["count"])
        return {"job": job, "replicates": reps, "seconds": time.perf_counter() - t0}
    except Exception:  # noqa: BLE001 - reported, the batch goes on
        return {
            "job": job,
            "failed": traceback.format_exc()[-2000:],
            "seconds": time.perf_counter() - t0,
        }


@app.function(
    image=image, cpu=CPU, memory=MEMORY_MIB, timeout=TIMEOUT_S, retries=0, max_containers=40
)
def brand_world(job: dict) -> dict:
    """One brand-shaped world (`caliper_sim.sbc.brand.world`)."""
    import time
    import warnings

    warnings.simplefilter("ignore")
    from caliper_sim.sbc import brand

    t0 = time.perf_counter()
    rec = brand.world(**job["task"], n_post=job.get("n_post", brand.N_POST))
    return {"job": job, "record": rec, "seconds": time.perf_counter() - t0}
