"""Designs for SBC: the media, spend, controls and population a replicate's KPI is
simulated on, plus the model `caliper fit` would fit to them.

- `synthetic`: a small seeded dataset from the core (`caliper_core::synth`), cheap
  enough to run a thousand replicates.
- `lab`: a world from the scenario lab's business-model generator, loaded through the
  data contract and conformed exactly as the lab fits it (`caliper_sim.lab.loop`), so
  the design and the model config are what a brand like it would get. Exact SBC
  keeps the design and replaces the KPI; the brand-shaped check (`brand.py`) keeps the
  world's own KPI and truth.

A design is described by a small JSON-able `spec` (kind and parameters), so a Modal
container can rebuild it bit for bit from the spec alone.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Prior sets SBC draws from. `product` is what `caliper fit` uses (Meridian 2.1's
#: defaults, D331). `informative` narrows the noise and control priors to realistic
#: sizes, so ROI, adstock and Hill are learnt from the data and SBC can tell whether
#: their posteriors are too narrow (D332).
PRIOR_SETS = ("product", "informative")


@dataclass
class Design:
    spec: dict[str, Any]
    arrays: dict[str, np.ndarray | None]
    #: The Rust ModelConfig (JSON-able), before a prior set is applied.
    model: dict[str, Any]
    label: str
    channels: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        g, t, m = self.arrays["media"].shape
        return int(g), int(t), int(m)


def synthetic(
    n_geos: int = 3,
    n_times: int = 40,
    n_channels: int = 1,
    n_controls: int = 1,
    seed: int = 1,
    knots: int = 2,
    max_lag: int = 3,
) -> Design:
    import _caliper_engine as eng

    arrays = dict(eng.sbc_synthetic_design(n_geos, n_times, n_channels, n_controls, seed))
    spec = {
        "kind": "synthetic",
        "n_geos": n_geos,
        "n_times": n_times,
        "n_channels": n_channels,
        "n_controls": n_controls,
        "seed": seed,
        "knots": knots,
        "max_lag": max_lag,
    }
    model = {
        "max_lag": max_lag,
        "knots": knots,
        "geo_contrasts": True,
        "knot_contrasts": True,
    }
    return Design(
        spec=spec,
        arrays=arrays,
        model=model,
        label=f"synthetic {n_geos} geos x {n_times} weeks x {n_channels} channel(s)",
        channels=[f"channel_{i + 1}" for i in range(n_channels)],
    )


def lab_world(business_model: str, profile: str, seed: int, variant: str = "sampled"):
    """The lab world for a cell and seed: (world config, simulated world)."""
    from caliper_sim.lab.grid import WorldTask
    from caliper_sim.worlds import simulate

    task = WorldTask("sbc", business_model, profile, variant, seed, seed)
    cfg = task.config()
    return cfg, simulate(cfg)


def lab(business_model: str, profile: str, seed: int, variant: str = "sampled") -> Design:
    """A lab world's design and the model the lab fits to it (`loop._prepare`)."""
    from caliper.engines.caliper_rust import arrays as fit_arrays
    from caliper.engines.caliper_rust import model_config
    from caliper_sim.lab.loop import _load, _prepare
    from caliper_sim.lab.settings import DEFAULT

    _cfg, world = lab_world(business_model, profile, seed, variant)
    ds, _kpi_def, _fixes = _load(world)
    prep, refused = _prepare(ds, DEFAULT, seed)
    if prep is None:
        raise ValueError(f"the lab refuses this world: {refused['reason']}")
    spec, wk = prep
    arrays = fit_arrays(spec, wk)
    arrays.pop("holdout", None)
    model = model_config(spec)
    return Design(
        spec={
            "kind": "lab",
            "business_model": business_model,
            "profile": profile,
            "variant": variant,
            "seed": seed,
        },
        arrays=arrays,
        model=model,
        label=f"{business_model}/{profile} world {seed}",
        channels=[c.name for c in spec.channels],
        meta={"n_geos": len(wk.geos), "n_weeks": len(wk.dates)},
    )


def from_spec(spec: dict[str, Any]) -> Design:
    kind = spec.get("kind")
    if kind == "synthetic":
        return synthetic(**{k: v for k, v in spec.items() if k != "kind"})
    if kind == "lab":
        return lab(
            spec["business_model"], spec["profile"], spec["seed"], spec.get("variant", "sampled")
        )
    raise ValueError(f"unknown design kind {kind!r}")


def with_priors(model: dict[str, Any], prior_set: str) -> dict[str, Any]:
    """The model config with a prior set applied (D331, D332)."""
    if prior_set not in PRIOR_SETS:
        raise ValueError(f"prior set must be one of {PRIOR_SETS}, not {prior_set!r}")
    m = copy.deepcopy(model)
    pri = dict(m.get("priors", {}))
    if prior_set == "informative":
        pri["sigma"] = {"dist": "half_normal", "scale": 0.5}
        pri["gamma_c"] = [{"dist": "normal", "loc": 0.0, "scale": 1.0}]
        pri["xi_c"] = [{"dist": "half_normal", "scale": 0.5}]
    m["priors"] = pri
    return m


def settings(
    design: Design,
    prior_set: str = "product",
    *,
    chains: int = 4,
    warmup: int = 500,
    draws: int = 500,
    n_post: int = 99,
) -> dict[str, Any]:
    """`caliper_sbc::SbcSettings` for a design."""
    return {
        "model": with_priors(design.model, prior_set),
        "sampler": {"chains": chains, "warmup": warmup, "draws": draws, "threads": min(chains, 4)},
        "n_post": n_post,
    }
