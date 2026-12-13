"""Record reference fits as oracle fixtures (oracles/fixtures/<oracle>/<case>.json).

The smoke spec is the one the Modal smoke tests fit: Meridian's sample cut to
10 geos x 52 weeks, 5 channels (impressions as exposure for Meridian; spend for
PyMC-Marketing, which refuses exposure, D107), 4 controls, Hill saturation,
geometric adstock (max lag 8), knots, 2 chains x 200 draws.

    uv run python -m caliper_adapters.fixtures meridian pymc-marketing

Reads the local fit cache, so it only calls Modal for fits not yet cached, and
then only if `[compute] modal_enabled = true` (caliper_adapters.compute).
"""

from __future__ import annotations

import sys
from typing import Any

from caliper.contracts import ModelSpec
from caliper.engines import FitOutput

SMOKE_DATASET = "meridian-sample:10x52"
SMOKE_CASE = "sample_10x52_2x200"
ORACLE_NAMES = {"meridian": "meridian", "pymc-marketing": "pymc_marketing"}
REFERENCE_NAMES = {"meridian": "google-meridian", "pymc-marketing": "pymc-marketing"}


#: Engines that model exposure; the others fit the smoke spec on spend.
EXPOSURE_ENGINES = {"meridian"}


def smoke_spec(seed: int = 1, exposure: bool = True) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "channels": [
                {
                    "name": f"channel{i}",
                    "spend_column": f"channel{i}_spend",
                    **({"exposure_column": f"channel{i}_impression"} if exposure else {}),
                }
                for i in range(5)
            ],
            "controls": [
                "competitor_sales_control",
                "sentiment_score_control",
                "promo",
                "organic_channel0_impression",
            ],
            "seasonality": "knots",
            "sampler": {"chains": 2, "warmup": 200, "draws": 200, "seed": seed},
        }
    )


def fixture_payload(
    engine: str, spec: ModelSpec, dataset_arg: str, data_hash: str, out: FitOutput
) -> dict[str, Any]:
    extra = {k: v for k, v in out.extra.items() if k != "cache"}
    return {
        "reference": {"name": REFERENCE_NAMES[engine], "version": out.engine_version},
        "inputs": {
            "dataset": dataset_arg,
            "dataset_hash": data_hash,
            "variant": out.extra.get("variant", "cpu"),
            "spec": spec.model_dump(mode="json"),
        },
        "outputs": {
            "estimates": [e.model_dump(mode="json") for e in out.estimates],
            "diagnostics": out.diagnostics.model_dump(mode="json"),
            "wall_seconds": round(out.wall_seconds, 3),
            "extra": extra,
        },
    }


def record(engine: str, case: str = SMOKE_CASE, dataset_arg: str = SMOKE_DATASET):
    from caliper.contracts import Actor
    from caliper_adapters import compute
    from caliper_adapters.runs import load_dataset, make_engine, parse_dataset_arg
    from caliper_adapters.wire import dataset_hash
    from oracles.harness import save_reference

    spec = smoke_spec(exposure=engine in EXPOSURE_ENGINES)
    data = load_dataset(parse_dataset_arg(dataset_arg))
    # a developer's local script: compute must still be switched on in caliper.toml
    grant = compute.Grant(Actor(kind="system", id="caliper_adapters.fixtures"), None, via="fit")
    with compute.granted(grant):
        out = make_engine(engine, "cpu").fit(spec, data)
    payload = fixture_payload(engine, spec, dataset_arg, dataset_hash(data), out)
    return save_reference(
        ORACLE_NAMES[engine],
        case,
        payload["reference"],
        payload["inputs"],
        payload["outputs"],
    )


if __name__ == "__main__":  # pragma: no cover
    for name in sys.argv[1:] or ["meridian", "pymc-marketing"]:
        print(record(name))
