"""PyMC-Marketing (multidimensional MMM, nutpie) adapter. Fits run on Modal (adapters/modal_apps/pymc_app.py)."""

from __future__ import annotations

from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset
from caliper_adapters.errors import UnsupportedSpecError
from caliper_adapters.pymc.convert import PymcPlan, plan, to_pymc
from caliper_adapters.remote import ModalEngine

#: Pinned in the Modal image; the cache path and run manifests carry it.
PYMC_MARKETING_VERSION = "1.2.0"


class PymcMarketingEngine(ModalEngine):
    name = "pymc-marketing"
    engine_version = PYMC_MARKETING_VERSION
    app_file = "pymc_app.py"
    app_name = "caliper-pymc-marketing"
    #: Every free RV is returned and checked; these are derived summaries of them.
    excluded_params = ("roi", "mroi", "incremental_outcome", "adstock_decay")
    estimate_params = ("roi", "mroi", "incremental_outcome", "adstock_decay")

    def __init__(self, variant: str | None = None) -> None:
        if variant == "gpu":
            raise UnsupportedSpecError(
                "PyMC-Marketing fits with nutpie on CPU; there is no GPU variant"
            )
        super().__init__("cpu")

    def validate(self, spec: ModelSpec, data: MMMDataset) -> None:
        from caliper.engines.errors import UnsupportedSpecError as _Unsupported

        if spec.likelihood not in (None, "normal"):
            raise _Unsupported(
                f"the {spec.likelihood} likelihood is not supported by the PyMC-Marketing adapter; "
                "fit it with --engine caliper"
            )
        if spec.geo_scale not in (None, "population") or spec.sampler.target_accept is not None:
            raise _Unsupported(
                "geo_scale and sampler.target_accept are Caliper engine settings the "
                "PyMC-Marketing adapter doesn't map; fit them with --engine caliper"
            )
        calibrated = [c.name for c in spec.channels if c.calibration is not None]
        if calibrated:
            # The adapter doesn't pass ROI calibration periods to PyMC-Marketing yet, and fitting
            # the prior over the whole window instead would be a different model (D202).
            raise _Unsupported(
                f"channels {calibrated} have experiment calibration periods, which the "
                "PyMC-Marketing adapter doesn't support; fit them with --engine caliper"
            )
        plan(spec, data)


def fit_pymc(spec: ModelSpec, data: MMMDataset):
    """Fit PyMC-Marketing in this process. Only for use inside the Modal image."""
    from caliper_adapters.pymc.fit import fit_pymc as _fit

    return _fit(spec, data)


__all__ = [
    "PYMC_MARKETING_VERSION",
    "PymcMarketingEngine",
    "PymcPlan",
    "fit_pymc",
    "plan",
    "to_pymc",
]
