"""Meridian 2.1 (JAX) adapter. Fits run on Modal (adapters/modal_apps/meridian_app.py)."""

from __future__ import annotations

from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset
from caliper_adapters.meridian.convert import (
    MeridianPlan,
    meridian_model_spec,
    plan,
    to_meridian,
)
from caliper_adapters.remote import ModalEngine

#: Pinned in the Modal image; the cache path and run manifests carry it.
MERIDIAN_VERSION = "2.1.0"


class MeridianEngine(ModalEngine):
    name = "meridian"
    engine_version = MERIDIAN_VERSION
    app_file = "meridian_app.py"
    app_name = "caliper-meridian"
    #: Deterministic in Meridian's ROI parameterisation: beta_m/beta_gm/mroi_m are
    #: transforms of roi_m, eta_m and the geo deviations; tau_g includes the baseline
    #: geo fixed at 0 (its free part is checked as tau_g_excl_baseline).
    excluded_params = ("beta_m", "beta_gm", "mroi_m", "tau_g", "roi", "mroi", "incremental_outcome")
    #: Meridian 2.1's default Hill slope prior is `Deterministic(1.0)`
    #: (`prior_distribution.PriorDistribution.slope_m`), so `slope_m` never moves. A Caliper
    #: spec has no slope prior, so every Meridian fit uses that default (D162).
    fixed_params = ("slope_m",)

    def fixed_for(self, spec: ModelSpec) -> tuple[str, ...]:
        # When ModelSpec grows a Hill slope prior, a spec that sets one makes slope_m free.
        return self.fixed_params

    def validate(self, spec: ModelSpec, data: MMMDataset) -> None:
        from caliper.engines.errors import UnsupportedSpecError as _Unsupported

        if spec.likelihood not in (None, "normal"):
            raise _Unsupported(
                f"the {spec.likelihood} likelihood is not supported by the Meridian adapter; "
                "fit it with --engine caliper"
            )
        calibrated = [c.name for c in spec.channels if c.calibration is not None]
        if calibrated:
            # The adapter doesn't pass ROI calibration periods to Meridian yet, and fitting
            # the prior over the whole window instead would be a different model (D202).
            raise _Unsupported(
                f"channels {calibrated} have experiment calibration periods, which the "
                "Meridian adapter doesn't support; fit them with --engine caliper"
            )
        plan(spec, data)


def fit_meridian(spec: ModelSpec, data: MMMDataset):
    """Fit Meridian in this process. Only for use inside the Modal image."""
    from caliper_adapters.meridian.fit import fit_meridian as _fit

    return _fit(spec, data)


__all__ = [
    "MERIDIAN_VERSION",
    "MeridianEngine",
    "MeridianPlan",
    "fit_meridian",
    "meridian_model_spec",
    "plan",
    "to_meridian",
]
