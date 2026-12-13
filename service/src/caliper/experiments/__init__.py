"""Geo tests as a product: design, launch, guard, end, read out, calibrate (brief 6.4).

Importing this registers the design and readout runners (for `caliper replay`) and the
appliers for launch_test, stop_test and test_fix proposals.
"""

from caliper.experiments import lifecycle, store  # noqa: F401 - registration
from caliper.experiments.design import DesignError, DesignOptions, compute_design
from caliper.experiments.readout import compute_readout

__all__ = ["DesignError", "DesignOptions", "compute_design", "compute_readout"]
