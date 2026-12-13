"""The lab's arms: ways of turning data (and tests) into channel estimates (D216, D250).

Run on every world:
- `screen`: the Robyn-style screen's top model (national ridge; no intervals);
- `mmm`: the Rust core MMM, uncalibrated (Meridian's default ROI prior);
- `pooled`: the MMM posterior updated by every test's TBR iROAS and its
  standard error (full Bayesian use of a test, significant or not);
- `pooled_sig`: the same, using only tests that came out significant
  (treating results as significant / not significant);
- `override`: a significant test's iROAS replaces the MMM's ROI for its channel
  (common practice);
- `pooled_lr` (worlds with a growth loop only): `pooled`, with each test first carried
  from the short run to the long run by the brand's estimate of the loop's
  multiplier 1 / (1 - k) and its uncertainty (`caliper_sim.lab.longrun`, D235).

Run where they apply (D250-D252):
- `calibrated`: the core refitted with ROI priors set from a programme's tests by
  `caliper.calibration.calibrate` (one refit per listed programme,
  `Settings.calibrated.programmes`);
- `count`: the core with a count likelihood (`Settings.count.likelihood`) on
  count-KPI worlds (signups, installs, leads, bookings, transactions), scored in
  every programme like `mmm`.
Large worlds past `Settings.extra_fits_large_max_index` run neither (cost).

An arm that isn't run yet is declared in `PENDING` with what it waits for, and the
atlas lists it as pending with no numbers. None is pending now.
"""

from __future__ import annotations

import importlib.util

RUN = ("screen", "mmm", "pooled", "pooled_sig", "override", "pooled_lr", "calibrated", "count")

#: Arms declared but not run yet: name -> {"what", "waits_for"}.
PENDING: dict[str, dict[str, str]] = {}


def _calibration_available() -> bool:
    return importlib.util.find_spec("caliper.calibration") is not None


def _count_available() -> bool:
    from caliper.contracts import ModelSpec

    return "likelihood" in ModelSpec.model_fields


def available() -> dict[str, bool]:
    return {"calibrated": _calibration_available(), "count": _count_available()}


def pending() -> dict[str, dict]:
    """Pending arms, with whether their prerequisite now exists."""
    av = available()
    return {k: {**v, "prerequisite_present": av.get(k, False)} for k, v in PENDING.items()}
