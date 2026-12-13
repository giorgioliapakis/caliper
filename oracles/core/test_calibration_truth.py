"""Experiment calibration moves the posterior by the amount Bayes' rule says (D203).

One simulated world (`oracles/core/calibration_truth.py`, which also runs several
worlds at more draws as a bench), three Caliper fits differing only in the calibrated
channel's ROI prior: Meridian's default, an unbiased experiment and a biased one,
built as `experiments` rows and turned into priors by `caliper.calibration.calibrate`.
Each calibrated posterior mean must equal the base posterior reweighted by new
prior / old prior within z = 4 Monte Carlo errors (`core_calibration_z`); the
unbiased experiment must move the estimate toward the truth and the biased one
past the truth in the bias's direction.
"""

from __future__ import annotations

import pytest

from oracles.harness import tolerance

pytest.importorskip("_caliper_engine")
pytest.importorskip("caliper_sim")


def test_calibrated_posteriors_are_the_reweighted_base_posterior() -> None:
    from oracles.core.calibration_truth import run

    r = run(seed=1, draws=1500)
    tol = tolerance("core_calibration_z")
    t = r["truth_window_roi"]
    base = r["fits"]["base"]["roi_m"]
    for name in ("unbiased", "biased"):
        f = r["fits"][name]
        print(
            f"{name}: roi_m {f['roi_m']:.3f} expected {f['expected_roi_m']:.3f} "
            f"z={f['z_roi_m']:+.2f} roi z={f['z_roi']:+.2f} k-hat {f['is_khat']:.2f} "
            f"(truth {t:.3f}, base {base:.3f})"
        )
        assert f["is_khat"] < tol.rtol
        assert abs(f["z_roi_m"]) <= tol.atol
        assert abs(f["z_roi"]) <= tol.atol
    # Direction: this world's base fit overestimates; the unbiased experiment pulls
    # it toward the truth, the biased (x1.6) one above it.
    assert abs(r["fits"]["unbiased"]["roi_m"] - t) < abs(base - t)
    assert r["fits"]["biased"]["roi_m"] > t + 2 * r["experiment_se"]
