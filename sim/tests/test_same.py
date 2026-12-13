"""D638: the cross-machine comparison keeps decisions exact and only floats loose."""

import subprocess
from pathlib import Path

from caliper_sim.lab import same
from caliper_sim.lab.same import differences
from caliper_sim.lab.sealed import bench_manifests

ROOT = Path(__file__).resolve().parents[2]


def test_float_drift_in_the_last_digits_is_the_same():
    assert (
        differences({"U4": {"lower": 0.7167202918386084}}, {"U4": {"lower": 0.7167202918386075}})
        == []
    )


def test_anything_that_decides_an_outcome_stays_exact():
    assert differences({"ok": True}, {"ok": False})
    assert differences({"n": 29}, {"n": 30})
    assert differences({"verdict": "PASS"}, {"verdict": "FAIL"})
    assert differences([1.0, 2.0], [1.0, 2.0, 3.0])
    assert differences({"a": 1.0}, {"a": 1.0, "b": 2.0})
    assert differences({"x": None}, {"x": 0.0})
    assert differences({"ok": 1}, {"ok": True})
    assert differences({"n": 29.99999999}, {"n": 30})
    assert differences({"n": 30.0}, {"n": 30})


def test_a_real_numeric_change_is_caught():
    assert differences(0.80, 0.8000001)
    assert differences(0.0, 1e-9)


def test_the_tolerance_is_the_one_d638_set():
    """Raising these needs a new D-entry, like `oracles/tolerances.toml`."""
    assert same.REL_TOL == 1e-9
    assert same.ABS_TOL == 1e-12


def test_no_committed_manifest_is_skipped_by_the_seed_scans():
    tracked = subprocess.run(
        ["git", "ls-files", "bench/**/*manifest*.json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert tracked
    scanned = {str(p.relative_to(ROOT)) for p in bench_manifests(ROOT / "bench")}
    assert set(tracked) <= scanned
