import numpy as np
import pytest

from oracles.check_tolerances import loosened
from oracles.harness import Tolerance, assert_matches, compare, tolerances


def test_every_tolerance_is_well_formed():
    for name, tol in tolerances().items():
        assert tol.atol >= 0 and tol.rtol >= 0, name


def test_compare_flags_differences():
    tol = Tolerance(atol=0, rtol=1e-12)
    assert compare([1.0, 2.0], [1.0, 2.0], tol).ok
    assert not compare([1.0, 2.0], [1.0, 2.0 + 1e-9], tol).ok
    assert compare([np.nan], [np.nan], tol).ok
    with pytest.raises(AssertionError):
        compare([1.0], [1.0, 2.0], tol)
    with pytest.raises(AssertionError):
        compare([], [], tol)


def test_assert_matches_uses_registered_tolerance():
    assert_matches("harness_selftest", np.arange(5.0), np.arange(5.0))
    with pytest.raises(KeyError):
        assert_matches("not_registered", [1.0], [1.0])


def test_loosening_is_detected():
    base = {"a": {"atol": 0, "rtol": 1e-10}, "b": {"atol": 0, "rtol": 1e-10}}
    head = {"a": {"atol": 0, "rtol": 1e-8}}
    assert loosened(base, head) == ["a", "b"]
    assert loosened(base, base) == []
