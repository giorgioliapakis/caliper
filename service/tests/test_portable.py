"""D653: hashes that come out the same on every machine (`caliper.contracts.world`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from caliper.contracts.world import portable_float, portable_hash, portable_value


def _jig(x, k):
    """Every float moved `k` units in the last place (a libm or summation drift)."""
    if isinstance(x, dict):
        return {a: _jig(b, k) for a, b in x.items()}
    if isinstance(x, list):
        return [_jig(v, k) for v in x]
    if isinstance(x, float):
        return float(x + k * np.spacing(x))
    return x


BODY = {
    "seed": 7,
    "name": "meta",
    "on": True,
    "none": None,
    "roi": 1.234567891234,
    "alpha": [0.1, 0.2 + 0.1, 1e-17, -3.5e8],
    "nested": {"b": 2.0, "a": 1 / 3},
}


def test_last_bit_drift_doesnt_change_the_hash():
    h = portable_hash(BODY)
    for k in (-8, -1, 1, 8):
        assert portable_hash(_jig(BODY, k)) == h


def test_a_real_change_does():
    h = portable_hash(BODY)
    assert portable_hash({**BODY, "roi": 1.2346}) != h  # 6th significant digit
    assert portable_hash({**BODY, "seed": 8}) != h
    assert portable_hash({**BODY, "name": "tiktok"}) != h
    assert portable_hash({**BODY, "on": False}) != h
    assert portable_hash({**BODY, "alpha": BODY["alpha"][:3]}) != h
    assert portable_hash({**BODY, "extra": 0}) != h
    # an int and the same float are different values, as in the raw hash
    assert portable_hash({"x": 1}) != portable_hash({"x": 1.0})
    # a string that reads like a float is not the float
    assert portable_hash({"x": "1.00000e+00"}) != portable_hash({"x": 1.0})


def test_floats_are_written_to_six_significant_digits_and_tiny_ones_as_zero():
    assert portable_float(1.2345649) == "1.23456e+00"
    assert portable_float(-123456789.0) == "-1.23457e+08"
    assert portable_float(1e-17) == portable_float(-0.0) == portable_float(0.0) == "0"
    assert portable_float(math.nan) == "nan" and portable_float(-math.inf) == "-inf"


def test_numpy_values_hash_like_python_ones_and_key_order_doesnt_matter():
    a = {"v": np.array([1.5, 2.5]), "n": np.int64(3), "f": np.float64(0.25)}
    b = {"f": 0.25, "n": 3, "v": [1.5, 2.5]}
    assert portable_hash(a) == portable_hash(b)
    assert portable_value(np.bool_(True)) is True


def test_unknown_types_are_refused():
    with pytest.raises(TypeError):
        portable_hash({"x": object()})
