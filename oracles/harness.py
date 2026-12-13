"""Oracle harness: compare an implementation's output with a recorded reference."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).parent
FIXTURES = ROOT / "fixtures"


@dataclass(frozen=True)
class Tolerance:
    atol: float
    rtol: float


def tolerances() -> dict[str, Tolerance]:
    raw = tomllib.loads((ROOT / "tolerances.toml").read_text())
    return {name: Tolerance(float(v["atol"]), float(v["rtol"])) for name, v in raw.items()}


def tolerance(oracle: str) -> Tolerance:
    try:
        return tolerances()[oracle]
    except KeyError:
        raise KeyError(f"Oracle {oracle!r} has no entry in oracles/tolerances.toml") from None


def load_reference(oracle: str, case: str) -> dict[str, Any]:
    """Load fixtures/<oracle>/<case>.json: {"reference": {name, version}, "inputs": ..., "outputs": ...}."""
    path = FIXTURES / oracle / f"{case}.json"
    data = json.loads(path.read_text())
    for key in ("reference", "inputs", "outputs"):
        if key not in data:
            raise ValueError(f"{path} is missing {key!r}")
    return data


def save_reference(
    oracle: str, case: str, reference: dict[str, str], inputs: Any, outputs: Any
) -> Path:
    path = FIXTURES / oracle / f"{case}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"reference": reference, "inputs": inputs, "outputs": outputs}, indent=1)
    )
    return path


@dataclass
class Comparison:
    ok: bool
    max_abs_err: float
    max_rel_err: float
    n: int

    def __str__(self) -> str:
        return f"n={self.n} max_abs={self.max_abs_err:.3e} max_rel={self.max_rel_err:.3e}"


def compare(actual: Any, expected: Any, tol: Tolerance) -> Comparison:
    a = np.asarray(actual, dtype=float)
    e = np.asarray(expected, dtype=float)
    if a.shape != e.shape:
        raise AssertionError(f"shape mismatch: {a.shape} vs {e.shape}")
    if a.size == 0:
        raise AssertionError("nothing to compare: empty arrays never pass an oracle")
    both_nan = np.isnan(a) & np.isnan(e)
    diff = np.where(both_nan, 0.0, np.abs(a - e))
    rel = np.where(both_nan | (e == 0), 0.0, diff / np.abs(np.where(e == 0, 1, e)))
    ok = bool(np.all(both_nan | np.isclose(a, e, atol=tol.atol, rtol=tol.rtol)))
    return Comparison(ok, float(diff.max(initial=0.0)), float(rel.max(initial=0.0)), int(a.size))


def assert_matches(oracle: str, actual: Any, expected: Any) -> Comparison:
    c = compare(actual, expected, tolerance(oracle))
    assert c.ok, f"{oracle}: outside tolerance {tolerance(oracle)}: {c}"
    return c
