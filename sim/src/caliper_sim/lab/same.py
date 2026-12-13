"""Comparing a rescored result with its committed copy across machines (D638).

Rescoring the same records on macOS arm64 and Linux x86-64 gives floats that differ in
the last one or two digits (libm, BLAS and summation order), so an exact `==` on a
committed result fails on any machine but the one that wrote it. `differences` keeps
everything that decides an outcome exact (booleans, integers, strings, keys, list
lengths, verdicts) and lets a float differ only by `rel_tol` (1e-9 by default, the
tolerance `bench/channel-bias/confound.py` already uses for reproduced truth): a
million times larger than the drift seen, far below anything a bar reads.
"""

from __future__ import annotations

import math
from typing import Any

REL_TOL = 1e-9
ABS_TOL = 1e-12


def differences(got: Any, want: Any, rel_tol: float = REL_TOL, path: str = "") -> list[str]:
    """Where `got` and `want` differ, as readable paths; empty when they are the same."""
    here = path or "."
    if isinstance(want, bool) or isinstance(got, bool) or want is None or got is None:
        return (
            []
            if got is want or (type(got) is type(want) and got == want)
            else [f"{here}: {got!r} != {want!r}"]
        )
    if isinstance(want, float) or isinstance(got, float):
        if not isinstance(got, float) or not isinstance(want, float):  # 30 vs 30.0 differ
            return [f"{here}: {got!r} != {want!r}"]
        if math.isnan(got) and math.isnan(want):
            return []
        ok = math.isclose(got, want, rel_tol=rel_tol, abs_tol=ABS_TOL)
        return [] if ok else [f"{here}: {got!r} != {want!r}"]
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return [f"{here}: {type(got).__name__} != dict"]
        out = [f"{path}.{k}: missing" for k in want if k not in got]
        out += [f"{path}.{k}: unexpected" for k in got if k not in want]
        for k in want:
            if k in got:
                out += differences(got[k], want[k], rel_tol, f"{path}.{k}")
        return out
    if isinstance(want, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(want):
            return [f"{here}: length or type differs"]
        out = []
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            out += differences(g, w, rel_tol, f"{path}[{i}]")
        return out
    return [] if got == want and type(got) is type(want) else [f"{here}: {got!r} != {want!r}"]


def assert_same(got: Any, want: Any, rel_tol: float = REL_TOL) -> None:
    """Fail with the first few differing paths if `got` isn't `want` (see `differences`)."""
    diff = differences(got, want, rel_tol)
    assert not diff, "rescored result differs from the committed one:\n" + "\n".join(diff[:20])
