"""World version 2 must not change a single number of a version 1 world (D180).

Goldens, written by this file's `fingerprint` from master's code before world
version 2 existed (sha256 of every table column, the world hash and the truth):
- `fixtures/v1_world_fingerprints.json`: macOS (arm64);
- `fixtures/v1_world_fingerprints.linux.json`: Linux (glibc), from `origin/master`
  built in a Linux container. It matches CI's x86_64 runners.

The platform's libm (exp, pow, ln) differs in the last bit between macOS and
glibc, and presets compute config floats with it, so the two goldens differ (even
in some world hashes and truth digits) while each platform is bit-identical to
master. On a platform with a golden, every field must match exactly. Everywhere,
every numeric column's summary must also match `fixtures/v1_world_summaries.json`
(written on macOS) to 1e-12 relative. Regenerating a golden from this branch is
never the fix for a failure here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from caliper.contracts import Intervention
from caliper_sim.worlds import presets, simulate

FIXTURES = Path(__file__).parent / "fixtures"
GOLDENS = {
    "darwin": FIXTURES / "v1_world_fingerprints.json",
    "linux": FIXTURES / "v1_world_fingerprints.linux.json",
}
SUMMARIES = FIXTURES / "v1_world_summaries.json"
V1_TABLES = ("media", "kpi", "contributions", "controls")


def fingerprint(cfg, interventions=()) -> dict:
    w = simulate(cfg, interventions)
    truth = w.truth.model_dump(mode="json")
    # Fields truth version 2 added; empty for a version 1 world.
    assert truth.pop("truth_version") == "2"
    for k in ("stages", "long_run", "halos"):
        assert truth.pop(k) is None
    out = {"world_hash": cfg.world_hash(), "truth": truth}
    for name in V1_TABLES:
        t = getattr(w, name)
        h = hashlib.sha256()
        for col in t.column_names:
            a = t[col].to_numpy(zero_copy_only=False)
            if a.dtype == object:
                h.update("\x00".join(map(str, a)).encode())
            else:
                h.update(np.ascontiguousarray(a).tobytes())
        out[name] = h.hexdigest()
    assert w.stages.num_rows == 0 and w.platform.num_rows == 0
    return out


def cases() -> dict:
    out = {
        "simmmulator_0": (presets.simmmulator(seed=0), ()),
        "simmmulator_3": (presets.simmmulator(seed=3, years=1), ()),
        "meridian_like_0": (presets.meridian_like(seed=0, n_geos=12, n_weeks=60), ()),
        "us_dtc_0": (presets.us_dtc(seed=0), ()),
        "au_brand_1": (presets.au_brand(seed=1), ()),
        "enterprise_0": (presets.enterprise(seed=0, n_days=500), ()),
        "adversarial_2": (presets.adversarial(seed=2, n_days=400), ()),
    }
    for k, v in presets.off_model_variants(presets.us_dtc(seed=5, n_days=200)).items():
        out[f"us_dtc_5_{k}"] = (v, ())
    iv = Intervention(
        channel_id="meta",
        geo_ids=["US-CA", "US-TX"],
        start_day=100,
        end_day=130,
        spend_multiplier=0.0,
        leak_fraction=0.1,
    )
    out["us_dtc_0_holdout"] = (presets.us_dtc(seed=0), (iv,))
    return out


def summaries(cfg, interventions=()) -> dict:
    w = simulate(cfg, interventions)
    out = {}
    for name in V1_TABLES:
        t = getattr(w, name)
        for col in t.column_names:
            a = t[col].to_numpy(zero_copy_only=False)
            if a.dtype == object or a.dtype.kind not in "fiu":
                continue
            a = a.astype(np.float64)
            out[f"{name}.{col}"] = [
                float(a.sum()),
                float((a * a).sum()),
                float(np.abs(a).sum()),
                float(a.min()) if a.size else 0.0,
                float(a.max()) if a.size else 0.0,
            ]
    return out


GOLDEN = GOLDENS.get(sys.platform)
EXPECTED = json.loads((GOLDEN or GOLDENS["darwin"]).read_text())
EXPECTED_SUMMARIES = json.loads(SUMMARIES.read_text())


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_version_1_worlds_are_bit_identical(name: str) -> None:
    if GOLDEN is None:
        pytest.skip(f"no golden for {sys.platform}; the summaries test still runs")
    cfg, ivs = cases()[name]
    assert fingerprint(cfg, ivs) == EXPECTED[name]


@pytest.mark.parametrize("name", sorted(EXPECTED_SUMMARIES))
def test_version_1_world_summaries_match_on_every_platform(name: str) -> None:
    cfg, ivs = cases()[name]
    s, ws = summaries(cfg, ivs), EXPECTED_SUMMARIES[name]
    assert set(s) == set(ws)
    for k, vals in ws.items():
        for g, e in zip(s[k], vals, strict=True):
            assert g == pytest.approx(e, rel=1e-12, abs=1e-12), (name, k)


def test_both_goldens_cover_the_same_cases() -> None:
    mac, linux = (json.loads(p.read_text()) for p in GOLDENS.values())
    assert set(mac) == set(linux) == set(cases()) == set(EXPECTED_SUMMARIES)
