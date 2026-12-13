"""The test chooser's every-channel scorers: the dev scorer (D641, `bench/voi3/allch.py`)
and the D642 holdout's criteria (`bench/voi3/hold.py`)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from caliper_sim.lab.same import assert_same

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "bench" / "voi3"


@pytest.fixture(scope="module")
def ac():
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("allch", HERE / "allch.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["allch"] = mod
    spec.loader.exec_module(mod)
    return mod


def _world(**outcomes):
    chans = {}
    for c, (dw, share) in outcomes.items():
        chans[c] = {"d_world": dw, "d_ch": dw, "d_regret_shipped": None, "d_regret_ungated": dw,
                    "share": share, "logw": 1.0, "rel_est": 0.0, "voi_rank": 0, "evsi": 0.0}  # fmt: skip
    return {"key": "w", "bm": "dtc", "part": "core", "wl_A": 0.5, "voi": "b", "channels": chans}


def test_a_choice_is_scored_against_the_worlds_average_channel(ac):
    w = _world(a=(-0.3, 0.5), b=(0.0, 0.3), c=(0.0, 0.2))
    assert ac.rel(w, "a", "d_world") == pytest.approx(-0.2)
    assert ac.rel(w, "b", "d_world") == pytest.approx(0.1)
    assert ac.rel(w, None, "d_world") is None
    assert ac.rel(w, "a", "d_regret_shipped") is None  # no plan judged: not scored
    assert ac.RULES["voi"](w) == "b"
    assert ac.RULES["biggest"](w) == "a"
    assert ac.ORACLES["oracle_d_world"](w) == "a"


@pytest.fixture(scope="module")
def hold(ac):
    spec = importlib.util.spec_from_file_location("voi3_hold", HERE / "hold.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("path", sorted(HERE.glob("results_*.json")))
def test_committed_results_are_what_the_records_rescore_to(ac, hold, path):
    want = json.loads(path.read_text())
    # a D642 holdout's results come from its own scorer, every other from the dev scorer's
    res = hold.score(want["run"]) if path.stem.endswith("_d642") else ac.results(want["run"])
    got = json.loads(json.dumps(res, sort_keys=True))
    assert_same(got, want)  # D638: floats to 1e-9, all else exact


def test_d642_criteria(hold):
    full = {"complete": True}
    res = {"highest_est": {"d_world": {"mean": -0.01, "lo": -0.02, "hi": -0.001},
                           "d_regret_shipped": {"mean": 0.0, "lo": -1.0, "hi": 0.99}}}  # fmt: skip
    assert hold.criteria(res, full, False)["verdict"] == "PASS"
    assert hold.criteria(res, full, True)["verdict"] == "INCOMPLETE"
    assert hold.criteria(res, {"complete": False}, False)["verdict"] == "INCOMPLETE"
    res["highest_est"]["d_world"]["hi"] = 0.0  # the upper bound must be below 0
    assert hold.criteria(res, full, False)["verdict"] == "FAIL"
    res["highest_est"]["d_world"]["hi"] = -0.001
    res["highest_est"]["d_regret_shipped"]["hi"] = 1.0  # and the regret's below +1.0
    assert hold.criteria(res, full, False)["verdict"] == "FAIL"
