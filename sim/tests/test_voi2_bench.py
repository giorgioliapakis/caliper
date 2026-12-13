"""The voi2 analysis (bench/voi/voi2.py, D460): it reproduces D360's committed numbers
from the committed eval-v2 records, and every committed voi2 result is what the
committed records rescore to."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from caliper_sim.lab.same import assert_same

BENCH = Path(__file__).resolve().parents[2] / "bench" / "voi"


def _mod(name: str):
    spec = importlib.util.spec_from_file_location(f"voi2_{name}_under_test", BENCH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def voi2():
    return _mod("voi2")


def test_reproduces_d360_on_eval_v2(voi2):
    res = voi2.analyse("eval-v2", "eval-v2")
    assert res["n_paired"] == 160
    c = res["variants"]["flat:0.5/0.5"]["all"]
    assert round(c["voi_minus_status_quo"]["A"]["mean"], 2) == 6.79
    assert round(c["voi_minus_status_quo"]["A"]["se"], 2) == 2.30
    assert round(c["voi_minus_none"]["A"]["mean"], 2) == -0.85
    assert round(c["voi_minus_biggest"]["A"]["mean"], 2) == -5.85
    assert round(c["voi_minus_uncertain"]["A"]["mean"], 2) == -3.52
    assert round(c["voi_minus_random"]["A"]["mean"], 2) == -2.12
    cor = c["correlation"]
    assert cor["n_pairs_A"] == 4391
    assert round(cor["pearson"]["A"]["r"], 2) == 0.06
    # a set paired with itself changes nothing
    assert c["voi_minus_status_quo"]["B_minus_A"]["mean"] == 0.0
    assert res["variants"]["flat:0.5/0.5"]["verdict"]["a"] == "no change"


def test_verdict_bars(voi2):
    def m(mean, se, n=100):
        return {"n": n, "mean": mean, "se": se}

    def c(b, d, pear_b=0.0, pear_d=(-0.1, 0.1)):
        out = {
            "voi_minus_status_quo": {"B": b, "B_minus_A": d},
            "correlation": {
                "pearson": {
                    "B": {"r": pear_b, "ci95": [pear_b - 0.1, pear_b + 0.1]},
                    "B_minus_A": {"r": sum(pear_d) / 2, "ci95": list(pear_d)},
                }
            },
        }
        for x in voi2.BASELINES:
            out[f"voi_minus_{x}"] = {"B": m(-1.0, 0.1)}
        return out

    assert voi2.verdicts(c(m(-5, 2), m(-9, 2)))["a"] == "re-planning now helps"
    assert voi2.verdicts(c(m(2, 2), m(-5, 2)))["a"] == "improves but doesn't flip"
    assert voi2.verdicts(c(m(2, 2), m(-3, 2)))["a"] == "no change"
    assert voi2.verdicts(c(m(9, 2), m(5, 2)))["a"] == "worse"
    v = voi2.verdicts(c(m(0, 1), m(0, 1), 0.4, (0.05, 0.4)))
    assert v["b"] == "voi beats no test and every baseline"
    assert v["c"] == "tracks better, and usefully"
    assert voi2.verdicts(c(m(0, 1), m(0, 1), 0.2, (0.05, 0.3)))["c"] == (
        "tracks better, not yet usefully"
    )


RESULTS = sorted(BENCH.glob("results_voi2_*.json"))


@pytest.mark.parametrize("path", RESULTS, ids=[p.stem for p in RESULTS])
def test_committed_results_rescore(voi2, path):
    committed = json.loads(path.read_text())
    res = voi2.analyse(committed["A"], committed["B"])
    if "label" in committed:
        res["label"] = committed["label"]
    assert_same(json.loads(json.dumps(res)), committed)  # D638


def test_fresh_set_seeds_are_disjoint():
    ev = _mod("evaluate")
    v3 = json.loads((BENCH / "eval_manifest_v3.json").read_text())
    seeds = {w["seed"] for w in v3["worlds"]}
    assert len(seeds) == len(v3["worlds"]) == 180
    assert min(seeds) >= 2**31
    others = {s for s, where in ev.used_seeds().items() if where != "voi/eval_manifest_v3.json"}
    assert not seeds & others
    assert v3["arms"] == ["default", "converge"]
