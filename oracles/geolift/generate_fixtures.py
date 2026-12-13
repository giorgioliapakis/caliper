"""Record GeoLift 2.7.5 / augsynth 0.2.0 reference outputs for the synthetic control
oracles (`oracles/test_geolift.py`). Every case runs on Modal
(`adapters/modal_apps/geolift_reference_app.py`), charged to the shared spend ledger
(`oracles/geolift/reference.py`); nothing here is hand-written.

    uv run python -m oracles.geolift.generate_fixtures [--only readouts ...] [--dry-run]

Cases:

- GeoLift's bundled `GeoLift_Test` (40 US cities, 105 days, Chicago and Portland
  treated over days 91-105): readouts with and without ridge augmentation and unit
  fixed effects, the three test statistics, block and iid conformal inference,
  GeoLift's interval grid recomputed point by point, and jackknife+.
- Simulated panels (a factor model with noise, numpy seed fixed): long, short and
  wide (more control geos than pre-periods, where the simplex weights need not be
  unique), and a Caliper dev world's KPI panel (`caliper_sim.worlds`, dtc).
- `GeoLiftMarketSelection` on the bundled `GeoLift_PreTest` with the vignette's
  settings, a small ridge market selection, `GeoLiftPower`, and R's numerics
  (`round`, `quantile` type 7, `seq`, GeoLift's default test sizes).

Each deterministic case runs "exact" (augsynth's OSQP weight solver swapped for
quadprog's exact solution of the same problem) and some also "stock" (augsynth as
installed), so the Rust port can be held tightly where the algorithm is
deterministic and the solver gap measured separately (DECISIONS D433). Block
conformal inference (every cyclic shift) is deterministic; iid permutations are
random and compared statistically.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from oracles.geolift.reference import call, enc
from oracles.harness import FIXTURES, save_reference

TEST = {"dataset": "GeoLift_Test", "locations": ["chicago", "portland"], "start": 91, "end": 105}


def _lift(name: str, base: dict, **kw) -> dict:
    t = {
        "kind": "geolift",
        "name": name,
        "alpha": 0.1,
        "model": "None",
        "fixed_effects": True,
        "conformal_type": "block",
        "exact": True,
        "stat_test": "Total",
        "seed": 20261023,
        **base,
    }
    t.update(kw)
    return t


def _panel(y: np.ndarray, names: list[str]) -> dict:
    """A (period, geo) array as geolift_ref.R's long panel."""
    t, n = y.shape
    loc = [names[i] for i in range(n) for _ in range(t)]
    tim = [j + 1 for _ in range(n) for j in range(t)]
    return {"location": loc, "time": tim, "Y": enc(y.T.reshape(-1))}


def factor_panel(n: int, t: int, seed: int) -> np.ndarray:
    """Positive panel from two latent factors, unit loadings and noise."""
    r = np.random.default_rng(seed)
    f = np.stack(
        [
            np.sin(np.arange(t) * 2 * np.pi / 7) + 0.3 * r.standard_normal(t).cumsum() / np.sqrt(t),
            np.cos(np.arange(t) * 2 * np.pi / 30) + 0.01 * np.arange(t),
        ]
    )
    level = r.uniform(200, 2000, n)
    load = r.normal(0, 1, (n, 2)) * level[:, None] * 0.08
    y = level[:, None] + load @ f + r.normal(0, 1, (n, t)) * level[:, None] * 0.03
    return np.maximum(y, 1.0).T  # (period, geo)


def world_panel(days: int = 90) -> tuple[np.ndarray, list[str]]:
    from caliper_sim.lab.experiments import frame
    from caliper_sim.worlds import sample, simulate

    w = simulate(sample("dtc", seed=3).config)
    df = frame(w)
    wide = df.pivot(index="date", columns="geo", values="kpi").sort_index()
    wide = wide.iloc[-days:]
    return wide.to_numpy(dtype=float), [str(c) for c in wide.columns]


def sim_names(n: int, tag: str) -> list[str]:
    return [f"{tag}{i:02d}" for i in range(n)]


def readout_tasks() -> list[dict]:
    ts = [
        _lift("test_none_fe_block_exact", TEST, grid=True, jackknife=True),
        _lift("test_none_nofe_block_exact", TEST, fixed_effects=False, jackknife=True),
        _lift("test_ridge_fe_block_exact", TEST, model="Ridge", grid=True, jackknife=True),
        _lift("test_ridge_nofe_block_exact", TEST, model="Ridge", fixed_effects=False),
        _lift("test_none_fe_block_stock", TEST, exact=False),
        _lift("test_ridge_fe_block_stock", TEST, model="Ridge", exact=False),
        _lift("test_none_fe_positive_exact", TEST, stat_test="Positive", grid=True),
        _lift("test_none_fe_negative_exact", TEST, stat_test="Negative", grid=True),
        _lift("test_none_fe_iid_stock", TEST, conformal_type="iid", exact=False, ns=1000),
        _lift("test_ridge_fe_iid_stock", TEST, model="Ridge", conformal_type="iid", exact=False),
        _lift("test_none_fe_jackknife_exact", TEST, method="jackknife+"),
        _lift(
            "test_none_fe_positive_iid_stock",
            TEST,
            stat_test="Positive",
            conformal_type="iid",
            exact=False,
        ),
    ]
    return ts


def sim_tasks() -> list[dict]:
    out = []
    specs = [
        ("sim_a", 25, 120, 11, [0, 1], 106),
        ("sim_b", 12, 60, 12, [2, 5, 7], 51),
        ("sim_wide", 50, 40, 13, [4], 36),
    ]
    for tag, n, t, seed, treated, start in specs:
        names = sim_names(n, tag[-1] if tag != "sim_wide" else "w")
        y = factor_panel(n, t, seed)
        base = {
            "panel": _panel(y, names),
            "locations": [names[i] for i in treated],
            "start": start,
            "end": t,
        }
        out += [
            _lift(f"{tag}_none_fe_block_exact", base, grid=True, jackknife=True),
            _lift(f"{tag}_ridge_fe_block_exact", base, model="Ridge", grid=True),
            _lift(f"{tag}_ridge_nofe_block_exact", base, model="Ridge", fixed_effects=False),
            _lift(f"{tag}_none_fe_block_stock", base, exact=False),
        ]
        if tag in ("sim_a", "sim_b"):  # iid where the conformal grid accepts values
            out.append(_lift(f"{tag}_none_fe_iid_stock", base, conformal_type="iid", exact=False))
    y, names = world_panel()
    base = {
        "panel": _panel(y, names),
        "locations": [names[3], names[17], names[40]],
        "start": y.shape[0] - 13,
        "end": y.shape[0],
    }
    out += [
        _lift("world_none_fe_block_exact", base, grid=True),
        _lift("world_ridge_fe_block_exact", base, model="Ridge"),
        _lift("world_none_fe_block_stock", base, exact=False),
        _lift("world_none_fe_iid_stock", base, conformal_type="iid", exact=False),
    ]
    return out


VIGNETTE = {
    "kind": "market_selection",
    "dataset": "GeoLift_PreTest",
    "treatment_periods": [10, 15],
    "N": [2, 3, 4, 5],
    "effect_size": [round(-0.25 + 0.05 * k, 2) for k in range(11)],
    "lookback_window": 1,
    "include_markets": ["chicago"],
    "exclude_markets": ["honolulu"],
    "holdout": [0.5, 1.0],
    "cpic": 7.5,
    "budget": 100000,
    "alpha": 0.1,
    "normalize": False,
    "model": "None",
    "fixed_effects": True,
    "side_of_test": "one_sided",
    "conformal_type": "block",
    "exact": True,
    "seed": 20261023,
}


def market_tasks() -> list[list[dict]]:
    """Each inner list is one Modal call."""
    exact = {**VIGNETTE, "name": "market_vignette_block_exact"}
    iid = {
        **VIGNETTE,
        "name": "market_vignette_iid_stock",
        "conformal_type": "iid",
        "exact": False,
        "ns": 1000,
    }
    n, t = 12, 60
    names = sim_names(n, "b")
    small = {
        "kind": "market_selection",
        "name": "market_sim_b_ridge_exact",
        "panel": _panel(factor_panel(n, t, 12), names),
        "treatment_periods": [5],
        "N": [1, 2],
        "effect_size": [0.0, 0.1, 0.2, 0.3],
        "lookback_window": 2,
        "include_markets": [],
        "exclude_markets": [],
        "holdout": None,
        "cpic": 1.0,
        "budget": None,
        "alpha": 0.1,
        "normalize": False,
        "model": "Ridge",
        "fixed_effects": True,
        "side_of_test": "two_sided",
        "conformal_type": "block",
        "exact": True,
        "seed": 1,
    }
    power = {
        "kind": "power",
        "name": "power_pretest_block_exact",
        "dataset": "GeoLift_PreTest",
        "locations": ["chicago", "portland"],
        "effect_size": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25],
        "treatment_periods": [10, 15],
        "lookback_window": 10,
        "cpic": 7.5,
        "alpha": 0.1,
        "model": "None",
        "fixed_effects": True,
        "side_of_test": "two_sided",
        "conformal_type": "block",
        "exact": True,
        "seed": 2,
    }
    r = np.random.default_rng(7)
    ties = [0.0005, 0.0015, 0.0025, 2.675, 1.005, -0.0025, 0.12345, 0.15, 0.25, 0.35, -0.45]
    numerics = {
        "kind": "numerics",
        "name": "numerics",
        "x": enc(np.concatenate([ties, r.normal(0, 3, 200), r.uniform(-1, 1, 50).round(4)])),
        "max_n": 80,
        "q_x": enc(r.normal(0, 1, 17)),
        "probs": enc([0.0, 0.025, 0.05, 0.1, 0.5, 0.9, 0.95, 0.975, 1.0]),
    }
    return [[exact], [iid], [small, power, numerics]]


GROUPS = {
    "readouts": lambda: [readout_tasks()],
    "sims": lambda: [sim_tasks()],
    "markets": market_tasks,
}
#: Projected container seconds per call (generous; the measured times go in the ledger).
PROJECTED_S = {"readouts": 300.0, "sims": 400.0, "markets": 600.0}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(GROUPS), default=None)
    ap.add_argument("--tasks", nargs="*", default=None, help="only these task names")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    groups = a.only or sorted(GROUPS)
    payloads, secs = [], []
    for g in groups:
        for tasks in GROUPS[g]():
            if a.tasks is not None:
                tasks = [t for t in tasks if t["name"] in a.tasks]
            if not tasks:
                continue
            payloads.append({"tasks": tasks})
            secs.append(PROJECTED_S[g])
    names = [t["name"] for p in payloads for t in p["tasks"]]
    print(f"{len(payloads)} calls, {len(names)} tasks: {', '.join(names)}")
    if a.dry_run:
        return
    payloads = json.loads(json.dumps(payloads))  # plain types: the image has no numpy
    outs = call(payloads, secs, note=f"geolift oracle fixtures ({', '.join(groups)})")
    tasks = {t["name"]: t for p in payloads for t in p["tasks"]}
    for out in outs:
        if out is None:
            continue
        for res in out["results"]:
            name = res.pop("name")
            if "error" in res:
                print(f"  {name}: R error: {res['error']}")
                continue
            res["call_container_seconds"] = out.get("container_seconds")
            path = save_reference(
                "geolift",
                name,
                {
                    "name": "GeoLift",
                    "version": out["session"]["GeoLift"],
                    "versions": out["session"],
                },
                tasks[name],
                res,
            )
            print(f"  wrote {path.relative_to(FIXTURES.parent)}")


if __name__ == "__main__":
    main()
