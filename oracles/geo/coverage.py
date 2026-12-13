"""Truth check: do geo readout intervals cover the true effect as often as they claim?

On a simulated world (`caliper_sim` preset `us_dtc`, 51 geos, 150 days), the
service designs a test on the first 120 days, the world is re-simulated with
the test run on days 120-149 in the chosen treatment geos, and the readout
is compared with the truth. The world generator uses common random numbers,
so "world with the test" minus "world without it" in the treatment geos is
the exact causal effect of the test. A 90% interval should contain it in
about 90% of seeds.

Scenarios:

- `go_dark`: Meta switched off in the treatment geos.
- `heavy_up`: Meta spend doubled there.
- `holdback`: Pinterest launched on day 120 in the treatment geos only (the
  control geos are held back). Truth: treatment geos with the launch minus
  without it.
- `aa`: nothing changes; the truth is 0 (coverage = 1 - false-alarm rate).

    uv run python -m oracles.geo.coverage --seeds 200
    uv run python -m oracles.geo.coverage --seeds 200 --scenarios aa \
        --methods tbr --design-rank 10 --out coverage_rank10.json

Writes `data/cache/oracles/geo/coverage.json` (or `--out`) and prints a
markdown table. `oracles/geo/coverage_reference.py` runs the A/A scenario
through meridian-geox itself.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from caliper.contracts import Intervention, WorldConfig
from caliper.contracts.geo import GeoCell, GeoDesignRequest, GeoMethod, GeoReadoutRequest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "cache" / "oracles" / "geo"
SCENARIOS = ("go_dark", "heavy_up", "holdback", "aa")
DESIGN_DAYS = 120
TEST_DAYS = 30
N_DAYS = DESIGN_DAYS + TEST_DAYS
MIN_R2 = 0.5


@dataclass
class Trial:
    scenario: str
    seed: int
    truth: float
    method: str
    estimate: float
    ci_low: float | None
    ci_high: float | None

    @property
    def covered(self) -> bool:
        lo = -math.inf if self.ci_low is None else self.ci_low
        hi = math.inf if self.ci_high is None else self.ci_high
        return lo <= self.truth <= hi


def _frame(config: WorldConfig, interventions: list[Intervention]) -> pd.DataFrame:
    from caliper_sim.worlds import simulate

    world = simulate(config, interventions)
    kpi = world.kpi.to_pandas()
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(kpi["date"]),
            "geo": kpi["geo_id"].astype(str),
            "revenue": kpi["value"].to_numpy(),
        }
    )
    media = world.media.to_pandas()
    idx = pd.MultiIndex.from_arrays([df["date"], df["geo"]])
    for ch in sorted(media["channel_id"].unique()):
        m = media[media["channel_id"] == ch]
        s = pd.Series(
            m["spend"].to_numpy(),
            index=pd.MultiIndex.from_arrays([pd.to_datetime(m["date"]), m["geo_id"].astype(str)]),
        )
        df[ch] = s.reindex(idx).fillna(0.0).to_numpy()
    return df


def _world(scenario: str, seed: int) -> WorldConfig:
    from caliper_sim.worlds.presets import us_dtc

    config = us_dtc(seed=seed, n_days=N_DAYS)
    if scenario == "holdback":
        data = config.model_dump()
        for ch in data["channels"]:
            if ch["channel_id"] == "pinterest":
                ch["launch_day"] = DESIGN_DAYS
        config = WorldConfig.model_validate(data)
    return config


def _request(scenario: str, n_candidates: int, design_rank: int = 1) -> GeoDesignRequest:
    if scenario == "go_dark":
        cell = GeoCell(experiment_type="go_dark", channel_ids=["meta"])
    elif scenario == "heavy_up":
        cell = GeoCell(experiment_type="heavy_up", channel_ids=["meta"], budget_pct=1.0)
    elif scenario == "holdback":
        cell = GeoCell(
            experiment_type="holdback",
            cost_per_incremental_conversion=1.0,
            channel_ids=["pinterest"],
        )
    else:  # A/A: no spend changes, so trimmed match (a return on spend) doesn't apply.
        cell = GeoCell(experiment_type="holdback", cost_per_incremental_conversion=1.0)
    return GeoDesignRequest(
        kpi="revenue",
        cells=[cell],
        experiment_duration_days=TEST_DAYS,
        n_candidates=n_candidates,
        design_output_count=design_rank,
        min_r2=MIN_R2,
    )


ALL_METHODS = (GeoMethod.TBR, GeoMethod.CLASSIC_TBR, GeoMethod.TRIMMED_MATCH)


def run_trial(
    scenario: str,
    seed: int,
    n_candidates: int = 10_000,
    n_placebo_candidates: int = 20_000,
    methods: tuple[GeoMethod, ...] = ALL_METHODS,
    design_rank: int = 1,
) -> list[Trial]:
    """One world: design, run the test, read out. `design_rank` picks the
    k-th best design instead of the best (to see how much choosing the
    design on the window just before the test costs in coverage)."""
    from caliper.geo import design, readout

    config = _world(scenario, seed)
    geos = [g.geo_id for g in config.geos]
    base = _frame(config, [])
    pre = base[base["date"] < pd.Timestamp(config.start_date) + pd.Timedelta(days=DESIGN_DAYS)]
    ds = design(pre, _request(scenario, n_candidates, design_rank))
    if len(ds.designs) < design_rank:
        return []
    best = ds.designs[design_rank - 1]
    treated = best.cells[0].treatment_geos
    control = [g for g in geos if g not in set(treated)]

    def iv(channel: str, on: list[str], mult: float) -> Intervention:
        return Intervention(
            channel_id=channel,
            geo_ids=on,
            start_day=DESIGN_DAYS,
            end_day=N_DAYS,
            spend_multiplier=mult,
        )

    if scenario == "go_dark":
        test, counterfactual, sign = [iv("meta", treated, 0.0)], [], -1.0
    elif scenario == "heavy_up":
        test, counterfactual, sign = [iv("meta", treated, 2.0)], [], 1.0
    elif scenario == "holdback":
        test, counterfactual, sign = (
            [iv("pinterest", control, 0.0)],
            [iv("pinterest", geos, 0.0)],
            1.0,
        )
    else:
        test, counterfactual, sign = [], [], 1.0
    full = _frame(config, test)
    cf = full if not test else _frame(config, counterfactual)
    start = pd.Timestamp(config.start_date) + pd.Timedelta(days=DESIGN_DAYS)
    end = start + pd.Timedelta(days=TEST_DAYS - 1)

    def total(df: pd.DataFrame) -> float:
        sel = df["geo"].isin(set(treated)) & (df["date"] >= start) & (df["date"] <= end)
        return float(df.loc[sel, "revenue"].sum())

    # Go-dark lifts are reported as the effect of the ads (negated), as in meridian-geox.
    truth = sign * (total(full) - total(cf))
    ro = readout(
        full,
        GeoReadoutRequest(
            design=best,
            analysis_start=start.date(),
            analysis_end=end.date(),
            methods=list(methods),
            n_placebo_candidates=n_placebo_candidates,
        ),
    )
    out = []
    for m in ro.cells[0].methods:
        lift = next((e for e in m.effects if e.metric == "lift"), None)
        if lift is None or not math.isfinite(lift.estimate):
            continue
        out.append(
            Trial(scenario, seed, truth, m.method.value, lift.estimate, lift.ci_low, lift.ci_high)
        )
    return out


def summarise(trials: list[Trial]) -> list[dict]:
    rows = []
    keys = sorted(
        {(t.scenario, t.method) for t in trials}, key=lambda k: (SCENARIOS.index(k[0]), k[1])
    )
    for scenario, method in keys:
        ts = [t for t in trials if t.scenario == scenario and t.method == method]
        n = len(ts)
        cov = sum(t.covered for t in ts) / n
        se = math.sqrt(cov * (1 - cov) / n) if n else float("nan")
        err = np.array([t.estimate - t.truth for t in ts])
        scale = np.array([abs(t.truth) for t in ts])
        rows.append(
            {
                "scenario": scenario,
                "method": method,
                "n": n,
                "coverage": cov,
                "coverage_se": se,
                "mean_error": float(err.mean()),
                "rmse": float(np.sqrt((err**2).mean())),
                "mean_abs_truth": float(scale.mean()),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--methods", default=",".join(m.value for m in ALL_METHODS))
    ap.add_argument("--design-rank", type=int, default=1)
    ap.add_argument("--out", default="coverage.json")
    args = ap.parse_args()
    trials: list[Trial] = []
    t0 = time.perf_counter()
    for scenario in args.scenarios.split(","):
        for seed in range(args.seeds):
            trials += run_trial(
                scenario,
                seed,
                methods=tuple(GeoMethod(m) for m in args.methods.split(",")),
                design_rank=args.design_rank,
            )
    rows = summarise(trials)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / args.out).write_text(
        json.dumps(
            {
                "seeds": args.seeds,
                "design_rank": args.design_rank,
                "nominal": 0.9,
                "rows": rows,
                "seconds": time.perf_counter() - t0,
            },
            indent=1,
        )
    )
    print(
        f"Nominal 90% intervals, {args.seeds} seeds per scenario ({time.perf_counter() - t0:.0f} s)\n"
    )
    print("| scenario | method | coverage | ± se | mean error | RMSE | mean truth |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['scenario']} | {r['method']} | {r['coverage']:.3f} | {r['coverage_se']:.3f} | "
            f"{r['mean_error']:,.0f} | {r['rmse']:,.0f} | {r['mean_abs_truth']:,.0f} |"
        )


if __name__ == "__main__":
    main()
