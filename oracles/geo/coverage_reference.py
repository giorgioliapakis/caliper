"""Truth check for the reference: meridian-geox's own A/A coverage.

The A/A scenario of `oracles.geo.coverage` (nothing changes, so the truth is
0), designed and read out by meridian-geox 1.0.1 instead of Caliper. Worlds
are simulated locally; each trial runs on Modal (`adapters/modal_apps/
geo_reference_app.py`), about 30 s of CPU each, or locally with `--local`
for a few seeds.

    uv run --group geo-oracle python -m oracles.geo.coverage_reference --seeds 60

Writes `data/cache/oracles/geo/coverage_reference.json` (DECISIONS D98).
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import time

import pandas as pd

from oracles.geo.coverage import (
    DESIGN_DAYS,
    MIN_R2,
    OUT,
    ROOT,
    TEST_DAYS,
    _frame,
    _world,
)


def _app():
    path = ROOT / "adapters" / "modal_apps" / "geo_reference_app.py"
    spec = importlib.util.spec_from_file_location("geo_reference_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _panels(seed: int) -> tuple[bytes, bytes, str, str]:
    config = _world("aa", seed)
    df = _frame(config, [])
    ref = pd.DataFrame({"date": df["date"], "location": df["geo"], "conversions": df["revenue"]})
    start = pd.Timestamp(config.start_date) + pd.Timedelta(days=DESIGN_DAYS)
    end = start + pd.Timedelta(days=TEST_DAYS - 1)
    pre = ref[ref["date"] < start]

    def pq(x: pd.DataFrame) -> bytes:
        buf = io.BytesIO()
        x.reset_index(drop=True).to_parquet(buf)
        return buf.getvalue()

    return pq(pre), pq(ref), str(start.date()), str(end.date())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--n-candidates", type=int, default=10_000)
    ap.add_argument("--n-placebo-candidates", type=int, default=20_000)
    ap.add_argument("--design-rank", type=int, default=1)
    ap.add_argument("--local", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    jobs = []
    for seed in range(args.seeds):
        pre, full, start, end = _panels(seed)
        params = {
            "seed": seed,
            "test_days": TEST_DAYS,
            "n_candidates": args.n_candidates,
            "n_placebo_candidates": args.n_placebo_candidates,
            "design_rank": args.design_rank,
            "min_r2": MIN_R2,
            "start": start,
            "end": end,
        }
        jobs.append((pre, full, params))
    mod = _app()
    if args.local:
        results = [mod.run_aa(*j) for j in jobs]
    else:
        with mod.app.run():
            results = list(mod.aa_trial.starmap(jobs))
    ok = [r for r in results if r["ok"]]
    covered = [r["ci_low"] <= 0.0 <= r["ci_high"] for r in ok]
    n = len(ok)
    cov = sum(covered) / n
    se = math.sqrt(cov * (1 - cov) / n)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage_reference.json").write_text(
        json.dumps(
            {
                "reference": "meridian-geox 1.0.1 (JAX float32, its default)",
                "scenario": "aa",
                "seeds": args.seeds,
                "design_rank": args.design_rank,
                "n": n,
                "coverage": cov,
                "coverage_se": se,
                "seconds": time.perf_counter() - t0,
                "trials": results,
            },
            indent=1,
        )
    )
    print(f"meridian-geox A/A coverage of 90% intervals: {cov:.3f} +/- {se:.3f} (n={n})")


if __name__ == "__main__":
    main()
