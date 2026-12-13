"""Record Robyn 3.12.1 reference outputs for the screening oracles
(`oracles/test_screen.py`). Every case runs on Modal
(`adapters/modal_apps/robyn_reference_app.py`); nothing here is hand-written.

    uv run python -m oracles.screen.generate_fixtures [--only demo_geometric ...]

Cases:

- Robyn's own demo data (`dt_simulated_weekly`, Prophet trend/season/holiday
  with Robyn's German holidays, competitor sales and events as context,
  newsletter as organic media), in four configurations: geometric adstock
  with the demo's lift studies; exposure media (Facebook impressions, search
  clicks) with time-series validation; Weibull CDF and Weibull PDF with lift
  studies of both scopes; and an unconstrained intercept with sign
  constraints on the context variables and no zero-effect penalty.
- Caliper-generated worlds (`caliper_sim.worlds` presets, exported with
  `caliper-sim export` and prepared by `caliper.screen.data`), so Caliper's own
  data preparation is part of what is checked.
- Transforms on edge-case series, and glmnet on random ill-conditioned
  problems with limits, with and without an intercept.

Each fixed-hyperparameter set runs through Robyn's training loop
(`robyn_train` with `dt_hyper_fixed`) twice: as installed ("stock", glmnet's
default convergence) and with glmnet converging fully ("tight").
Hyperparameter sets are drawn uniformly inside the case's bounds from a fixed
numpy seed, plus edge sets at the bounds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from oracles.harness import FIXTURES
from oracles.screen.reference import call, enc

OUT = FIXTURES / "screen"
DEMO_MEDIA = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
DEMO_BOUNDS = {
    "facebook_S": {"thetas": [0, 0.3]},
    "print_S": {"thetas": [0.1, 0.4]},
    "tv_S": {"thetas": [0.3, 0.8]},
    "search_S": {"thetas": [0, 0.3]},
    "ooh_S": {"thetas": [0.1, 0.4]},
    "newsletter": {"thetas": [0.1, 0.4]},
}
# The demo's (commented) calibration_input, as Robyn's demo.R writes it.
DEMO_CALIBRATION = {
    "channel": ["facebook_S", "tv_S", "facebook_S+search_S", "newsletter"],
    "liftStartDate": ["2018-05-01", "2018-04-03", "2018-07-01", "2017-12-01"],
    "liftEndDate": ["2018-06-10", "2018-06-03", "2018-07-20", "2017-12-31"],
    "liftAbs": [400000.0, 300000.0, 700000.0, 200.0],
    "spend": [421000.0, 7100.0, 350000.0, 0.0],
    "confidence": [0.85, 0.8, 0.99, 0.95],
    "metric": ["revenue"] * 4,
    "calibration_scope": ["immediate"] * 4,
}


def _cols(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v[0], str) and k.endswith("Date"):
            out[k] = {"type": "date", "values": v}
        elif isinstance(v[0], str):
            out[k] = {"type": "str", "values": v}
        else:
            out[k] = {"type": "f64", "b64": enc(np.asarray(v, dtype=float))}
    return out


def _bounds(
    media, adstock, organic=("newsletter",), theta=None, shape=(0.0001, 2.0), scale=(0.0, 0.1)
):
    b = {}
    for m in [*media, *organic]:
        b[f"{m}_alphas"] = [0.5, 3.0]
        b[f"{m}_gammas"] = [0.3, 1.0]
        if adstock == "geometric":
            b[f"{m}_thetas"] = (theta or DEMO_BOUNDS)[m]["thetas"]
        else:
            b[f"{m}_shapes"] = list(shape)
            b[f"{m}_scales"] = list(scale)
    b["train_size"] = [0.5, 0.8]
    return b


def _sets(
    bounds: dict, media_names: list[str], n: int, seed: int, ts_validation: bool
) -> list[dict]:
    """n uniform draws inside the bounds, then edge sets at the bounds."""
    rng = np.random.default_rng(seed)
    keys = [k for k in bounds if k != "train_size"]
    sets = []
    for _ in range(n):
        s = {k: float(rng.uniform(*bounds[k])) for k in keys}
        s["lambda_hp"] = float(rng.uniform(0, 1))
        s["train_size"] = float(rng.uniform(0.5, 0.8)) if ts_validation else 1.0
        sets.append(s)
    for edge in (0, 1):
        s = {k: float(bounds[k][edge]) for k in keys}
        s["lambda_hp"] = [0.0005, 0.9995][edge]
        s["train_size"] = [0.5, 0.8][edge] if ts_validation else 1.0
        sets.append(s)
    # Robyn's hyperparameter names are sorted; rename the spend names to the
    # modelled (selected) names where they differ.
    out = []
    for s in sets:
        r = {}
        for k, v in s.items():
            for spend, sel in media_names:
                if k.startswith(spend + "_"):
                    k = sel + k[len(spend) :]
            r[k] = v
        out.append(r)
    return out


def demo_cases() -> dict[str, dict]:
    base = dict(
        data="dt_simulated_weekly",
        date_var="DATE",
        dep_var="revenue",
        dep_var_type="revenue",
        prophet_vars=["trend", "season", "holiday"],
        prophet_country="DE",
        use_robyn_holidays=True,
        context_vars=["competitor_sales_B", "events"],
        paid_media_spends=DEMO_MEDIA,
        paid_media_vars=DEMO_MEDIA,
        organic_vars=["newsletter"],
        window_start="2016-01-01",
        window_end="2018-12-31",
        intercept=True,
        intercept_sign="non_negative",
        rssd_zero_penalty=True,
        ts_validation=False,
    )
    same = [(m, m) for m in [*DEMO_MEDIA, "newsletter"]]
    cases = {}
    b = _bounds(DEMO_MEDIA, "geometric")
    cases["demo_geometric"] = {
        "config": {
            **base,
            "adstock": "geometric",
            "hyperparameters": b,
            "calibration": _cols(DEMO_CALIBRATION),
        },
        "hyper_sets": _sets(b, same, 6, 1, False),
    }
    expo = ["tv_S", "ooh_S", "print_S", "facebook_I", "search_clicks_P"]
    b = _bounds(DEMO_MEDIA, "geometric")
    cases["demo_exposure_tsval"] = {
        "config": {
            **base,
            "paid_media_vars": expo,
            "adstock": "geometric",
            "hyperparameters": b,
            "ts_validation": True,
        },
        "hyper_sets": _sets(
            b, [*zip(DEMO_MEDIA, expo, strict=True), ("newsletter", "newsletter")], 6, 2, True
        ),
    }
    cal = dict(DEMO_CALIBRATION)
    cal["calibration_scope"] = ["immediate", "total", "immediate", "total"]
    b = _bounds(DEMO_MEDIA, "weibull_cdf")
    cases["demo_weibull_cdf"] = {
        "config": {
            **base,
            "adstock": "weibull_cdf",
            "hyperparameters": b,
            "calibration": _cols(cal),
        },
        "hyper_sets": _sets(b, same, 6, 3, False),
    }
    b = _bounds(DEMO_MEDIA, "weibull_pdf", shape=(0.0001, 10.0))
    cases["demo_weibull_pdf"] = {
        "config": {
            **base,
            "adstock": "weibull_pdf",
            "hyperparameters": b,
            "calibration": _cols(DEMO_CALIBRATION),
        },
        "hyper_sets": _sets(b, same, 6, 4, False),
    }
    b = _bounds(DEMO_MEDIA, "geometric")
    cases["demo_unconstrained"] = {
        "config": {
            **base,
            "prophet_vars": ["trend", "season"],
            "context_signs": ["positive", "negative"],
            "adstock": "geometric",
            "hyperparameters": b,
            "intercept_sign": "unconstrained",
            "rssd_zero_penalty": False,
        },
        "hyper_sets": _sets(b, same, 6, 5, False),
    }
    return cases


def world_cases() -> dict[str, dict]:
    from oracles.screen.worlds import world_case

    return {name: world_case(name) for name in ("world_us_dtc", "world_au_brand")}


def transform_cases() -> list[dict]:
    rng = np.random.default_rng(11)
    n = 104
    smooth = 1000 * (1 + np.sin(np.arange(n) / 5.0)) * rng.uniform(0.5, 1.5, n)
    sparse = np.where(rng.uniform(size=n) < 0.6, 0.0, rng.lognormal(6, 1, n))
    flight = np.concatenate([np.zeros(20), np.full(10, 5000.0), np.zeros(n - 30)])
    series = {"smooth": smooth, "sparse": sparse, "flight": flight, "short": smooth[:7]}
    cases = []
    for name, x in series.items():
        for theta in (0.0, 0.1, 0.5, 0.9, 0.999):
            cases.append({"kind": "geometric", "series": name, "x": enc(x), "theta": theta})
        for kind in ("weibull_cdf", "weibull_pdf"):
            for shape in (0.0001, 0.5, 1.0, 2.0, 2.5, 9.0, 19.0):
                for scale in (0.0, 0.01, 0.05, 0.1, 0.5, 1.0):
                    cases.append(
                        {"kind": kind, "series": name, "x": enc(x), "shape": shape, "scale": scale}
                    )
        for alpha in (0.5, 1.0, 2.0, 3.0, 9.0):
            for gamma in (0.01, 0.3, 0.5, 1.0):
                cases.append(
                    {"kind": "hill", "series": name, "x": enc(x), "alpha": alpha, "gamma": gamma}
                )
                cases.append(
                    {
                        "kind": "hill_range_quantile",
                        "series": name,
                        "x": enc(x),
                        "alpha": alpha,
                        "gamma": gamma,
                    }
                )
        cases.append(
            {
                "kind": "hill",
                "series": name,
                "x": enc(x),
                "alpha": 2.0,
                "gamma": 0.4,
                "x_marginal": enc(x * 0.3),
            }
        )
    return cases


def glmnet_cases() -> list[dict]:
    rng = np.random.default_rng(12)
    cases = []
    for k in range(48):
        n = int(rng.choice([30, 80, 156]))
        p = int(rng.choice([3, 6, 12]))
        mix = rng.uniform(-0.5, 1.0, (p, p))
        scale = np.exp(rng.normal(0, 2, p))
        x = rng.normal(size=(n, p)) @ mix @ np.diag(scale) + rng.uniform(0, 5, p)
        if k % 6 == 5:
            x[:, 0] = 3.0  # a constant column
        y = x @ rng.normal(size=p) + rng.normal(size=n) * 2 + 5
        lower = np.where(rng.uniform(size=p) < 0.5, 0.0, -np.inf)
        upper = np.where(rng.uniform(size=p) < 0.2, 1.0, np.inf)
        upper = np.maximum(upper, lower)
        lam = float(np.exp(rng.uniform(-8, 3)) * np.std(y))
        cases.append(
            {
                "n": n,
                "p": p,
                "x": enc(x.T.reshape(-1)),  # R matrix(): column-major
                "y": enc(y),
                "lower": enc(lower),
                "upper": enc(upper),
                "lambda": lam,
                "intercept": bool(k % 3 != 0),
            }
        )
    return cases


def trim(result: dict) -> dict:
    """Drop what a fixture would only repeat: the training matrix (rebuilt
    from the recorded transforms) and, in the tight pass, the transforms
    (glmnet's convergence doesn't change them)."""
    for mode in ("stock", "tight"):
        for r in result.get(mode) or []:
            for k in ("x_train", "y_train"):
                r["refit"].pop(k, None)
            if mode == "tight":
                r.pop("transforms", None)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fixed = {**demo_cases()}
    want = set(args.only or [])
    if not want or want & {"world_us_dtc", "world_au_brand"}:
        fixed.update(world_cases())
    jobs, names = [], []
    for name, c in fixed.items():
        if want and name not in want:
            continue
        jobs.append({"task": "fixed", "tight": True, **c})
        names.append(name)
    if not want or "transforms" in want:
        jobs.append({"task": "transforms", "cases": transform_cases()})
        names.append("transforms")
    if not want or "glmnet" in want:
        jobs.append({"task": "glmnet", "cases": glmnet_cases()})
        names.append("glmnet")
    outs = call(jobs)
    for name, job, out in zip(names, jobs, outs, strict=True):
        body = {
            "reference": {
                "name": "Robyn",
                "version": out["versions"]["Robyn"],
                "versions": out["versions"],
            },
            "inputs": {k: v for k, v in job.items() if k != "task"},
            "outputs": trim(out["result"]) if job["task"] == "fixed" else out["result"],
        }
        (OUT / f"{name}.json").write_text(json.dumps(body, separators=(",", ":")))
        print(
            f"{name}: {Path(OUT / f'{name}.json').stat().st_size / 1e6:.2f} MB, {out['wall_seconds']:.1f} s"
        )


if __name__ == "__main__":
    main()
