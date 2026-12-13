"""Caliper's screening engine against a recorded Robyn fixture.

`fixed_quantities(fixture)` re-runs every fixed-hyperparameter set of a
fixture through `_caliper_engine` and pairs each quantity with Robyn's value:
{oracle name: [(label, caliper, robyn), ...]}. The oracle names are the
entries of `oracles/tolerances.toml`:

- screen_lambda: Robyn's lambda sequence and lambda_max;
- screen_transforms: the window design (adstocked and saturated media, as
  Robyn's `dt_modSaturated`), the saturated immediate and carryover parts,
  inflexions and inflations;
- screen_ridge: coefficients against Robyn as installed (glmnet's default
  convergence, emulated by Caliper's "glmnet" solver);
- screen_fit: everything computed from the fit: fitted values, the
  decomposition (per row and aggregated), R², NRMSE, DECOMP.RSSD, effect and
  spend shares, ROI, the lift comparison and MAPE.LIFT;
- screen_ridge_exact / screen_fit_exact: Caliper's "exact" solver against
  Robyn with glmnet converged fully (control thresh 1e-22).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

import _caliper_engine as engine
from oracles.screen.convert import as_list, day, hyper, numbers, screen_data, studies
from oracles.screen.reference import cols_to_dict, dec

STOCK = {"kind": "glmnet", "thresh": 1e-7, "maxit": 100000}
EXACT = {"kind": "exact"}

Pairs = list[tuple[str, Any, Any]]


def config(cfg: dict, solver: dict) -> dict:
    return {
        "adstock": cfg["adstock"],
        "intercept": bool(cfg.get("intercept", True)),
        "intercept_sign": cfg.get("intercept_sign", "non_negative"),
        "rssd_zero_penalty": bool(cfg.get("rssd_zero_penalty", True)),
        "ts_validation": bool(cfg.get("ts_validation", False)),
        "solver": solver,
    }


def _hyper(ref: dict, media: list[str], adstock: str) -> dict:
    """The hyperparameter set Robyn actually used (its result row)."""
    res = cols_to_dict(ref["result"])
    hset = {k: float(v[0]) for k, v in res.items() if isinstance(v, np.ndarray)}
    return hyper(hset, media, adstock)


def run(fixture: dict, mode: str) -> tuple[dict, list[dict], list[dict]]:
    """(prepared, [engine output per set], [Robyn output per set])."""
    out = fixture["outputs"]
    cfg = fixture["inputs"]["config"]
    inputs = out["inputs"]
    media = as_list(inputs["all_media"])
    data = screen_data(inputs)
    st = studies(inputs, media)
    c = config(cfg, STOCK if mode == "stock" else EXACT)
    args = (json.dumps(data), json.dumps(c), json.dumps(st))
    prep = json.loads(engine.screen_prepare(*args))
    refs = out[mode]
    hs = [_hyper(r, media, cfg["adstock"]) for r in refs]
    mine = numbers(json.loads(engine.screen_fit(*args, json.dumps(hs), True)))
    for m in mine:
        if "error" in m:
            raise AssertionError(m["error"])
    return prep, mine, refs


def _col(cols: dict, name: str) -> np.ndarray:
    return dec(cols[name]["b64"])


def fixed_quantities(fixture: dict) -> dict[str, Pairs]:
    out = fixture["outputs"]
    inputs = out["inputs"]
    media = as_list(inputs["all_media"])
    paid = as_list(inputs["paid_media_selected"])
    data = screen_data(inputs)
    names = [v["name"] for v in data["vars"]]
    p = len(names)
    q: dict[str, Pairs] = {
        k: []
        for k in (
            "screen_lambda",
            "screen_transforms",
            "screen_ridge",
            "screen_fit",
            "screen_ridge_exact",
            "screen_fit_exact",
        )
    }
    x = np.array([v["values"] for v in data["vars"]]).T
    q["screen_lambda"].append(
        ("lambda_seq", engine.screen_lambda_seq(x, np.array(data["dep"])), dec(out["lambda_seq"]))
    )
    for mode in ("stock", "tight"):
        if not out.get(mode):
            continue
        prep, mine, refs = run(fixture, mode)
        ridge = "screen_ridge" if mode == "stock" else "screen_ridge_exact"
        fit = "screen_fit" if mode == "stock" else "screen_fit_exact"
        if mode == "stock":
            q["screen_lambda"].append(("lambda_max", prep["lambda_max"], out["lambda_max"]))
        for k, (m, r) in enumerate(zip(mine, refs, strict=True)):
            tag = f"{mode}[{k}]"
            f = m["fit"]
            res = cols_to_dict(r["result"])
            if mode == "stock":
                tr = r["transforms"]
                sat = cols_to_dict(tr["dt_modSaturated"])
                xm = np.array(m["x"]).reshape(-1, p)
                for j, nm in enumerate(names):
                    q["screen_transforms"].append((f"{tag} x {nm}", xm[:, j], sat[nm]))
                imm = cols_to_dict(tr["immediate"])
                car = cols_to_dict(tr["carryover"])
                for i, nm in enumerate(media):
                    q["screen_transforms"].append(
                        (f"{tag} immediate {nm}", m["immediate"][i], imm[nm])
                    )
                    q["screen_transforms"].append(
                        (f"{tag} carryover {nm}", m["carryover"][i], car[nm])
                    )
                    q["screen_transforms"].append(
                        (f"{tag} inflexion {nm}", f["inflexions"][i], res[f"{nm}_inflexion"][0])
                    )
                    q["screen_transforms"].append(
                        (f"{tag} inflation {nm}", f["inflations"][i], res[f"{nm}_inflation"][0])
                    )
            rf = r["refit"]
            coefs = dec(rf["coefs"])
            q[ridge].append((f"{tag} coefs", [f["intercept"], *f["coefs"]], coefs))
            assert rf["coef_names"] == ["(Intercept)", *names], rf["coef_names"]
            q[fit].append((f"{tag} df_int", f["df_int"], rf["df_int"]))
            for key in (
                "rsq_train",
                "rsq_val",
                "rsq_test",
                "nrmse_train",
                "nrmse_val",
                "nrmse_test",
                "nrmse",
                "mape",
            ):
                q[fit].append((f"{tag} {key}", f[key], res[key][0]))
            q[fit].append((f"{tag} decomp.rssd", f["decomp_rssd"], res["decomp.rssd"][0]))
            dv = cols_to_dict(r["decomp_vec"])
            dm = np.array(m["decomp"]).reshape(-1, p + 1)
            q[fit].append((f"{tag} y_pred", dm.sum(axis=1), dv["y_pred"]))
            q[fit].append((f"{tag} decomp intercept", dm[:, 0], dv["intercept"]))
            for j, nm in enumerate(names):
                q[fit].append((f"{tag} decomp {nm}", dm[:, j + 1], dv[nm]))
            agg = cols_to_dict(r["agg"])
            assert list(agg["rn"]) == ["(Intercept)", *names]
            terms = f["decomp"]
            for key, mk in (
                ("xDecompAgg", "xdecomp_agg"),
                ("xDecompPerc", "xdecomp_perc"),
                ("xDecompMeanNon0", "xdecomp_mean_non0"),
                ("xDecompMeanNon0Perc", "xdecomp_mean_non0_perc"),
            ):
                q[fit].append((f"{tag} {key}", [t[mk] for t in terms], agg[key]))
            q[fit].append((f"{tag} pos", [float(t["pos"]) for t in terms], agg["pos"]))
            rows = [list(agg["rn"]).index(c) for c in paid]
            q[fit].append((f"{tag} effect_share", f["effect_share"], agg["effect_share"][rows]))
            q[fit].append((f"{tag} spend_share", f["spend_share"], agg["spend_share"][rows]))
            q[fit].append((f"{tag} total_spend", f["total_spend"], agg["total_spend"][rows]))
            q[fit].append((f"{tag} mean_spend", f["mean_spend"], agg["mean_spend"][rows]))
            roi = agg["xDecompAgg"][rows] / agg["total_spend"][rows]
            q[fit].append((f"{tag} roi_total", f["roi_total"], roi))
            if r.get("lift"):
                lift = cols_to_dict(r["lift"])
                for i, lr in enumerate(f["lift"]):
                    # Robyn's lift table: match the study by its dates and lift.
                    hit = [
                        h
                        for h in range(len(lift["liftAbs"]))
                        if day(str(lift["liftStart"][h])) == fixture_study(fixture, i)[0]
                        and lift["liftAbs"][h] == lr["lift_abs"]
                    ]
                    assert len(hit) == 1, (i, hit)
                    h = hit[0]
                    for key, mk in (
                        ("decompAbsScaled", "decomp_abs_scaled"),
                        ("decompAbsTotalScaled", "decomp_abs_total_scaled"),
                        ("calibrated_pct", "calibrated_pct"),
                        ("mape_lift", "mape_lift"),
                    ):
                        q[fit].append((f"{tag} lift[{i}] {key}", lr[mk], lift[key][h]))
                    q[fit].append(
                        (
                            f"{tag} lift[{i}] decompStart",
                            lr["decomp_start_day"],
                            day(str(lift["decompStart"][h])),
                        )
                    )
                    q[fit].append(
                        (
                            f"{tag} lift[{i}] decompEnd",
                            lr["decomp_end_day"],
                            day(str(lift["decompEnd"][h])),
                        )
                    )
    return {k: v for k, v in q.items() if v}


def fixture_study(fixture: dict, i: int) -> tuple[int, int]:
    st = studies(fixture["outputs"]["inputs"], as_list(fixture["outputs"]["inputs"]["all_media"]))
    return st[i]["start_day"], st[i]["end_day"]
