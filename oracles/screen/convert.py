"""Turn the reference's recorded inputs into Caliper engine inputs."""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np

from oracles.screen.reference import cols_to_dict

EPOCH = dt.date(1970, 1, 1)


def numbers(x: Any) -> Any:
    """The engine's JSON writes non-finite floats as "inf", "-inf", "nan"."""
    if isinstance(x, str) and x in ("inf", "-inf", "nan"):
        return float(x)
    if isinstance(x, list):
        return [numbers(v) for v in x]
    if isinstance(x, dict):
        return {k: numbers(v) for k, v in x.items()}
    return x


def as_list(x: Any) -> list:
    if x is None:
        return []
    return list(x) if isinstance(x, list) else [x]


def day(s: str) -> int:
    return (dt.date.fromisoformat(s[:10]) - EPOCH).days


SIGN = {"default": "default", "positive": "positive", "negative": "negative"}


def screen_data(inputs: dict) -> dict:
    """ScreenData JSON from robyn_ref.R's `inputs` block."""
    mod = cols_to_dict(inputs["dt_mod"])
    prophet = as_list(inputs.get("prophet_vars"))
    context = as_list(inputs.get("context_vars"))
    paid = as_list(inputs["paid_media_selected"])
    organic = as_list(inputs.get("organic_vars"))
    csigns = as_list(inputs.get("context_signs")) or ["default"] * len(context)
    psigns = as_list(inputs.get("paid_media_signs")) or ["positive"] * len(paid)
    osigns = as_list(inputs.get("organic_signs")) or ["positive"] * len(organic)
    variables = []
    for name in prophet:
        variables.append(
            {"name": name, "role": "prophet", "sign": "default", "values": list(mod[name])}
        )
    for name, s in zip(context, csigns, strict=True):
        variables.append(
            {"name": name, "role": "context", "sign": SIGN[s], "values": list(mod[name])}
        )
    for name, s in zip(paid, psigns, strict=True):
        variables.append({"name": name, "role": "paid", "sign": SIGN[s], "values": list(mod[name])})
    for name, s in zip(organic, osigns, strict=True):
        variables.append(
            {"name": name, "role": "organic", "sign": SIGN[s], "values": list(mod[name])}
        )
    raw = cols_to_dict(inputs["dt_input"])
    spends = as_list(inputs["paid_media_spends"])
    days = [day(s) for s in mod["ds"]]
    return {
        "dep": list(mod["dep_var"]),
        "days": days,
        "day_interval": int(inputs["day_interval"]),
        "window": [int(inputs["window_start_which"]) - 1, int(inputs["window_end_which"]) - 1],
        "vars": variables,
        "spend": [list(np.asarray(raw[s], dtype=float)) for s in spends],
    }


def hyper(hset: dict, media: list[str], adstock: str) -> dict:
    out = []
    for m in media:
        h = {"alpha": hset[f"{m}_alphas"], "gamma": hset[f"{m}_gammas"]}
        if adstock == "geometric":
            h["theta"] = hset[f"{m}_thetas"]
        else:
            h["shape"] = hset[f"{m}_shapes"]
            h["scale"] = hset[f"{m}_scales"]
        out.append(h)
    return {"media": out, "lambda": hset["lambda"], "train_size": hset["train_size"]}


def studies(inputs: dict, media: list[str]) -> list[dict]:
    cal = inputs.get("calibration")
    if not cal:
        return []
    c = cols_to_dict(cal)
    out = []
    for i in range(len(c["liftAbs"])):
        chans = str(c["channel_selected"][i]).split("+")
        out.append(
            {
                "channels": [media.index(ch) for ch in chans],
                "start_day": day(c["liftStartDate"][i]),
                "end_day": day(c["liftEndDate"][i]),
                "lift_abs": float(c["liftAbs"][i]),
                "scope": str(c["calibration_scope"][i]),
            }
        )
    return out
