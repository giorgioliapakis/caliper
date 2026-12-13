"""Calls into the Robyn reference app on Modal (adapters/modal_apps/robyn_reference_app.py).

Numbers cross as base64 little-endian float64 (`enc`/`dec`), so fixtures hold
exactly the doubles Robyn computed.
"""

from __future__ import annotations

import base64
import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "adapters" / "modal_apps" / "robyn_reference_app.py"


def enc(x: Any) -> str:
    return base64.b64encode(np.ascontiguousarray(x, dtype="<f8").tobytes()).decode()


def dec(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f8").copy()


def frame_cols(df) -> dict[str, dict]:
    """A pandas frame as robyn_ref.R's column format."""
    out: dict[str, dict] = {}
    for name in df.columns:
        col = df[name]
        if str(col.dtype).startswith("datetime") or name in ("DATE", "ds", "date"):
            out[name] = {"type": "date", "values": [str(v)[:10] for v in col]}
        elif col.dtype == object:
            out[name] = {"type": "str", "values": [str(v) for v in col]}
        else:
            out[name] = {"type": "f64", "b64": enc(col.to_numpy(dtype=float))}
    return out


def cols_to_dict(cols: dict[str, dict]) -> dict[str, Any]:
    """robyn_ref.R's column format back to numpy arrays / lists."""
    out: dict[str, Any] = {}
    for name, c in cols.items():
        out[name] = dec(c["b64"]) if c["type"] == "f64" else list(c["values"])
    return out


def _module():
    spec = importlib.util.spec_from_file_location("robyn_reference_app", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def call(payloads: Sequence[dict], *, search: bool = False) -> list[dict]:
    """Run payloads on Modal (in parallel) and return their outputs in order."""
    mod = _module()
    fn = mod.run_search if search else mod.run_small
    with mod.app.run():
        return list(fn.map(list(payloads)))
