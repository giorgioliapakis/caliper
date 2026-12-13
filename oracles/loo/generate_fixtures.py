"""Record reference PSIS-LOO, comparison and weights for the cases in recipes.py.

References: arviz-stats 1.3.3 (primary; Apache-2.0, the code Caliper ports)
and R loo 2.10.1 (second; GPL-3, called as a black box through loo_ref.R).
Needs the `oracle` dependency group and Rscript with loo installed:

    R_LIBS_USER=~/Library/R/library uv run --group oracle python -m oracles.loo.generate_fixtures

Writes oracles/fixtures/loo/<case>.json. Log-likelihood arrays are not
stored; the test regenerates them from the recipe and checks the SHA-256.
Every value in a fixture comes from reference code.
"""

from __future__ import annotations

import importlib.metadata as md
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

from oracles.harness import save_reference
from oracles.loo.recipes import (
    COMPARE_CASES,
    LOO_CASES,
    WEIGHT_CASES,
    digest,
    make_log_lik,
    make_lpd,
)

HERE = Path(__file__).parent
#: arviz-stats compare's Bayesian-bootstrap draws: dirichlet.rvs(alpha=ones,
#: size=1000, random_state=124) (arviz_stats/loo/compare.py).
ARVIZ_BB = {"size": 1000, "random_state": 124}
R_BB = {"n": 20000, "seed": 20261016}
_R_VERSION: list[str] = []


def _floats(a) -> list[float]:
    return [float(v) for v in np.asarray(a, dtype=float).ravel()]


def _rscript() -> str:
    r = shutil.which("Rscript")
    if r is None:
        raise RuntimeError("Rscript not found (R loo is the second reference)")
    return r


def _run_r(*args: str) -> str:
    r = subprocess.run([_rscript(), str(HERE / "loo_ref.R"), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"loo_ref.R failed (install loo or set R_LIBS_USER):\n{r.stderr}")
    v = r.stdout.split()
    version = f"loo {v[0]} (R {v[1]}.{v[2]})"
    _R_VERSION[:] = [version]
    return version


def r_loo(ll: np.ndarray, r_eff: np.ndarray) -> tuple[dict, str]:
    c, n, m = ll.shape
    s = c * n
    with tempfile.TemporaryDirectory() as tmp:
        src, reff, dst = Path(tmp) / "ll.bin", Path(tmp) / "reff.bin", Path(tmp) / "out.bin"
        # (S, N) column-major == numpy (N, S) C order
        np.ascontiguousarray(ll.reshape(s, m).T, dtype="<f8").tofile(src)
        np.ascontiguousarray(r_eff, dtype="<f8").tofile(reff)
        version = _run_r("loo", str(src), str(s), str(m), str(c), str(reff), str(dst))
        v = np.fromfile(dst, dtype="<f8")
    est, rest = v[:6], v[6:].reshape(6, m)
    out = {
        "elpd_loo": float(est[0]),
        "se_elpd_loo": float(est[1]),
        "p_loo": float(est[2]),
        "se_p_loo": float(est[3]),
        "looic": float(est[4]),
        "se_looic": float(est[5]),
        "elpd_loo_i": _floats(rest[0]),
        "p_loo_i": _floats(rest[1]),
        "k_hat": _floats(rest[2]),
        "n_eff": _floats(rest[3]),
        "tail_len": _floats(rest[4]),
        "relative_eff": _floats(rest[5]),
    }
    return out, version


def r_weights(lpd: np.ndarray, bb_n: int, seed: int) -> dict:
    n, k = lpd.shape
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "lpd.bin", Path(tmp) / "out.bin"
        np.ascontiguousarray(lpd.T, dtype="<f8").tofile(src)  # column-major (N, K)
        _run_r("weights", str(src), str(n), str(k), str(bb_n), str(seed), str(dst))
        v = np.fromfile(dst, dtype="<f8").reshape(3, k)
    return {
        "stacking": _floats(v[0]),
        "pseudo_bma": _floats(v[1]),
        "pseudo_bma_plus": _floats(v[2]),
        "bb_n": bb_n,
        "seed": seed,
    }


def r_compare(lls: list[np.ndarray]) -> dict:
    k = len(lls)
    c, n, m = lls[0].shape
    s = c * n
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "ll.bin", Path(tmp) / "out.bin"
        np.concatenate(
            [np.ascontiguousarray(x.reshape(s, m).T, dtype="<f8").ravel() for x in lls]
        ).tofile(src)
        _run_r("compare", str(src), str(s), str(m), str(k), str(dst))
        v = np.fromfile(dst, dtype="<f8").reshape(4, k)
    return {
        "elpd_diff": _floats(v[0]),
        "se_diff": _floats(v[1]),
        "p_worse": _floats(v[2]),
        "stacking_loo_model_weights": _floats(v[3]),
    }


def arviz_pointwise(ll: np.ndarray, r_eff: np.ndarray) -> dict:
    """Per observation through arviz's array API (isolates the observations
    where arviz raises). k-hat NaN is arviz's own output."""
    from arviz_stats.base import array_stats

    c, n, m = ll.shape
    elpd, k, p, errors = [], [], [], {}
    for i in range(m):
        try:
            e_i, k_i, p_i = array_stats.loo(ll[:, :, i], r_eff=float(r_eff[i]))
            elpd.append(float(e_i))
            k.append(float(k_i))
            p.append(float(p_i))
        except ValueError as exc:
            elpd.append(float("nan"))
            k.append(float("nan"))
            p.append(float("nan"))
            errors[str(i)] = str(exc)
    out = {"elpd_loo_i": elpd, "k_hat": k, "p_loo_i": p, "errors": errors}
    if not errors:
        e, se, pl, lppd = array_stats.loo_summary(np.asarray(elpd), np.asarray(p))
        out.update(elpd_loo=float(e), se_elpd_loo=float(se), p_loo=float(pl), lppd=float(lppd))
    return out


def arviz_public_loo(ll: np.ndarray, r_eff: float):
    """arviz_stats.loo on a DataTree (the user-facing function)."""
    from arviz_base import from_dict
    from arviz_stats import loo

    dt = from_dict({"posterior": {"mu": ll[:, :, 0]}, "log_likelihood": {"y": ll}})
    return loo(dt, reff=r_eff, pointwise=True)


def _elpd_data(lpd_k: np.ndarray, n_samples: int):
    import xarray as xr
    from arviz_stats.utils import ELPDDataLOO

    n = len(lpd_k)
    return ELPDDataLOO(
        elpd=float(np.sum(lpd_k)),
        se=float(np.sqrt(n * np.var(lpd_k, ddof=1))) if n > 1 else 0.0,
        p=0.0,
        n_samples=n_samples,
        n_data_points=n,
        scale="log",
        warning=False,
        good_k=0.7,
        elpd_i=xr.DataArray(lpd_k, dims=["obs"]),
        pareto_k=xr.DataArray(np.zeros(n), dims=["obs"]),
    )


def arviz_compare(elpds: dict) -> dict:
    """arviz_stats.compare for each method; values in the input model order."""
    from arviz_stats import compare

    names = list(elpds)
    out: dict = {}
    for method in ("stacking", "BB-pseudo-BMA", "pseudo-BMA"):
        df = compare(elpds, method=method, round_to="none")
        key = method.lower().replace("-", "_")
        out[f"weight_{key}"] = [float(df.loc[n, "weight"]) for n in names]
        if method == "BB-pseudo-BMA":
            out["se_bb_pseudo_bma"] = [float(df.loc[n, "se"]) for n in names]
        if method == "stacking":
            out["elpd"] = [float(df.loc[n, "elpd"]) for n in names]
            out["elpd_diff"] = [float(df.loc[n, "elpd_diff"]) for n in names]
            out["dse"] = [float(df.loc[n, "dse"]) for n in names]
            out["p_worse"] = [float(df.loc[n, "p_worse"]) for n in names]
            out["rank"] = [int(df.loc[n, "rank"]) for n in names]
    return out


def arviz_stacking_objective(lpd: np.ndarray, w: list[float]) -> float:
    """The log score arviz's optimiser maximises, at arviz's weights."""
    return float(np.sum(np.log(np.exp(lpd) @ np.asarray(w))))


def loo_case(recipe: dict, versions: dict) -> Path:
    ll = make_log_lik(recipe)
    c, n, m = ll.shape
    inputs = {"recipe": recipe, "shape": list(ll.shape), "sha256": digest(ll)}
    if recipe["r_eff"] == "relative_eff":
        # R loo's relative_eff of exp(ll) is the input for both references
        first, _ = r_loo(ll, np.ones(m))
        r_eff = np.asarray(first["relative_eff"])
    else:
        r_eff = np.full(m, float(recipe["r_eff"]))
    inputs["r_eff"] = _floats(r_eff)
    outputs: dict = {"arviz": arviz_pointwise(ll, r_eff)}
    if recipe["r_eff"] != "relative_eff" and not outputs["arviz"]["errors"]:
        res = arviz_public_loo(ll, float(r_eff[0]))
        pub = {
            "elpd": float(res.elpd),
            "se": float(res.se),
            "p": float(res.p),
            "good_k": float(res.good_k),
            "warning": bool(res.warning),
            "elpd_i": _floats(res.elpd_i.values),
            "pareto_k": _floats(res.pareto_k.values),
        }
        # the public function and the array API agree exactly
        assert np.allclose(
            pub["elpd_i"], outputs["arviz"]["elpd_loo_i"], rtol=1e-14, atol=0, equal_nan=True
        )
        outputs["arviz_public"] = pub
    outputs["loo"], ref_second = r_loo(ll, r_eff)
    ref = dict(versions, second=ref_second)
    return save_reference("loo", f"loo_{recipe['name']}", ref, inputs, outputs)


def compare_case(case: dict, versions: dict) -> Path:
    lls = [make_log_lik(r) for r in case["models"]]
    names = [r["name"] for r in case["models"]]
    inputs = {
        "models": case["models"],
        "shape": list(lls[0].shape),
        "sha256": [digest(x) for x in lls],
    }
    elpds = {n: arviz_public_loo(x, 1.0) for n, x in zip(names, lls, strict=True)}
    arv = arviz_compare(elpds)
    arv["elpd_i"] = [_floats(e.elpd_i.values) for e in elpds.values()]
    lpd_arviz = np.stack([np.asarray(v) for v in arv["elpd_i"]], axis=1)
    arv["stacking_log_score"] = arviz_stacking_objective(lpd_arviz, arv["weight_stacking"])
    loos = [r_loo(x, np.ones(x.shape[2]))[0] for x in lls]
    lpd_r = np.stack([np.asarray(r["elpd_loo_i"]) for r in loos], axis=1)
    rr = r_compare(lls)
    rr["elpd_i"] = [r["elpd_loo_i"] for r in loos]
    rr.update(r_weights(lpd_r, R_BB["n"], R_BB["seed"]))
    outputs = {"arviz": arv, "loo": rr}
    ref = dict(versions, second=_R_VERSION[0])
    return save_reference("loo", f"compare_{case['name']}", ref, inputs, outputs)


def weights_case(case: dict, versions: dict) -> Path:
    lpd = make_lpd(case)
    n, k = lpd.shape
    names = [f"m{j + 1}" for j in range(k)]
    elpds = {nm: _elpd_data(lpd[:, j], 4000) for j, nm in enumerate(names)}
    arv = arviz_compare(elpds)
    arv["stacking_log_score"] = arviz_stacking_objective(lpd, arv["weight_stacking"])
    rr = r_weights(lpd, R_BB["n"], R_BB["seed"])
    inputs = {"case": case, "shape": [n, k], "sha256": digest(lpd)}
    ref = dict(versions, second=_R_VERSION[0])
    return save_reference("loo", f"weights_{case['name']}", ref, inputs, {"arviz": arv, "loo": rr})


def main() -> None:
    warnings.simplefilter("ignore")
    versions = {
        "name": "arviz-stats",
        "version": md.version("arviz-stats"),
        "arviz-base": md.version("arviz-base"),
        "numpy": np.__version__,
        "scipy": md.version("scipy"),
    }
    for recipe in LOO_CASES:
        print(loo_case(recipe, versions).name)
    for case in COMPARE_CASES:
        print(compare_case(case, versions).name)
    for case in WEIGHT_CASES:
        print(weights_case(case, versions).name)


if __name__ == "__main__":
    main()
