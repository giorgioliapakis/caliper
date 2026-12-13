"""Record reference diagnostics for the cases in recipes.py.

References: arviz-stats (primary) and, if Rscript with the `posterior`
package is available, R posterior (second). Needs the `oracle` dependency
group:

    uv run --group oracle python -m oracles.diag.generate_fixtures

R posterior is installed into a user library, e.g.
`Rscript -e 'install.packages("posterior")'`; set R_LIBS_USER if it isn't the
default one.

Writes oracles/fixtures/diag/<case>.json. Draws are not stored (except tiny
cases); the test regenerates them from the recipe and checks the SHA-256.
"""

from __future__ import annotations

import importlib.metadata as md
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from oracles.diag.recipes import CASES, digest, make_draws
from oracles.harness import save_reference

HERE = Path(__file__).parent
POSTERIOR_OUTPUTS = [
    "rhat",
    "rhat_split",
    "ess_bulk",
    "ess_tail",
    "ess_mean",
    "ess_q05",
    "ess_q50",
    "ess_q95",
    "mcse_mean",
    "mcse_sd",
    "mcse_q05",
    "mcse_q50",
    "mcse_q95",
    "mean",
    "sd",
    "q05",
    "q95",
]
INLINE_MAX = 64  # store draws inline for cases at most this big


def _floats(a) -> list[float]:
    return [float(v) for v in np.asarray(a, dtype=float).ravel()]


def arviz_outputs(x: np.ndarray) -> dict[str, list[float]]:
    from arviz_base import from_dict
    from arviz_stats import summary
    from arviz_stats.base import array_stats as a

    xp = np.moveaxis(x, -1, 0)  # (param, chain, draw)
    out = {
        "rhat": a.rhat(xp, method="rank"),
        "rhat_bulk": a.rhat(xp, method="z_scale"),
        "rhat_tail": a.rhat(xp, method="folded"),
        "rhat_split": a.rhat(xp, method="split"),
        "ess_bulk": a.ess(xp, method="bulk"),
        "ess_tail": a.ess(xp, method="tail", prob=(0.05, 0.95)),
        "ess_mean": a.ess(xp, method="mean"),
        "ess_q05": a.ess(xp, method="quantile", prob=0.05),
        "ess_q50": a.ess(xp, method="quantile", prob=0.5),
        "ess_q95": a.ess(xp, method="quantile", prob=0.95),
        "mcse_mean": a.mcse(xp, method="mean"),
        "mcse_sd": a.mcse(xp, method="sd"),
        "mcse_q05": a.mcse(xp, method="quantile", prob=0.05),
        "mcse_q50": a.mcse(xp, method="quantile", prob=0.5),
        "mcse_q95": a.mcse(xp, method="quantile", prob=0.95),
        # E-BFMI per chain, treating the first parameter as the energy
        "bfmi": a.bfmi(x[:, :, 0]),
    }
    out = {k: _floats(v) for k, v in out.items()}
    dt = from_dict({"posterior": {"x": x}})
    for kind in ("eti", "hdi"):
        s = summary(dt, ci_prob=0.9, ci_kind=kind, round_to="none")
        for col in s.columns:
            key = f"summary_{col}"
            if kind == "hdi" and not col.startswith("hdi"):
                continue
            out[key] = _floats(s[col].to_numpy(dtype=float))
    return out


def posterior_outputs(x: np.ndarray) -> tuple[dict[str, list[float]], str] | None:
    if "--no-posterior" in sys.argv:
        return None
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript not found; pass --no-posterior to skip the second reference")
    c, n, p = x.shape
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        np.ascontiguousarray(np.moveaxis(x, -1, 0), dtype="<f8").tofile(src)
        r = subprocess.run(
            [rscript, str(HERE / "posterior_ref.R"), str(src), str(p), str(c), str(n), str(dst)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(
                "posterior_ref.R failed (install posterior, or set R_LIBS_USER, or pass"
                f" --no-posterior):\n{r.stderr}"
            )
        vals = np.fromfile(dst, dtype="<f8").reshape(p, len(POSTERIOR_OUTPUTS))
        version = r.stdout.split()
    out = {k: _floats(vals[:, i]) for i, k in enumerate(POSTERIOR_OUTPUTS)}
    return out, f"posterior {version[0]} (R {version[1]}.{version[2]})"


def _same(a: float, b: float) -> bool:
    if np.isnan(a) and np.isnan(b):
        return True
    return bool(np.isclose(a, b, rtol=1e-9, atol=0.0))


# posterior output name -> arviz output name (same name unless listed)
POSTERIOR_TO_ARVIZ = {
    "mean": "summary_mean",
    "sd": "summary_sd",
    "q05": "summary_eti90_lb",
    "q95": "summary_eti90_ub",
}


def _skip_reason(xi: np.ndarray, quantity: str, a: float, p: float, recipe: dict) -> str:
    """Why posterior differs from arviz-stats for one parameter, or raise."""
    c, n = xi.shape
    if recipe.get("ill_conditioned"):
        return (
            "ill-conditioned raw values (sd/mean = 1e-12): R accumulates sums in long"
            " double, numpy in double, so results differ beyond 1e-9"
        )
    if quantity.startswith("rhat") and c < 2:
        return "arviz-stats needs 2 chains for R-hat; posterior splits a single chain"
    if n < 4 and np.isnan(a):
        return "arviz-stats returns NaN below 4 draws per chain; posterior computes"
    if np.isnan(p) and not np.isnan(a) and (not np.all(np.isfinite(xi)) or np.ptp(xi) == 0):
        return "posterior returns NA for constant or non-finite draws; arviz-stats computes"
    if quantity == "rhat" and n % 2 == 1:
        return "odd draws: posterior folds before splitting chains, arviz-stats after"
    if n // 2 <= 6:
        return (
            "very short chains: posterior stops Geyer's sequence one lag earlier"
            " (t < n - 5 vs arviz's t < n - 4) and returns NA below 3 draws per split chain"
        )
    raise AssertionError(f"unexplained arviz/posterior difference in {quantity}: {a} vs {p}")


def posterior_skips(
    x: np.ndarray, arviz: dict, post: dict, recipe: dict
) -> dict[str, dict[str, str]]:
    """Entries where posterior is documented to differ from arviz-stats.

    Returns {quantity: {param_index: reason}}. Rust follows arviz-stats; these
    entries aren't compared with posterior. Any other disagreement raises.
    """
    skips: dict[str, dict[str, str]] = {}
    for pq, p_vals in post.items():
        a_vals = arviz[POSTERIOR_TO_ARVIZ.get(pq, pq)]
        for i, (a, p) in enumerate(zip(a_vals, p_vals, strict=True)):
            if not _same(a, p):
                reason = _skip_reason(x[:, :, i], pq, a, p, recipe)
                skips.setdefault(pq, {})[str(i)] = reason
    return skips


def main() -> None:
    warnings.simplefilter("ignore")
    versions = {
        "name": "arviz-stats",
        "version": md.version("arviz-stats"),
        "arviz-base": md.version("arviz-base"),
        "numpy": np.__version__,
        "scipy": md.version("scipy"),
    }
    for recipe in CASES:
        x = make_draws(recipe)
        inputs = {
            "recipe": recipe,
            "shape": list(x.shape),
            "sha256": digest(x),
        }
        if x.size <= INLINE_MAX:
            inputs["draws"] = _floats(x)
        outputs: dict = {"arviz": arviz_outputs(x)}
        ref = dict(versions)
        post = posterior_outputs(x)
        if post is not None:
            outputs["posterior"], ref["second"] = post
            outputs["posterior_skip"] = posterior_skips(x, outputs["arviz"], post[0], recipe)
        path = save_reference("diag", recipe["name"], ref, inputs, outputs)
        skipped = ", ".join(outputs.get("posterior_skip", {})) or "-"
        print(f"{path.name:45s} posterior skips: {skipped}")


if __name__ == "__main__":
    main()
