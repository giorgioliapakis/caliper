"""The expectations atlas: world-unit records aggregated with Monte Carlo error (D220).

`build(records)` turns the stored records of a set (the frozen eval set for the
atlas) into tables:

- `scores`: one row per world x programme x arm x truth with every metric of
  `score.METRICS` (the raw material; written to `world_scores.parquet`);
- `cells`: the mean of each metric per world cell x programme x arm x truth,
  over all worlds and over worlds whose fit converged, with its Monte Carlo
  standard error (sd / sqrt(n); ratio estimators for false confidence);
- `value`: what a programme adds over no tests, as paired differences within
  each world (so world-to-world variation cancels), with standard errors;
- `tests`: one row per test run, and per-cell summaries: design and readout
  success, significance, coverage of the true iROAS, type S and type M errors,
  for every readout method;
- `convergence`, `realism`, `timing`.

Everything here is deterministic code; `readme()` writes the numbers into
sentences from templates, so no number in the atlas comes from an LLM.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from caliper_sim.lab import experiments
from caliper_sim.lab.grid import PROGRAMME_IDS, programme
from caliper_sim.lab.score import METRICS

RATE_METRICS = (
    "roi_close",
    "roi_coverage",
    "mroi_coverage",
    "direction",
    "move_correct",
    "top_correct",
)
KEYS = ("business_model", "profile", "variant")


SUBSETS = ("all", "converged", "mixed")

#: "Mixed": the chains agree (max R-hat <= 1.05, bulk ESS >= 100) even if the fit has
#: divergences or misses Caliper's stricter rule. Reported next to "converged" because
#: almost no default fit meets the strict rule (D223).
MIXED_RHAT, MIXED_ESS = 1.05, 100.0


def _mixed(f: dict) -> bool:
    r, e = f.get("rhat_max"), f.get("ess_bulk_min")
    return (
        f.get("status") == "ok"
        and r is not None
        and e is not None
        and r <= MIXED_RHAT
        and e >= MIXED_ESS
    )


def _flatten(records: Iterable[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, tests, worlds = [], [], []
    for r in records:
        if r.get("failed") or "programmes" not in r:
            continue
        t, w, f = r["task"], r["world"], r["fit"]
        base = {
            "key": r["key"],
            "business_model": t["business_model"],
            "profile": t["profile"],
            "variant": t["variant"],
            "index": t["index"],
            "seed": t["seed"],
            "fit_status": f.get("status"),
            "converged": bool(f.get("converged")),
            "mixed": _mixed(f),
        }
        worlds.append(
            {
                **base,
                **{
                    k: w.get(k)
                    for k in (
                        "kpi",
                        "kpi_type",
                        "n_geos",
                        "history_days",
                        "history_weeks",
                        "n_channels",
                        "n_national_channels",
                        "on_model_share",
                        "off_model_kind",
                    )
                },
                "rhat_max": f.get("rhat_max"),
                "ess_bulk_min": f.get("ess_bulk_min"),
                "divergences": f.get("divergences"),
                "fit_seconds": f.get("seconds"),
                "total_seconds": (r.get("timing") or {}).get("total"),
                "fit_reason": f.get("reason"),
                "n_test_candidates": len(r.get("test_candidates") or []),
            }
        )
        count_fit = (r.get("fits") or {}).get("count") or {}
        worlds[-1].update(
            count_status=count_fit.get("status"),
            count_converged=count_fit.get("converged"),
            count_rhat_max=count_fit.get("rhat_max"),
            count_seconds=count_fit.get("seconds"),
        )

        def arm_fit(arm: str, p: dict, count_fit=count_fit, f=f) -> dict | None:
            """The fit an arm's estimates come from: its own refit for count and
            calibrated, none for screen (no sampler), else the main fit."""
            if arm == "count":
                return count_fit
            if arm == "calibrated":
                return p.get("calibrated_info") or {}
            return f if arm != "screen" else None

        progs = list(r["programmes"].items())
        for name, sc in (r.get("scenarios") or {}).items():
            if "scores" in sc:
                progs.append((f"scenario:{name}", {**sc, "paired": sc.get("paired", False)}))
        for pid, p in progs:
            for arm, by_truth in p["scores"].items():
                af = arm_fit(arm, p)
                for truth, m in by_truth.items():
                    rows.append(
                        {
                            **base,
                            "programme": pid,
                            "arm": arm,
                            "truth": truth,
                            "paired": bool(p.get("paired", not pid.startswith("scenario:"))),
                            "n_run": p.get("n_run"),
                            "n_significant": p.get("n_significant"),
                            # Subsets filter each arm on the fit its estimates come
                            # from (screen has none, so it qualifies on its own).
                            "converged": True if af is None else bool(af.get("converged")),
                            "mixed": True if af is None else _mixed(af),
                            "main_converged": base["converged"],
                            "main_mixed": base["mixed"],
                            "arm_converged": None if af is None else af.get("converged"),
                            "arm_mixed": None if af is None else _mixed(af),
                            **{k: m.get(k) for k in (*METRICS, "n_channels")},
                        }
                    )
        for tid, x in (r.get("tests") or {}).items():
            row = {
                **base,
                "test": tid,
                "channel": x.get("channel"),
                "slot": x.get("slot"),
                "power": x.get("power"),
                "quality": x.get("quality"),
                "size_rank": x.get("rank_by_spend"),
                "n_candidates": x.get("n_candidates"),
                "ran": bool(x.get("ran")),
                "design_method": x.get("design_method"),
                "design_problem": x.get("design_problem"),
                "readout_problem": x.get("readout_problem"),
                "treated_share": x.get("treated_share"),
                "true_iroas": x.get("true_iroas"),
                "true_relative_lift": x.get("true_relative_lift"),
                "channel_roi": (r["truth"]["business"].get(x.get("channel")) or {}).get("roi"),
            }
            pm, _ = experiments.primary(x)
            row["primary_method"] = pm
            for m in experiments.METHODS:
                v = (x.get("methods") or {}).get(m) or {}
                row[f"{m}_iroas"] = v.get("iroas")
                row[f"{m}_lo"] = v.get("ci_low")
                row[f"{m}_hi"] = v.get("ci_high")
                row[f"{m}_sig"] = v.get("significant")
            tests.append(row)
    return pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(worlds)


def _mean_se(
    x: pd.Series, clusters: pd.Series | None = None
) -> tuple[float | None, float | None, int]:
    """Mean and Monte Carlo standard error. Units that share a world (several tests, or
    channels, of one simulated brand) aren't independent, so with `clusters` (the world
    key of each unit) the error is cluster-robust: the variance of per-world totals around
    the mean, the ratio estimator's. With one unit per world it is the usual SE."""
    v = pd.to_numeric(x, errors="coerce")
    ok = v.notna()
    if clusters is None:
        clusters = pd.Series(np.arange(len(v)), index=v.index)
    v, c = v[ok].to_numpy(float), clusters[ok].to_numpy()
    n = len(v)
    if n == 0:
        return None, None, 0
    mean = float(v.mean())
    _, inv = np.unique(c, return_inverse=True)
    g = int(inv.max()) + 1
    if g < 2:
        return mean, None, n
    tot = np.bincount(inv, weights=v, minlength=g)
    cnt = np.bincount(inv, minlength=g).astype(float)
    se = math.sqrt(g / (g - 1) * np.sum((tot - mean * cnt) ** 2)) / n
    return mean, float(se), n


def _median_se(x: pd.Series, clusters: pd.Series, n_boot: int = 200) -> tuple:
    """Median over worlds of a per-world value, with a bootstrap-by-world standard error
    (fixed seed, so the atlas is reproducible)."""
    v = pd.to_numeric(x, errors="coerce")
    ok = v.notna()
    if not ok.any():
        return None, None
    per = v[ok].groupby(clusters[ok].to_numpy()).mean().to_numpy(float)
    med = float(np.median(per))
    if len(per) < 3:
        return med, None
    rng = np.random.default_rng(0)
    boots = np.median(rng.choice(per, size=(n_boot, len(per)), replace=True), axis=1)
    return med, float(boots.std(ddof=1))


def _ratio_se(y: pd.Series, x: pd.Series) -> tuple[float | None, float | None]:
    """Ratio estimator sum(y)/sum(x) over worlds with its delta-method standard error."""
    m = pd.concat([y, x], axis=1).dropna().to_numpy(float)
    if len(m) == 0 or m[:, 1].sum() <= 0:
        return None, None
    yy, xx = m[:, 0], m[:, 1]
    r = yy.sum() / xx.sum()
    n = len(m)
    if n < 2:
        return float(r), None
    se = math.sqrt(np.sum((yy - r * xx) ** 2) / (n * (n - 1))) / xx.mean()
    return float(r), float(se)


def _summarise(g: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"n_worlds": int(g["key"].nunique())}
    for k in METRICS:
        if k in ("ready", "ready_wrong"):
            continue
        mean, se, n = _mean_se(g[k], g["key"])
        out[k] = mean
        out[f"{k}_se"] = se
        out[f"{k}_n"] = n
    # per world first, so channels of one brand count as one unit
    pw = g[["key", "ready_wrong", "ready"]].copy()
    pw[["ready_wrong", "ready"]] = pw[["ready_wrong", "ready"]].apply(
        pd.to_numeric, errors="coerce"
    )
    pw = pw.dropna().groupby("key")[["ready_wrong", "ready"]].sum()
    r, se = _ratio_se(pw["ready_wrong"], pw["ready"])
    out["roi_ape_median"], out["roi_ape_median_se"] = _median_se(g["roi_ape"], g["key"])
    out["false_confidence"], out["false_confidence_se"] = r, se
    rd = pd.to_numeric(g["ready"], errors="coerce") / pd.to_numeric(
        g["n_channels"], errors="coerce"
    ).replace(0, np.nan)
    out["ready_share"], out["ready_share_se"], _ = _mean_se(rd, g["key"])
    return out


def cells(scores: pd.DataFrame, by: tuple[str, ...] = KEYS) -> pd.DataFrame:
    rows = []
    group = [*by, "programme", "arm", "truth"]
    for subset in SUBSETS:
        df = scores if subset == "all" else scores[scores[subset]]
        if df.empty:
            continue
        for key, g in df.groupby(group, dropna=False):
            rows.append({**dict(zip(group, key, strict=True)), "subset": subset, **_summarise(g)})
    return pd.DataFrame(rows)


def value(
    scores: pd.DataFrame,
    by: tuple[str, ...] = KEYS,
    metrics: tuple[str, ...] = (
        "roi_ape",
        "roi_coverage",
        "direction",
        "move_correct",
        "rank_spearman",
        "move_regret",
    ),
) -> pd.DataFrame:
    """Paired: programme arm minus the same world's MMM with no tests. In the converged
    and mixed subsets a world counts only when both fits qualify: the arm's own (its
    refit for count and calibrated) and the no-test MMM's."""
    base = scores[(scores["programme"] == "none") & (scores["arm"] == "mmm")]
    base = base.set_index(["key", "truth"])
    rows = []
    sub = scores[(scores["programme"] != "none") & scores.get("paired", True)]
    for subset in SUBSETS:
        if subset == "all":
            df = sub
        else:
            both = base[subset].reindex(pd.MultiIndex.from_frame(sub[["key", "truth"]]))
            df = sub[sub[subset].to_numpy(bool) & both.fillna(False).to_numpy(bool)]
        for key, g in df.groupby([*by, "programme", "arm", "truth"], dropna=False):
            g = g.set_index(["key", "truth"])
            b = base[list(metrics)].reindex(g.index)
            row = {
                **dict(zip([*by, "programme", "arm", "truth"], key, strict=True)),
                "subset": subset,
                "n_worlds": len(g),
                "mean_tests_run": float(g["n_run"].mean()),
            }
            for m in metrics:
                d = pd.to_numeric(g[m], errors="coerce") - pd.to_numeric(b[m], errors="coerce")
                row[f"d_{m}"], row[f"d_{m}_se"], _ = _mean_se(
                    d, pd.Series(g.index.get_level_values("key"), index=g.index)
                )
            rows.append(row)
    return pd.DataFrame(rows)


def test_summary(
    tests: pd.DataFrame, by: tuple[str, ...] = ("business_model", "profile")
) -> pd.DataFrame:
    """Per cell x power x quality x size and method: how tests fare against their truth."""
    if tests.empty:
        return pd.DataFrame()
    t = tests.copy()
    t["size"] = np.where(t["size_rank"] <= np.ceil(t["n_candidates"] / 2), "big", "small")
    rows = []
    group = [*by, "power", "quality", "size"]
    for key, g in t.groupby(group, dropna=False):
        base = dict(zip(group, key, strict=True))
        n = len(g)
        row = {
            **base,
            "n_tests": n,
            "formal_design": float(
                (g["design_method"].isin(["tbr_design", "tbr_design_relaxed"])).mean()
            ),
            "ran": float(g["ran"].mean()),
        }
        for m in experiments.METHODS:
            ok = g[g["ran"] & g[f"{m}_iroas"].notna() & g["true_iroas"].notna()]
            k = len(ok)
            row[f"{m}_n"] = k
            if k == 0:
                continue
            est, tru = ok[f"{m}_iroas"].astype(float), ok["true_iroas"].astype(float)
            lo, hi = ok[f"{m}_lo"].astype(float), ok[f"{m}_hi"].astype(float)
            sig = ok[f"{m}_sig"].astype(bool)
            cov = (lo <= tru) & (tru <= hi)
            row[f"{m}_coverage"], row[f"{m}_coverage_se"], _ = _mean_se(
                cov.astype(float), ok["key"]
            )
            row[f"{m}_significant"], row[f"{m}_significant_se"], _ = _mean_se(
                sig.astype(float), ok["key"]
            )
            rel = (est - tru).abs() / tru.abs()
            row[f"{m}_median_rel_error"] = float(rel.median())
            s = ok[sig]
            if len(s):
                wrong = np.sign(s[f"{m}_iroas"].astype(float)) != np.sign(
                    s["true_iroas"].astype(float)
                )
                row[f"{m}_type_s"], row[f"{m}_type_s_se"], _ = _mean_se(
                    wrong.astype(float), s["key"]
                )
                ex = s[f"{m}_iroas"].astype(float).abs() / s["true_iroas"].astype(float).abs()
                row[f"{m}_type_m_median"] = float(ex.median())
                row[f"{m}_type_m_share_over_1_5"] = float((ex > 1.5).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def convergence(worlds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in worlds.groupby(list(KEYS)):
        fit = g[g["fit_status"] == "ok"]
        rows.append(
            {
                **dict(zip(KEYS, key, strict=True)),
                "n_worlds": len(g),
                "fit_refused": float((~g["fit_status"].isin(["ok", "too_slow"])).mean()),
                "too_slow": float((g["fit_status"] == "too_slow").mean()),
                "converged": float(fit["converged"].mean()) if len(fit) else None,
                "mixed": float(fit["mixed"].mean()) if len(fit) else None,
                "rhat_max_median": float(fit["rhat_max"].median()) if len(fit) else None,
                "divergences_median": float(fit["divergences"].median()) if len(fit) else None,
                "fit_seconds_median": float(fit["fit_seconds"].median()) if len(fit) else None,
                "total_seconds_median": float(g["total_seconds"].median()),
            }
        )
    return pd.DataFrame(rows)


def realism(records: Iterable[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        if r.get("failed") or not r.get("realism"):
            continue
        for name, c in r["realism"].items():
            rows.append(
                {
                    "business_model": r["task"]["business_model"],
                    "profile": r["task"]["profile"],
                    "check": name,
                    "basis": c.get("basis"),
                    "pass": bool(c.get("pass")),
                    "value": c.get("value"),
                    "lo": c.get("lo"),
                    "hi": c.get("hi"),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return (
        df.groupby(["business_model", "check", "basis"], dropna=False)
        .agg(
            n=("pass", "size"),
            pass_rate=("pass", "mean"),
            median=("value", "median"),
            lo=("lo", "first"),
            hi=("hi", "first"),
        )
        .reset_index()
    )


def build(records: list[dict]) -> dict[str, pd.DataFrame]:
    scores, tests, worlds = _flatten(records)
    out = {"scores": scores, "tests": tests, "worlds": worlds}
    if scores.empty:
        return out
    out["cells"] = cells(scores)
    out["cells_by_profile"] = cells(scores, by=("profile", "variant"))
    out["cells_by_model"] = cells(scores, by=("business_model", "variant"))
    out["cells_overall"] = cells(scores, by=("variant",))
    out["value"] = value(scores)
    out["value_by_profile"] = value(scores, by=("profile", "variant"))
    out["value_overall"] = value(scores, by=("variant",))
    out["value_by_model"] = value(scores, by=("business_model", "variant"))
    out["tests_summary"] = test_summary(tests)
    out["tests_overall"] = test_summary(tests, by=()) if not tests.empty else pd.DataFrame()
    out["convergence"] = convergence(worlds)
    out["realism"] = realism(records)
    out["scale_up"] = scale_up(records)
    return out


def scale_up(records: Iterable[dict]) -> dict[str, Any]:
    """The scale-up scenario over the worlds it ran on (D262): `scaleup.summarise` of
    each world's scenario record, with how many were skipped or too slow."""
    from caliper_sim.lab import scaleup

    recs, status, approach, errors = [], {}, {}, []
    for r in records:
        entry = (r.get("scenarios") or {}).get("scale_up")
        if entry is None:
            continue
        sc = entry.get("info") or {}
        # a scenario that raised has status "error" (older records: only "error")
        st = sc.get("status") or ("error" if "error" in entry else "unknown")
        status[st] = status.get(st, 0) + 1
        if st == "error":
            errors.append({"key": r.get("key"), "error": sc.get("error") or entry.get("error")})
        for name, a in (sc.get("approach_status") or {}).items():
            approach.setdefault(name, {})
            approach[name][a] = approach[name].get(a, 0) + 1
        if st == "ok" and sc.get("record"):
            recs.append(sc["record"])
    if not status:
        return {}
    return {
        "status": status,
        "approach_status": approach,
        "errors": errors[:20],
        **scaleup.summarise(recs),
    }


def programme_label(pid: str) -> str:
    if pid == "none":
        return "no tests"
    if pid.startswith("scenario:"):
        return f"scenario {pid.split(':', 1)[1]}"
    p = programme(pid)
    n = "1 test" if p.n_tests == 1 else f"{p.n_tests} tests"
    q = {"clean": "clean", "leaky": "leaky", "contaminated": "contaminated"}[p.quality]
    pw = "well powered" if p.power == "high" else "under powered"
    return f"{n}, {p.size} channels, {q}, {pw}"


__all__ = ["PROGRAMME_IDS", "build", "cells", "programme_label", "value"]
