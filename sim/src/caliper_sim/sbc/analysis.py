"""From stored SBC runs and brand-shaped records to compact, plain-English summaries.

Exact SBC and the brand-shaped check use the same rank tests (`caliper_sbc`), but they
answer different questions and are never pooled: exact SBC asks whether the model's
posterior is calibrated when the model is right; the brand-shaped check asks how the
posterior does on the lab's worlds, which the model doesn't match.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from caliper_sim.sbc.brand import N_POST


def _engine():
    import _caliper_engine

    return _caliper_engine


def _analyze(quantities: list[dict[str, Any]], n_values: int, alpha: float) -> dict[str, Any]:
    opts = {"alpha": alpha, "ecdf_sims": 10_000, "seed": 20261022}
    return json.loads(_engine().sbc_analyze(json.dumps(quantities), n_values, json.dumps(opts)))


def display(name: str, channels: list[str]) -> str:
    head, _, idx = name.partition(".")
    if head in ("roi_m", "mroi", "alpha_m", "ec_m", "eta_m", "roi") and idx.isdigit():
        i = int(idx) - 1
        if 0 <= i < len(channels):
            return f"{name} ({channels[i]})"
    return name


def _cov(q: dict[str, Any], level: float) -> dict[str, float] | None:
    for c in q["coverage"]:
        if abs(c["level"] - level) < 1e-9:
            return {k: c[k] for k in ("observed", "low", "high", "expected")}
    return None


def _band_for(bands: list[dict[str, Any]], n: int) -> dict[str, Any] | None:
    """The ECDF band for a quantity's own number of ranks (they differ when some
    replicates are inconclusive)."""
    b = next((b for b in bands if b["n"] == n), None)
    return None if b is None else {k: b[k] for k in ("n", "gamma", "expected", "lower", "upper")}


def _brief(
    q: dict[str, Any], channels: list[str], bands: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "name": q["name"],
        "display": display(q["name"], channels),
        "group": q["group"],
        "n": q["n"],
        "n_inconclusive": q.get("n_inconclusive", 0),
        "verdict": q["verdict"],
        "flagged": q["flagged"],
        "p_adjusted": q["p_adjusted"],
        "ecdf_p": q["ecdf"]["p_value"],
        "chi2_p": q["chi_square"]["p_value"],
        "mean_rank": q["moments"]["mean_rank"],
        "bias_z": q["moments"]["bias_z"],
        "spread_ratio": q["moments"]["spread_ratio"],
        "dispersion_z": q["moments"]["dispersion_z"],
        "coverage_50": _cov(q, 0.5),
        "coverage_90": _cov(q, 0.9),
        "contraction": q["contraction"],
        "summary": q["summary"],
        "ecdf_diff": q["ecdf"]["diff"],
        "band": _band_for(bands or [], q["n"]),
    }


def _is_headline(name: str) -> bool:
    head = name.split(".")[0]
    return head in ("roi_m", "roi", "mroi", "alpha_m", "ec_m", "sigma", "dispersion") or name in (
        "baseline",
        "log_lik",
        "log_joint",
    )


def conclusive(r: dict[str, Any], j: int, n_post: int) -> bool:
    """Whether replicate `r`'s rank of quantity `j` counts (D340). Runs since D340 record
    it (bulk ESS at least the ranked draws, and retained draws without lag-1
    autocorrelation); for runs cached before, the recorded bulk ESS decides alone."""
    if "conclusive" in r:
        return bool(r["conclusive"][j])
    e = r["ess_bulk"][j]
    return e is not None and bool(np.isfinite(e)) and e >= n_post


def exact_quantities(
    run: dict[str, Any],
    reps: list[dict[str, Any]],
    only_headline: bool = False,
    rule: bool = True,
) -> list[dict[str, Any]]:
    """Each quantity's ranks for the analysis. With `rule`, only conclusive ranks count
    and the rest are passed as `n_inconclusive`; without it, every rank (the rule before
    D340, kept to show what it changes)."""
    n_post = run["settings"]["n_post"]
    out = []
    for j, name in enumerate(run["names"]):
        if only_headline and not _is_headline(name):
            continue
        truth = np.array([r["truth"][j] for r in reps])
        logv = [r.get("post_var_log", [None] * len(r["truth"]))[j] for r in reps]
        # replicates with a log-scale variance (runs cached before it was recorded have
        # some without; their ranks are unchanged, D334)
        has = np.array([v is not None and np.isfinite(v) for v in logv], dtype=bool)
        if has.sum() > 1 and has.mean() >= 0.5 and (truth > 0).all():
            # positive quantities: contraction on the log scale (robust to heavy tails)
            lv = np.array([v for v, h in zip(logv, has, strict=True) if h], dtype=float)
            pv, v0 = float(lv.mean()), float(np.var(np.log(truth[has]), ddof=1))
        else:
            # a replicate can have a non-finite posterior moment (e.g. a -inf log joint
            # draw); its rank is still defined, so only the variance skips it
            fv = _fin(r["post_var"][j] for r in reps)
            pv = float(np.mean(fv)) if fv else float("nan")
            v0 = float(np.var(truth, ddof=1)) if len(truth) > 1 else None
        ok = [conclusive(r, j, n_post) or not rule for r in reps]
        out.append(
            {
                "name": name,
                "ranks": [int(r["ranks"][j]) for r, k in zip(reps, ok, strict=True) if k],
                "mean_post_var": pv,
                "prior_var": v0,
                "n_inconclusive": len(ok) - sum(ok),
            }
        )
    return out


def _fin(xs) -> list[float]:
    return [float(x) for x in xs if x is not None and np.isfinite(x)]


def _sampler_health(run: dict[str, Any], reps: list[dict[str, Any]]) -> dict[str, Any]:
    n_post = run["settings"]["n_post"]
    head = [j for j, n in enumerate(run["names"]) if _is_headline(n)]
    sec = [r["seconds"] for r in reps]
    div = [r["divergences"] for r in reps]
    rhat = [max(_fin(r["rhat"][j] for j in head), default=float("nan")) for r in reps]
    ess = [min(_fin(r["ess_bulk"][j] for j in head), default=float("nan")) for r in reps]
    all_rhat = [max(_fin(r["rhat"]), default=float("nan")) for r in reps]
    return {
        "seconds_per_fit_median": float(np.median(sec)) if sec else None,
        "seconds_per_fit_mean": float(np.mean(sec)) if sec else None,
        "gradients_per_fit_median": float(np.median([r["n_gradients"] for r in reps]))
        if reps
        else None,
        "share_with_divergences": float(np.mean([d > 0 for d in div])) if div else None,
        "divergences_median": float(np.median(div)) if div else None,
        "share_headline_rhat_over_1_01": float(np.mean([x > 1.01 for x in rhat])) if rhat else None,
        "share_any_rhat_over_1_01": float(np.mean([x > 1.01 for x in all_rhat]))
        if all_rhat
        else None,
        "share_headline_ess_below_n_post": float(np.mean([x < n_post for x in ess]))
        if ess
        else None,
        "headline_ess_bulk_median": float(np.median(ess)) if ess else None,
    }


def summarise_exact(run: dict[str, Any], alpha: float = 0.05) -> dict[str, Any]:
    """The compact summary of an exact SBC run: per-quantity verdicts (headline family
    in full, the rest counted), sampler health, and the same analysis restricted to
    replicates whose fit converged (a diagnostic: conditioning on convergence can bias
    SBC, so the full set is the result)."""
    reps = [r for r in run["replicates"] if r["status"] == "ok"]
    failed = [r for r in run["replicates"] if r["status"] != "ok"]
    n_values = run["settings"]["n_post"] + 1
    out: dict[str, Any] = {
        "kind": "exact",
        "exact_sbc": True,
        "name": run["name"],
        "design": run["design"],
        "design_label": run["design_label"],
        "channels": run["channels"],
        "prior_set": run["prior_set"],
        "settings": run["settings"],
        "seed": run["seed"],
        "sbc_version": run["sbc_version"],
        "n_replicates": len(run["replicates"]),
        "n_ok": len(reps),
        "n_failed": len(failed),
        "failures": sorted({(r.get("error") or "")[:160] for r in failed})[:5],
        "platforms": sorted({r.get("platform", "?") for r in run["replicates"]}),
    }
    if len(reps) < 2:
        out["summary"] = ["Too few replicates ran to analyse."]
        return out
    rep = _analyze(exact_quantities(run, reps), n_values, alpha)
    qs = rep["quantities"]
    head = [_brief(q, run["channels"], rep["bands"]) for q in qs if _is_headline(q["name"])]
    rest = [q for q in qs if not _is_headline(q["name"])]
    out["headline"] = head
    out["others"] = {
        "n": len(rest),
        "n_flagged": sum(q["flagged"] for q in rest),
        "n_inconclusive": sum(q["verdict"] == "inconclusive" for q in rest),
        "flagged": [
            {"name": q["name"], "verdict": q["verdict"], "p_adjusted": q["p_adjusted"]}
            for q in sorted(rest, key=lambda q: q["p_adjusted"])
            if q["flagged"]
        ][:15],
        "by_group": _by_group(rest),
    }
    out["summary"] = rep["summary"]
    out["inconclusive_rule"] = (
        "recorded per replicate (bulk ESS >= ranked draws, lag-1 check on retained draws)"
        if all("conclusive" in r for r in reps)
        else "bulk ESS >= ranked draws (recorded ESS; the run predates the lag-1 check)"
    )
    # what the rule changes: the same analysis over every rank, as before D340
    old = _analyze(exact_quantities(run, reps, only_headline=True, rule=False), n_values, alpha)
    old_v = {q["name"]: q["verdict"] for q in old["quantities"]}
    out["verdict_changes"] = [
        {
            "name": h["name"],
            "display": h["display"],
            "all_ranks": old_v.get(h["name"]),
            "now": h["verdict"],
        }
        for h in head
        if old_v.get(h["name"]) != h["verdict"]
    ]
    out["sampler"] = _sampler_health(run, reps)
    good = [r for r in reps if r["divergences"] == 0 and max(_fin(r["rhat"]), default=1.0) <= 1.01]
    out["converged_only"] = {"n": len(good)}
    if len(good) >= 20:
        rc = _analyze(exact_quantities(run, good, only_headline=True), n_values, alpha)
        out["converged_only"]["headline"] = [
            {k: v for k, v in _brief(q, run["channels"]).items() if k not in ("ecdf_diff", "band")}
            for q in rc["quantities"]
        ]
    return out


def _by_group(qs: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    g: dict[str, dict[str, int]] = {}
    for q in qs:
        e = g.setdefault(q["group"], {"n": 0, "flagged": 0})
        e["n"] += 1
        e["flagged"] += int(q["flagged"])
    return g


def summarise_brand(
    records: list[dict[str, Any]], alpha: float = 0.05, n_post: int = N_POST
) -> dict[str, Any]:
    """Ranks of the true ROI and mROI within Caliper's posterior on lab worlds, pooled
    over channels: overall, by business model and by data profile. Not SBC (the truth
    is not drawn from the model's prior); read as a calibration check."""
    ok = [r for r in records if r.get("status") == "ok"]
    out: dict[str, Any] = {
        "kind": "brand",
        "exact_sbc": False,
        "n_worlds": len(records),
        "n_ok": len(ok),
        "status_counts": _counts([r.get("status", "?") for r in records]),
        "n_post": n_post,
    }
    rows = [(r["task"], c) for r in ok for c in r.get("channels", [])]
    out["n_channels"] = len(rows)
    conv = [r for r in ok if (r.get("fit") or {}).get("converged")]
    out["share_converged"] = len(conv) / len(ok) if ok else None

    groups: dict[str, list[tuple[dict, dict]]] = {"all": rows}
    for t, c in rows:
        groups.setdefault(f"bm:{t['business_model']}", []).append((t, c))
        groups.setdefault(f"profile:{t['profile']}", []).append((t, c))
        groups.setdefault(f"variant:{t['variant']}", []).append((t, c))
    conv_keys = {json.dumps(r["task"], sort_keys=True) for r in conv}
    groups["converged"] = [(t, c) for t, c in rows if json.dumps(t, sort_keys=True) in conv_keys]
    res = {}
    for what in ("roi", "mroi"):
        qs = []
        for gname, items in groups.items():
            ranks = [c[what]["rank"] for _, c in items if what in c]
            if len(ranks) >= 2:
                qs.append({"name": f"{what}.{gname}", "ranks": ranks})
        if not qs:
            continue
        rep = _analyze(qs, n_post + 1, alpha)  # point estimates and ECDF shape only
        rows_out = []
        for k, q in enumerate(rep["quantities"]):
            gname = q["name"].split(".", 1)[1]
            cl = cluster_stats(groups[gname], what, n_post, seed=1000 * k + len(what))
            rows_out.append(
                {
                    "group": gname,
                    "n": q["n"],
                    **cl,
                    "ecdf_diff": q["ecdf"]["diff"],
                }
            )
        _holm_brand(rows_out, alpha)
        res[what] = rows_out
    out["groups"] = res
    out["summary"] = _brand_summary(out)
    return out


#: Bootstrap resamples of whole worlds for the brand-shaped intervals.
N_BOOT = 2000
#: Fewer worlds than this and cluster-robust tests can't be trusted: no verdict.
MIN_WORLDS = 10


def cluster_key(task: dict[str, Any]) -> tuple[str, str, int]:
    """The world a channel belongs to. A world's sampled and off-model variants share
    their draws (the off-model one modifies the sampled config), so they are one
    cluster; different business models or profiles draw independently (D340)."""
    return (task["business_model"], task["profile"], int(task["seed"]))


def _inside(u: np.ndarray, level: float) -> np.ndarray:
    lo, hi = (1 - level) / 2, (1 + level) / 2
    return (u >= lo - 1e-12) & (u <= hi + 1e-12)


def _cr_z(x: np.ndarray, cid: np.ndarray, null: float) -> float:
    """Cluster-robust z of mean(x) against `null` (CR0: residuals summed by cluster).
    With no spread at all (SE 0) a mean off the null is infinitely far from it, never a
    pass, and a mean on the null is untestable (NaN, so inconclusive), never a pass either."""
    n = len(x)
    if n == 0:
        return float("nan")
    r = x - x.mean()
    sums = np.bincount(cid, weights=r)
    se = float(np.sqrt((sums**2).sum())) / n
    d = float(x.mean() - null)
    if not np.isfinite(se) or not np.isfinite(d):
        return float("nan")
    if se > 0:
        return d / se
    return float("nan") if abs(d) < 1e-12 else float(np.copysign(np.inf, d))


def _p2(z: float) -> float:
    from math import erfc, sqrt

    if np.isnan(z):
        return float("nan")
    return 0.0 if np.isinf(z) else erfc(abs(z) / sqrt(2))


def cluster_stats(
    items: list[tuple[dict, dict]], what: str, n_post: int, seed: int = 0, n_boot: int = N_BOOT
) -> dict[str, Any]:
    """Coverage, rank moments, z spread and relative error of `what` over channels, with
    95% intervals from a bootstrap of whole worlds and cluster-robust tests: channels of
    one world (and its off-model variant) are not independent replicates (D340)."""
    rows = [(cluster_key(t), c[what]) for t, c in items if what in c]
    keys = sorted({k for k, _ in rows})
    idx = {k: i for i, k in enumerate(keys)}
    cid = np.array([idx[k] for k, _ in rows])
    u = np.array([q["rank"] for _, q in rows], dtype=float) / n_post
    z = np.array([(q["truth"] - q["mean"]) / q["sd"] if q["sd"] > 0 else np.nan for _, q in rows])
    rel = np.array([q["mean"] / q["truth"] - 1 if q["truth"] > 0 else np.nan for _, q in rows])
    grid = np.arange(n_post + 1) / n_post
    v = float(np.mean((grid - 0.5) ** 2))
    exp90, exp50 = float(_inside(grid, 0.9).mean()), float(_inside(grid, 0.5).mean())

    def stats(sel: np.ndarray) -> np.ndarray:
        uu, zz, rr = u[sel], z[sel], rel[sel]
        zf, rf = zz[np.isfinite(zz)], rr[np.isfinite(rr)]
        return np.array([
            _inside(uu, 0.9).mean(), _inside(uu, 0.5).mean(), uu.mean(),
            np.mean((uu - 0.5) ** 2) / v,
            np.std(zf, ddof=1) if len(zf) > 1 else np.nan,
            np.median(rf) if len(rf) else np.nan,
        ])  # fmt: skip

    point = stats(np.arange(len(u)))
    members = [np.flatnonzero(cid == i) for i in range(len(keys))]
    rng = np.random.default_rng(seed)
    boots = np.array([
        stats(np.concatenate([members[i] for i in rng.integers(0, len(keys), len(keys))]))
        for _ in range(n_boot)
    ])  # fmt: skip
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    ci = lambda j: {"low": float(lo[j]), "high": float(hi[j])}  # noqa: E731
    bias_z = _cr_z(u, cid, 0.5)
    disp_z = _cr_z((u - 0.5) ** 2, cid, v)
    cov_z = _cr_z(_inside(u, 0.9).astype(float), cid, exp90)
    p = {"bias": _p2(bias_z), "dispersion": _p2(disp_z), "coverage_90": _p2(cov_z)}
    finite = [x for x in p.values() if np.isfinite(x)]
    # any test that couldn't be computed makes the group inconclusive, never a pass
    return {
        "n_worlds": len(keys),
        "mean_rank": float(point[2]), "mean_rank_ci": ci(2),
        "spread_ratio": float(point[3]), "spread_ratio_ci": ci(3),
        "coverage_90": {"observed": float(point[0]), **ci(0), "expected": exp90},
        "coverage_50": {"observed": float(point[1]), **ci(1), "expected": exp50},
        "z_sd": None if np.isnan(point[4]) else float(point[4]), "z_sd_ci": ci(4),
        "z_mean": float(np.nanmean(z)) if np.isfinite(z).any() else None,
        "median_relative_error": None if np.isnan(point[5]) else float(point[5]),
        "median_relative_error_ci": ci(5),
        "bias_z": bias_z, "dispersion_z": disp_z, "coverage_z": cov_z, "p": p,
        "p_combined": min(1.0, len(p) * min(finite)) if len(finite) == len(p) else float("nan"),
        "ci_method": f"bootstrap of {len(keys)} worlds ({n_boot} resamples); cluster-robust z-tests",
    }  # fmt: skip


def _holm_brand(rows: list[dict[str, Any]], alpha: float) -> None:
    """Holm over the groups' combined p-values, then a verdict from the cluster-robust
    z-tests (the same reading as the exact SBC verdicts)."""
    testable = [i for i, r in enumerate(rows) if np.isfinite(r["p_combined"])]
    ps = [rows[i]["p_combined"] for i in testable]
    adj = [float("nan")] * len(rows)
    run = 0.0
    for k, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - k) * ps[j]))
        adj[testable[j]] = run
    for r, a in zip(rows, adj, strict=True):
        r["p_adjusted"] = a
        r["flagged"] = bool(a < alpha) and r["n_worlds"] >= MIN_WORLDS
        if r["n_worlds"] < MIN_WORLDS:
            r["verdict"] = "too_few"
            continue
        if not np.isfinite(a):
            r["verdict"] = "inconclusive"  # a test couldn't be computed: not a pass
            continue
        if not r["flagged"]:
            r["verdict"] = "calibrated"
            continue
        bias, disp = r["p"]["bias"] < alpha, r["p"]["dispersion"] < alpha
        if bias and (not disp or abs(r["bias_z"]) >= abs(r["dispersion_z"])):
            r["verdict"] = "biased_low" if r["bias_z"] > 0 else "biased_high"
        elif disp:
            r["verdict"] = "too_narrow" if r["dispersion_z"] > 0 else "too_wide"
        else:
            r["verdict"] = "other_shape"


def _counts(xs: list[str]) -> dict[str, int]:
    d: dict[str, int] = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return d


def _brand_summary(out: dict[str, Any]) -> list[str]:
    s = [
        "Brand-shaped calibration check (not exact SBC): the truth comes from the lab's "
        "business-model worlds, which Caliper's model does not match exactly."
    ]
    for what, label in (("roi", "ROI"), ("mroi", "marginal ROI")):
        g = next((x for x in out.get("groups", {}).get(what, []) if x["group"] == "all"), None)
        if g is None:
            continue
        c = g["coverage_90"]
        line = (
            f"{label}: across {g['n']} channels in {g['n_worlds']} worlds, nominal 90% intervals "
            f"held the truth {100 * c['observed']:.0f}% of the time ({100 * c['low']:.0f}-"
            f"{100 * c['high']:.0f}%, bootstrap over worlds)."
        )
        if g["z_sd"] is not None:
            line += (
                f" The truth sat {g['z_sd']:.1f} posterior sds from the posterior mean "
                "(spread of z; 1.0 if calibrated)."
            )
        if g["mean_rank"] > 0.55:
            line += " It sits above the posterior more often than below (estimates too low)."
        elif g["mean_rank"] < 0.45:
            line += " It sits below the posterior more often than above (estimates too high)."
        s.append(line)
    return s
