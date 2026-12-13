"""Writing `bench/atlas/`: machine-readable results, charts and the README (D220).

`write(records, out_dir, meta)` builds the atlas tables (`atlas.build`) and writes:
- `atlas.json`: the expectations `caliper expect` reads (per cell x programme:
  each arm's headline metrics with Monte Carlo error, the value of the tests,
  convergence), plus metadata;
- `cells.parquet`, `value.parquet`, `tests.parquet`, `tests_summary.parquet`,
  `worlds.parquet`, `world_scores.parquet` (business truth): everything behind it;
- `roi_error.png`, `value_of_tests.png`: two charts;
- `README.md`: the expectations atlas for people, with a plain-language summary
  generated from the numbers by templates.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from caliper_sim.lab import arms, atlas
from caliper_sim.lab.grid import BUSINESS_MODELS, EXTRA_CELLS, PROFILES

#: Every business model in the atlas: the grid's, then the extra cells' sampled ones
#: (plg, D262), not the adversarial stress world.
MODELS = tuple(
    dict.fromkeys([*BUSINESS_MODELS, *(c.business_model for c in EXTRA_CELLS if c.build is None)])
)

HEADLINE = (
    "roi_ape",
    "roi_ape_median",
    "roi_close",
    "roi_coverage",
    "mroi_coverage",
    "direction",
    "move_correct",
    "move_regret",
    "rank_spearman",
    "top_correct",
    "false_confidence",
    "ready_share",
)
KEY_PROGRAMMES = (
    "none",
    "1x_big_clean_high",
    "3x_big_clean_high",
    "1x_big_clean_low",
    "3x_big_clean_low",
    "3x_small_clean_high",
    "3x_big_leaky_high",
    "3x_big_contaminated_high",
)
TRUTH = "business"
CLAIM = (
    "The atlas predicts outcomes for brands like the simulated ones. Real brands will "
    "test that claim."
)


def _f(x: Any) -> Any:
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _metrics(row: pd.Series) -> dict[str, Any]:
    out = {}
    for k in HEADLINE:
        if k in row:
            out[k] = _f(row[k])
            out[f"{k}_se"] = _f(row.get(f"{k}_se"))
    out["n_worlds"] = _f(row["n_worlds"])
    return out


def fit_shares(worlds: pd.DataFrame) -> tuple[float | None, float | None]:
    """(refused, too slow) shares of worlds' main fits. Refused: the engine can't fit
    the brand; too slow: stopped at the time budget (D253). Different outcomes, so
    published separately and never summed into one."""
    if not len(worlds):
        return None, None
    st = worlds["fit_status"]
    return _f((~st.isin(["ok", "too_slow"])).mean()), _f((st == "too_slow").mean())


def expectations(t: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """One entry per (business model or 'all') x profile x variant x programme."""
    entries = []
    conv = t["worlds"].assign(ok=t["worlds"]["fit_status"] == "ok")
    for _name, cells, val, by in (
        ("model", t["cells"], t["value"], ("business_model", "profile", "variant")),
        ("all", t["cells_by_profile"], t["value_by_profile"], ("profile", "variant")),
    ):
        c = cells[(cells["truth"] == TRUTH)]
        v = val[(val["truth"] == TRUTH)]
        for key, g in c.groupby([*by, "programme"]):
            d = dict(zip([*by, "programme"], key, strict=True))
            bm = d.get("business_model", "all")
            sub_all = g[g["subset"] == "all"]
            sub_conv = g[g["subset"] == "converged"]
            sub_mix = g[g["subset"] == "mixed"]
            e = {
                "business_model": bm,
                "profile": d["profile"],
                "variant": d["variant"],
                "programme": d["programme"],
                "arms": {},
                "arms_converged": {},
                "arms_mixed": {},
                "value": {},
            }
            for _, r in sub_all.iterrows():
                e["arms"][r["arm"]] = _metrics(r)
            for _, r in sub_conv.iterrows():
                e["arms_converged"][r["arm"]] = _metrics(r)
            for _, r in sub_mix.iterrows():
                e["arms_mixed"][r["arm"]] = _metrics(r)
            e["n_worlds"] = int(sub_all["n_worlds"].max()) if len(sub_all) else 0
            vv = v[(v["programme"] == d["programme"]) & (v["subset"] == "all")]
            for col in by:
                vv = vv[vv[col] == d[col]]
            for _, r in vv.iterrows():
                e["value"][r["arm"]] = {k: _f(r[k]) for k in r.index if k.startswith("d_")}
                e["value"][r["arm"]]["mean_tests_run"] = _f(r["mean_tests_run"])
            w = conv
            for col in by:
                w = w[w[col] == d[col]]
            fitted = w[w["ok"]]
            e["converged_share"] = _f(fitted["converged"].mean()) if len(fitted) else None
            e["mixed_share"] = _f(fitted["mixed"].mean()) if len(fitted) else None
            e["fit_refused_share"], e["too_slow_share"] = fit_shares(w)
            entries.append(e)
    return entries


def _pct(x, se=None, digits=0) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    s = f"{100 * x:.{digits}f}%"
    if se is not None and isinstance(se, float) and math.isfinite(se):
        s += f" ± {100 * se:.{digits}f}"
    return s


def paired_arms(
    scores: pd.DataFrame, programme: str, a: str, b: str, truth: str | None = None
) -> tuple[float, float | None, int, float, float] | None:
    """Arm `a` minus arm `b` on one programme, paired on the brands where both scored
    (on-model, sampled worlds): (mean difference, its SE, n, and each arm's mean change
    against the same brands' MMM with no tests). None with fewer than two brands."""
    truth = truth or TRUTH
    sc = scores[(scores["truth"] == truth) & (scores["variant"] == "sampled")]

    def col(prog: str, arm: str) -> pd.Series:
        g = sc[(sc["programme"] == prog) & (sc["arm"] == arm)].set_index("key")["roi_ape"]
        return pd.to_numeric(g, errors="coerce").dropna()

    xa, xb, x0 = col(programme, a), col(programme, b), col("none", "mmm")
    keys = xa.index.intersection(xb.index).intersection(x0.index)
    if len(keys) < 2:
        return None
    d = xa[keys] - xb[keys]
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    return (
        float(d.mean()),
        se,
        len(keys),
        float((xa[keys] - x0[keys]).mean()),
        float((xb[keys] - x0[keys]).mean()),
    )


def _pts(x, se=None) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    s = f"{100 * x:+.0f}"
    if se is not None and isinstance(se, float) and math.isfinite(se):
        s += f" ± {100 * se:.0f}"
    return s + " pts"


def _num(x, se=None, d=2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    s = f"{x:.{d}f}"
    if se is not None and isinstance(se, float) and math.isfinite(se):
        s += f" ± {se:.{d}f}"
    return s


def _get(df: pd.DataFrame, **kw) -> pd.Series | None:
    m = df
    for k, v in kw.items():
        m = m[m[k] == v]
    return None if m.empty else m.iloc[0]


def _v(vo: pd.DataFrame, programme: str, arm: str, truth: str = TRUTH, by=None):
    return _get(
        vo if by is None else by,
        variant="sampled",
        programme=programme,
        arm=arm,
        truth=truth,
        subset="all",
    )


def loop_brand_lines(vm: pd.DataFrame | None) -> list[str]:
    """README sentence: what tests are worth to SaaS and PLG brands, the two with a
    growth loop (D225, D234, D235), with `pooled` and `pooled_lr`."""
    if vm is None or vm.empty:
        return []
    parts = []
    for bm in ("saas", "plg"):
        bits = []
        for arm in ("pooled", "pooled_lr"):
            r = vm[
                (vm["business_model"] == bm)
                & (vm["variant"] == "sampled")
                & (vm["programme"] == "3x_big_clean_high")
                & (vm["arm"] == arm)
                & (vm["truth"] == TRUTH)
                & (vm["subset"] == "all")
            ]
            if len(r):
                r = r.iloc[0]
                bits.append(f"`{arm}` {_pts(r['d_roi_ape'], r['d_roi_ape_se'])}")
        if bits:
            parts.append(f"{bm.upper() if bm == 'plg' else 'SaaS'} " + ", ".join(bits))
    if not parts:
        return []
    return [
        "- **Growth-loop brands (SaaS, PLG): what three clean tests are worth.** Change in "
        "median channel error against no tests: " + "; ".join(parts) + ". In atlas v1 tests made "
        "SaaS brands worse; the readout fix (D234) and carrying tests to the long run "
        "(D235) were made for that."
    ]


def scale_up_lines(su: dict[str, Any]) -> list[str]:
    """The README sentence on the scale-up scenario (D262), with what isn't in it: brands
    skipped, too slow or failed, and approaches too slow (D263)."""
    out: list[str] = []
    tgt = {k: v.get("target") for k, v in (su.get("by_approach") or {}).items()}
    tgt = {k: v for k, v in tgt.items() if v}
    not_ok = {st: n for st, n in (su.get("status") or {}).items() if st != "ok"}
    slow_by = {
        k: v["too_slow"] for k, v in (su.get("approach_status") or {}).items() if v.get("too_slow")
    }
    gaps = ", ".join(f"{n} {st.replace('_', ' ')}" for st, n in sorted(not_ok.items()))
    if slow_by:
        gaps += (
            ("; " if gaps else "")
            + "approaches too slow: "
            + ", ".join(f"`{k}` {n}" for k, n in slow_by.items())
        )
    if su and not tgt:
        out.append(
            "- **The scale-up scenario** (growth-loop brands, D236-D242) produced no "
            f"predictions: {gaps or 'no brand ran it'}."
        )
    if tgt:
        best = min(tgt, key=lambda k: tgt[k]["mean_abs_log_error"])
        each = "; ".join(
            f"`{k}` median ratio {v['median_ratio']:.2f}, interval held the truth in "
            f"{_pct(v['coverage'])} ({v['n']} brands)"
            for k, v in sorted(tgt.items(), key=lambda kv: kv[1]["mean_abs_log_error"])
        )
        out.append(
            "- **Scaling paid media up to AUD "
            f"{su.get('levels', {}).get('target', {}).get('achieved_paid_monthly', {}).get('median', 0) / 1000:,.0f}k "
            "a month (the scale-up scenario, growth-loop brands, D236-D242).** Predicted over "
            f"true extra revenue: {each}. Closest on average (lowest mean absolute log error of "
            f"predicted over true, not the median ratio): `{best}`. Not in these numbers: "
            f"{gaps or 'none'}. Caveat: the truth is the simulator's, and far above the spend "
            "a brand has seen it is set by the worlds' assumed saturation curves, not by any "
            "real brand's data; read it as how well each approach recovers a known curve "
            "it can't see (D239)."
        )
    return out


def outcome_shares(t: dict[str, pd.DataFrame], meta: dict[str, Any]) -> str:
    """What happened to every world of the set, as counts and shares, each outcome
    apart: scored, data refused by the contract, run failed, fit refused (the engine
    can't fit it), fit too slow (stopped at the world's time budget, D253), not run
    (missing from the store), and scenario errors (D263)."""
    w = t["worlds"]
    st = w["fit_status"] if len(w) else pd.Series(dtype=str)
    n_ok = int((st == "ok").sum())
    n_slow = int((st == "too_slow").sum())
    n_ref = int((st == "refused").sum())
    n_err = int((~st.isin(["ok", "too_slow", "refused"])).sum())
    n_data, n_fail = int(meta.get("n_data_refused") or 0), int(meta.get("n_failed") or 0)
    seen = len(w) + n_data + n_fail
    total = int(meta.get("n_manifest_worlds") or seen)
    n_missing = max(total - seen, 0)

    def part(n: int, what: str) -> str:
        return f"{n} {what} ({_pct(n / total if total else None, digits=1)})"

    bits = [
        part(n_ok, "fitted and scored"),
        part(
            n_slow,
            "too slow: the main fit was stopped at the world's time budget (D253); "
            "the screen and the tests are still scored, not the model's arms",
        ),
        part(n_ref, "fit refused by the engine (one region: it fits geo models)"),
        part(
            n_data,
            "refused by the data contract"
            + (f" ({', '.join(meta.get('data_refused_codes') or [])})" if n_data else ""),
        ),
        part(n_fail, "failed (listed in `worlds_failed.json`)"),
    ]
    if n_err:
        bits.insert(3, part(n_err, "main fit errored"))
    if n_missing:
        by = meta.get("not_run_by_profile") or {}
        where = ", ".join(f"{k} {v}" for k, v in sorted(by.items()))
        bits.append(
            part(n_missing, "not run by the staged plan" + (f" ({where})" if where else ""))
            + "; resumable with `caliper lab run --set eval`"
        )
    su = t.get("scale_up") or {}
    errs = (su.get("status") or {}).get("error", 0)
    tail = f" The scale-up scenario failed on {errs} brand(s)." if errs else ""
    return (
        f"What happened to the {total} worlds: " + "; ".join(bits) + ". Each outcome is "
        "counted apart. " + denominators(t) + tail
    )


def denominators(t: dict[str, pd.DataFrame]) -> str:
    """Which worlds each method's numbers come from (sampled worlds): the model's arms
    need a finished main fit; the screen and the geo tests run on worlds whose fit was
    refused or too slow as well, so their cohorts are larger (D265)."""
    w, sc, te = t["worlds"], t["scores"], t.get("tests")
    if not len(w) or sc.empty:
        return ""
    status = w.set_index("key")["fit_status"]
    samp = sc[(sc["variant"] == "sampled") & (sc["truth"] == TRUTH) & (sc["programme"] == "none")]

    def cohort(keys) -> str:
        st = status.reindex(list(keys))
        n, ref = len(st), int((~st.isin(["ok", "too_slow"])).sum())
        slow = int((st == "too_slow").sum())
        extra = [f"{ref} fit refused" if ref else "", f"{slow} too slow" if slow else ""]
        extra = [x for x in extra if x]
        return f"{n} worlds" + (f" ({', '.join(extra)})" if extra else "")

    mmm = set(samp.loc[samp["arm"] == "mmm", "key"])
    scr = set(samp.loc[samp["arm"] == "screen", "key"])
    out = (
        f"Denominators: the model's numbers (`mmm` and every arm built on "
        f"its fit) come from the {len(mmm)} sampled worlds whose main fit finished (the "
        f"off-model line has its own); the screen's from "
        f"{cohort(scr).replace(' worlds', ' sampled worlds', 1)}"
    )
    if te is not None and not te.empty:
        ran = te[te["ran"]]  # every variant: the tests' metrics pool sampled and off-model
        st = status.reindex(ran["key"].to_numpy())
        slow = int((st == "too_slow").sum())
        ref = int((~st.isin(["ok", "too_slow"])).sum())
        out += (
            f"; the geo tests' own metrics (sampled and off-model worlds together) from "
            f"{len(ran):,} tests run on {ran['key'].nunique():,} worlds ({slow:,} tests on "
            f"too-slow worlds, {ref:,} on worlds whose fit was refused): a test's readout "
            "doesn't need the model"
        )
    return out + "."


def tbr_cohort(t: dict[str, pd.DataFrame]) -> str:
    """The clean TBR headline's denominator: clean tests read out by TBR with a known
    truth, over sampled and off-model worlds (`test_summary`'s rows), D265."""
    te, w = t.get("tests"), t["worlds"]
    if te is None or te.empty:
        return ""
    g = te[
        te["ran"] & (te["quality"] == "clean") & te["tbr_iroas"].notna() & te["true_iroas"].notna()
    ]
    status = w.set_index("key")["fit_status"].reindex(g["key"].to_numpy())
    slow = int((status == "too_slow").sum())
    return (
        f"{len(g):,} clean tests read out with TBR on {g['key'].nunique():,} worlds, sampled "
        f"and off-model, {slow:,} of them on too-slow worlds"
    )


def compare_previous(t: dict[str, pd.DataFrame], prev: dict[str, Any] | None) -> list[str]:
    """README section: the headline numbers next to a previous atlas's (atlas v1, D259),
    by data profile, with why they aren't directly comparable."""
    if not prev:
        return []

    def by_profile(entries):
        out = {}
        for e in entries:
            if e.get("business_model") == "all" and e.get("variant") == "sampled":
                out[(e["profile"], e["programme"])] = e
        return out

    old, new = by_profile(prev.get("expectations") or []), by_profile(expectations(t))
    rows = []
    for prof in (*PROFILES, "preset"):
        o0, n0 = old.get((prof, "none")), new.get((prof, "none"))
        if o0 is None and n0 is None:
            continue
        o3, n3 = old.get((prof, "3x_big_clean_high")), new.get((prof, "3x_big_clean_high"))

        def ape(e):
            return ((e or {}).get("arms") or {}).get("mmm", {}).get("roi_ape_median")

        def val(e):
            return (((e or {}).get("value") or {}).get("pooled") or {}).get("d_roi_ape")

        def _n(e):
            n = ((e or {}).get("arms") or {}).get("mmm", {}).get("n_worlds")
            return "n/a" if n is None else int(n)

        rows.append(
            {
                "profile": "adversarial" if prof == "preset" else prof,
                "brands": f"{(o0 or {}).get('n_worlds', 'n/a')} / {(n0 or {}).get('n_worlds', 'n/a')}",
                "scored": f"{_n(o0)} / {_n(n0)}",
                "ape": f"{_pct(ape(o0))} / {_pct(ape(n0))}",
                "mixed": f"{_pct((o0 or {}).get('mixed_share'))} / {_pct((n0 or {}).get('mixed_share'))}",
                "conv": f"{_pct((o0 or {}).get('converged_share'), digits=1)} / "
                f"{_pct((n0 or {}).get('converged_share'), digits=1)}",
                "val": f"{_pts(val(o3))} / {_pts(val(n3))}",
                "slow": _pct((n0 or {}).get("too_slow_share")),
            }
        )
    if not rows:
        return []
    L = [
        "",
        "## Compared with atlas v1 (not directly comparable)",
        "",
        f"Atlas v1 (`{str(prev.get('eval_manifest_hash', ''))[:12]}`, "
        f"{prev.get('n_worlds')} worlds scored, generated {str(prev.get('generated', ''))[:10]}) "
        "against this one. The two are not directly comparable, so a difference mixes "
        "all of these and none can be read off on its own (D259):",
        "",
        "- **new seeds**: a fresh evaluation set (manifest v3-v4) from the same "
        "distribution, because v1's worlds informed the fixes since;",
        "- **a new core**: reparametrised sampling (D205) and support-aware starts (D257);",
        "- **new readouts**: classic geo readouts learn from a recent pre-test (D234), and "
        "tests on growth-loop brands are carried to the long run (`pooled_lr`, D235);",
        "- **new arms and rules**: `calibrated` with the prior-times-likelihood rule "
        "(D258), `count`, and convergence subsets per arm (D260);",
        "- **a time budget**: fits that can't finish in the world's hour are `too_slow` "
        "and counted apart (D253), where v1 lost them as failures;",
        "- **more brands**: v1's 219 data-refused worlds are fitted now (D223), and the "
        "PLG cells are new (in 'all' for small and typical).",
        "",
    ]
    L += _table(
        pd.DataFrame(rows),
        [
            ("data", "", lambda r: r["profile"]),
            ("brands attempted (v1 / now)", "", lambda r: r["brands"]),
            ("brands scored by the model", "", lambda r: r["scored"]),
            ("ROI error, typical brand, no tests (scored brands)", "", lambda r: r["ape"]),
            ("R-hat ≤ 1.05", "", lambda r: r["mixed"]),
            ("strictly converged", "", lambda r: r["conv"]),
            ("change with 3 clean tests (`pooled`)", "", lambda r: r["val"]),
            ("too slow now", "", lambda r: r["slow"]),
        ],
    )
    return L


def _plain_summary(t: dict[str, pd.DataFrame]) -> list[str]:
    """The summary at the top: every number from the tables, by template."""
    lines: list[str] = []
    co = t["cells_overall"]
    vo = t["value_overall"]

    def cell(arm="mmm", subset="all", truth=TRUTH, variant="sampled", programme="none"):
        return _get(co, variant=variant, programme=programme, arm=arm, truth=truth, subset=subset)

    base, est = cell(), cell(truth="estimand")
    mix = cell(subset="mixed")
    scr = cell(arm="screen")
    conv = t["worlds"]
    fitted = conv[(conv["fit_status"] == "ok") & (conv["variant"] == "sampled")]
    cv = float(fitted["converged"].mean()) if len(fitted) else None
    mx = float(fitted["mixed"].mean()) if len(fitted) else None
    lines.append(
        "- **Read this first: the atlas measures Caliper's engine as it ran, at its default "
        "sampler settings (4 chains x 1,000 warm-up + 1,000 draws), not what is achievable.** "
        f"{_pct(cv, digits=1)} of fits met Caliper's convergence rule and the chains at least "
        f"agreed (max R-hat ≤ 1.05) in {_pct(mx)}. So the errors below, and above all the "
        "large-data numbers, are partly sampler and mixing artefacts (D205, D223). "
        "Each headline is given for all fits and for the fits whose chains agreed."
    )
    if base is not None:
        mixed_part = (
            f" On the {int(mix['n_worlds'])} brands whose chains agreed: "
            f"{_pct(mix['roi_ape_median'], mix.get('roi_ape_median_se'))}."
            if mix is not None
            else ""
        )
        est_part = (
            f" Against the model's own estimand (the KPI each channel caused during the "
            f"history) it is {_pct(est['roi_ape_median'], est.get('roi_ape_median_se'))}."
            if est is not None
            else ""
        )
        lines.append(
            "- **With no experiments, for the typical simulated brand the model's ROI for its "
            f"middle channel was off by {_pct(base['roi_ape_median'], base.get('roi_ape_median_se'))}** "
            f"(for each of {int(base['n_worlds'])} brands, the median over its channels of "
            "|estimate − truth| / truth; then the median over brands, ± a bootstrap Monte "
            "Carlo error). The mean of those per-brand medians is "
            f"{_pct(base['roi_ape'], base['roi_ape_se'])}: a minority of brands with very "
            f"large errors pull it up.{mixed_part}{est_part} On average "
            f"{_pct(base['roi_close'])} of a brand's channels were within 25% of the truth."
        )
        lines.append(
            f"- On average {_pct(base['roi_coverage'])} of a brand's channels had a 90% "
            "interval that contained the true ROI (a calibrated interval would do so 90% of "
            "the time), so **the intervals are too narrow: treat them as optimistic**."
        )
        lines.append(
            f"- For decisions: on average {_pct(base['direction'])} of a brand's channels were "
            "on the right side of break-even (spend more or less), and moving budget from the "
            "channel with the lowest estimated marginal ROI to the highest was the right move "
            f"for {_pct(base['move_correct'])} of brands. Of all channels the model was sure "
            f"about (interval clear of break-even), {_pct(base['false_confidence'])} were on "
            "the wrong side."
        )
    if scr is not None and base is not None:
        lines.append(
            "- The quick Robyn-style screen alone: middle-channel error "
            f"{_pct(scr['roi_ape_median'])} for the typical brand, right move for "
            f"{_pct(scr['move_correct'])} of brands. Use it to narrow the search, not to "
            "measure."
        )
    by_p = t["cells_by_profile"]
    parts = []
    for p in PROFILES:
        a = _get(by_p, profile=p, variant="sampled", programme="none", arm="mmm",
                 truth=TRUTH, subset="all")  # fmt: skip
        b = _get(by_p, profile=p, variant="sampled", programme="none", arm="mmm",
                 truth=TRUTH, subset="mixed")  # fmt: skip
        if a is not None:
            agreed = (
                f"; chains agreed in {int(b['n_worlds'])}: {_pct(b['roi_ape_median'])}"
                if b is not None
                else "; chains agreed in none"
            )
            parts.append(f"{p} {_pct(a['roi_ape_median'])} ({int(a['n_worlds'])} brands{agreed})")
    if parts:
        lines.append(
            "- **By how much data the brand has.** Typical brand's middle-channel error, no "
            "tests: " + "; ".join(parts) + ". Where bigger datasets come out worse, read it "
            "against their mixing (see Convergence): more data shouldn't hurt."
        )
    one, three = _v(vo, "1x_big_clean_high", "pooled"), _v(vo, "3x_big_clean_high", "pooled")
    if one is not None and three is not None:
        lines.append(
            "- **Experiments cut ROI error.** Combining the model with one clean, "
            "well-powered geo test on the biggest channel changed a brand's median channel "
            f"error by {_pts(one['d_roi_ape'], one['d_roi_ape_se'])} on average; three such "
            f"tests: {_pts(three['d_roi_ape'], three['d_roi_ape_se'])} (paired within each "
            "brand; `pooled` arm, each result weighed by its uncertainty)."
        )
    dec = []
    for arm, label in (
        ("pooled", "weighed in (`pooled`)"),
        ("calibrated", "in the prior (`calibrated`)"),
        ("override", "in place of the model's numbers (`override`)"),
    ):
        r = _v(vo, "3x_big_clean_high", arm)
        if r is not None and r.get("d_move_correct") is not None:
            dm, dse = r["d_move_correct"], r.get("d_move_correct_se")
            flat = dse is not None and abs(dm) < 2 * dse
            dec.append(
                f"{label} {_pts(dm, dse)}" + (" (within its Monte Carlo error)" if flat else "")
            )
    if dec:
        lines.append(
            "- **Do tests improve the budget decision?** Change in the right-move rate with "
            "three clean tests: " + "; ".join(dec) + "."
        )
    vm = t.get("value_by_model")
    if vm is not None and not vm.empty:

        def per_model(truth):
            return vm[
                (vm["variant"] == "sampled")
                & (vm["programme"] == "3x_big_clean_high")
                & (vm["arm"] == "pooled")
                & (vm["truth"] == truth)
                & (vm["subset"] == "all")
            ].set_index("business_model")

        q, qe = per_model(TRUTH).sort_values("d_roi_ape"), per_model("estimand")
        hurt = q[q["d_roi_ape"] - 2 * q["d_roi_ape_se"].fillna(0) > 0]
        if len(q):
            each = "; ".join(
                f"{bm.replace('_', ' ')} {_pts(r['d_roi_ape'], r['d_roi_ape_se'])}"
                for bm, r in q.iterrows()
            )
            msg = (
                "- **Tests didn't help every business model.** Change in median channel error "
                f"with three clean, well-powered tests, by model: {each}."
            )
            if len(hurt):
                bits = []
                for bm, r in hurt.iterrows():
                    e = qe.loc[bm]["d_roi_ape"] if bm in qe.index else None
                    bits.append(
                        f"{bm.replace('_', ' ')} ({_pts(r['d_roi_ape'])} against long-run "
                        f"revenue, {_pts(e)} against the model's own estimand)"
                    )
                msg += (
                    f" Tests made {', '.join(bits)} worse. It happens against both truths, so "
                    "long-run value arriving after the test explains only part of it "
                    "(docs/research/saas-experiments.md)."
                )
            lines.append(msg)
    low = _v(vo, "3x_big_clean_low", "pooled")
    leak = _v(vo, "3x_big_leaky_high", "pooled")
    cont = _v(vo, "3x_big_contaminated_high", "pooled")
    if low is not None and leak is not None and cont is not None:
        lines.append(
            "- **How a test is run matters.** Change in median channel error with three "
            f"tests: clean and well powered {_pts(three['d_roi_ape'], three['d_roi_ape_se'])}; "
            f"under powered {_pts(low['d_roi_ape'], low['d_roi_ape_se'])}; leaky "
            f"{_pts(leak['d_roi_ape'], leak['d_roi_ape_se'])}; contaminated by a campaign "
            f"launched mid-test {_pts(cont['d_roi_ape'], cont['d_roi_ape_se'])}."
        )
    sig = _v(vo, "3x_big_clean_low", "pooled_sig")
    ov = _v(vo, "3x_big_clean_low", "override")
    if low is not None and sig is not None and ov is not None:
        lines.append(
            "- **Use every result, not just the significant ones.** With three under-powered "
            f"tests: weighing each result by its uncertainty {_pts(low['d_roi_ape'], low['d_roi_ape_se'])}; "
            f"using only significant results {_pts(sig['d_roi_ape'], sig['d_roi_ape_se'])}; "
            "replacing the model's number with a significant test's "
            f"{_pts(ov['d_roi_ape'], ov['d_roi_ape_se'])}."
        )
    cal_parts = []
    for pid, label in (
        ("1x_big_clean_high", "one clean test"),
        ("3x_big_clean_high", "three clean tests"),
        ("3x_big_clean_low", "three under-powered tests"),
    ):
        pr = paired_arms(t["scores"], pid, "calibrated", "pooled")
        if pr is not None:
            d, se, n, d_cal, d_pool = pr
            cal_parts.append(
                f"{label}: calibrated minus pooled {_pts(d, se)} over {n} brands (calibrated "
                f"{_pts(d_cal)}, pooled {_pts(d_pool)} against no tests, same brands)"
            )
    if cal_parts:
        lines.append(
            "- **Refitting with the tests in the ROI prior (`calibrated`: the prior times the "
            "tests' likelihood, D258) against weighing them in after the fit (`pooled`).** "
            "Paired change in median channel error, on the brands where both ran: "
            + "; ".join(cal_parts)
            + ". Large worlds get no refits (cost, D252), so these are small, typical and "
            "hard brands."
        )
    lr_parts = []
    for pid, label in (
        ("1x_big_clean_high", "one clean test"),
        ("3x_big_clean_high", "three clean tests"),
        ("3x_big_clean_low", "three under-powered tests"),
    ):
        pr = paired_arms(t["scores"], pid, "pooled_lr", "pooled")
        if pr is not None:
            d, se, n, d_lr, d_pool = pr
            lr_parts.append(
                f"{label}: carried minus plain {_pts(d, se)} over {n} brands (carried "
                f"{_pts(d_lr)}, plain {_pts(d_pool)} against no tests)"
            )
    if lr_parts:
        lines.append(
            "- **Growth-loop brands: carrying each test to the long run before pooling "
            "(`pooled_lr`, D235, D240, D241) against pooling the window's result "
            "(`pooled`).** Paired change in median channel error: " + "; ".join(lr_parts) + "."
        )
    lines += loop_brand_lines(t.get("value_by_model"))
    lines += scale_up_lines(t.get("scale_up") or {})
    cnt, mm = cell(arm="count"), None
    if cnt is not None:
        w = t["worlds"]
        keys = set(w.loc[w["count_status"] == "ok", "key"]) if "count_status" in w else set()
        sc = t["scores"]
        sub = sc[(sc["key"].isin(keys)) & (sc["programme"] == "none") & (sc["truth"] == TRUTH)]
        sub = sub[sub["variant"] == "sampled"]
        a = sub[sub["arm"] == "count"].set_index("key")["roi_ape"]
        b = sub[sub["arm"] == "mmm"].set_index("key")["roi_ape"].reindex(a.index)
        d = (pd.to_numeric(a, errors="coerce") - pd.to_numeric(b, errors="coerce")).dropna()
        if len(d) >= 2:
            mm = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), len(d))
    if mm is not None:
        lines.append(
            "- **Count KPIs with a count likelihood (`count`, negative binomial) against the "
            f"normal likelihood:** median channel error changed by {_pts(mm[0], mm[1])} "
            f"(paired, {mm[2]} count-KPI brands, no tests)."
        )
    to = t.get("tests_overall")
    if to is not None and not to.empty:
        g = to[(to["quality"] == "clean")]
        if not g.empty and "tbr_coverage" in g:
            w = g["tbr_n"].fillna(0)
            covr = float(np.average(g["tbr_coverage"].fillna(0), weights=w)) if w.sum() else None
            sig_rate = (
                float(np.average(g["tbr_significant"].fillna(0), weights=w)) if w.sum() else None
            )
            lines.append(
                f"- The geo tests themselves: of clean tests read out with TBR ({tbr_cohort(t)}), "
                f"{_pct(covr)} had "
                f"a 90% interval holding the true effect and {_pct(sig_rate)} came out "
                "significant; see the tests table for type S (wrong sign) and type M "
                "(exaggeration) errors, with errors clustered by brand."
            )
    off = cell(variant="off_model")
    if off is not None and base is not None:
        lines.append(
            "- On off-model worlds (carryover, saturation or spend that break the model's "
            f"assumptions everywhere) the typical brand's middle-channel error was "
            f"{_pct(off['roi_ape_median'])}, against {_pct(base['roi_ape_median'])} on the "
            "sampled worlds."
        )
    if arms.PENDING:
        pend = ", ".join(f"`{k}` ({v['what']})" for k, v in arms.PENDING.items())
        lines.append(f"- Not in this atlas yet: {pend}.")
    lines.append(f"- {CLAIM}")
    return lines


def _table(df: pd.DataFrame, cols: list[tuple[str, str, Any]]) -> list[str]:
    head = "| " + " | ".join(c[0] for c in cols) + " |"
    sep = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"
    out = [head, sep]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(f(r)) for _, _, f in cols) + " |")
    return out


def readme(t: dict[str, pd.DataFrame], meta: dict[str, Any]) -> str:
    L: list[str] = []
    L += [
        "# The expectations atlas",
        "",
        "How wrong should a brand expect Caliper's measurement to be, given its business "
        "model, how much data it has and which experiments it runs? Every number below "
        "comes from simulated brands with a known truth, run through the whole loop "
        "(data contract, screen, Rust MMM fit, geo tests designed, run and read out in "
        "the simulator, results combined), and is reported with its Monte Carlo error "
        "(± one standard error over simulated brands).",
        "",
        f"Evaluation set `{meta['eval_manifest_hash'][:12]}`: "
        + (
            f"{meta['n_manifest_worlds']:,} worlds frozen, {meta['n_worlds']:,} executed"
            if meta.get("n_manifest_worlds")
            else f"{meta['n_worlds']:,} worlds"
        )
        + f" (frozen before the run, never tuned on), settings `{meta['settings_hash'][:12]}`, "
        f"generated {meta['generated'][:10]} by `caliper lab atlas`. Modal spend for this "
        f"atlas: ${meta['spend_usd']:.2f} billed of the ${meta.get('cap_usd', 50):.0f} cap"
        + (
            f" (billing not yet settled for {', '.join(meta['unsettled'])})"
            if meta.get("unsettled")
            else ""
        )
        + ".",
        "",
        outcome_shares(t, meta),
        "",
        "## In plain words",
        "",
        *_plain_summary(t),
        *compare_previous(t, meta.get("previous")),
        "",
        "## How to read the numbers",
        "",
        "- **ROI error**: for each channel, how far the estimated ROI is from the true "
        "one, as a share of the truth (|estimate − truth| / truth). Each brand gets the "
        "median over its channels (its middle channel). *Typical brand* is the median of "
        "that over brands (± a bootstrap error by brand); *mean* is its average over brands, "
        "which a few brands with huge errors pull up. Changes (value of tests) are the "
        "average change in each brand's median, paired within the brand. Truth is the long-run revenue each unit of spend brings (for "
        "signups, installs, leads, bookings or transactions: the revenue those turn into, "
        "word of mouth included), because that is what a budget decision is about. The "
        "parquet files also score against the model's own estimand (KPI over the history).",
        "- **Intervals hold the truth**: share of channels whose 90% interval contains the "
        "true ROI. 90% is what a calibrated interval would do.",
        "- **Right side of break-even**: share of channels whose estimated marginal ROI "
        "(the return on the next dollar) is above 1 exactly when the true one is: would "
        "the brand move that channel's budget the right way.",
        "- **Right move**: moving budget from the channel with the lowest estimated "
        "marginal ROI to the one with the highest really gains money.",
        "- **Rank ρ**: rank correlation between estimated and true ROI across channels.",
        "- **False confidence**: of the channels the model was sure about (90% interval "
        "entirely above or below break-even, Caliper's decision-ready rule), the share on "
        "the wrong side.",
        "- **Value of tests**: the change in a metric when the brand's tests are combined "
        "with the model, against the same simulated brand with no tests (paired, so most "
        "brand-to-brand noise cancels). For ROI error, negative is better.",
        "- **Arms**: `mmm` the Rust core alone; `pooled` the model updated by every test "
        "result weighed by its uncertainty (Bayes); `pooled_sig` the same with only "
        "significant results; `override` a significant result replaces the model's number; "
        "`screen` the Robyn-style screen's top model.",
        "",
    ]
    c = t["cells"]
    sel = c[
        (c["truth"] == TRUTH)
        & (c["subset"] == "all")
        & (c["programme"] == "none")
        & (c["variant"] == "sampled")
        & (c["arm"] == "mmm")
    ].copy()
    sel["bm_order"] = sel["business_model"].map({b: i for i, b in enumerate(MODELS)})
    sel["p_order"] = sel["profile"].map({p: i for i, p in enumerate(PROFILES)})
    sel = sel.sort_values(["bm_order", "p_order"])
    L += [
        "## No tests: the model alone, by business model and data profile",
        "",
        "Sampled worlds; ± is one Monte Carlo standard error.",
        "",
    ]
    L += _table(
        sel,
        [
            ("business model", "", lambda r: r["business_model"]),
            ("data", "", lambda r: r["profile"]),
            ("brands", "", lambda r: int(r["n_worlds"])),
            (
                "ROI error, typical brand",
                "",
                lambda r: _pct(r["roi_ape_median"], r.get("roi_ape_median_se")),
            ),
            ("ROI error, mean", "", lambda r: _pct(r["roi_ape"], r["roi_ape_se"])),
            ("within 25%", "", lambda r: _pct(r["roi_close"])),
            ("intervals hold truth", "", lambda r: _pct(r["roi_coverage"], r["roi_coverage_se"])),
            ("right side of break-even", "", lambda r: _pct(r["direction"], r["direction_se"])),
            ("right move", "", lambda r: _pct(r["move_correct"], r["move_correct_se"])),
            ("rank ρ", "", lambda r: _num(r["rank_spearman"], r["rank_spearman_se"])),
            ("false confidence", "", lambda r: _pct(r["false_confidence"])),
        ],
    )
    L += ["", "![ROI error by business model and data profile](roi_error.png)", ""]
    # value of tests, overall and by profile
    vp = t["value_by_profile"]
    L += [
        "## What experiments add",
        "",
        "Change against the same brands with no tests (pooled arm unless stated; sampled "
        "worlds). ROI error: negative is better; right move: positive is better. The "
        "pooled arm's coverage is of ROI intervals; its marginal-ROI metrics (right side, "
        "right move) show n/a where this run's records can't rebuild them (D225).",
        "",
    ]
    rows = []
    for p in PROFILES:
        for pid in KEY_PROGRAMMES[1:]:
            r = _get(
                vp,
                profile=p,
                variant="sampled",
                programme=pid,
                arm="pooled",
                truth=TRUTH,
                subset="all",
            )
            if r is not None:
                rows.append({"profile": p, "programme": pid, **r.to_dict()})
    if rows:
        L += _table(
            pd.DataFrame(rows),
            [
                ("data", "", lambda r: r["profile"]),
                ("programme", "", lambda r: atlas.programme_label(r["programme"])),
                ("tests run (mean)", "", lambda r: _num(r["mean_tests_run"], d=1)),
                ("ROI error (mean change)", "", lambda r: _pts(r["d_roi_ape"], r["d_roi_ape_se"])),
                (
                    "intervals hold truth",
                    "",
                    lambda r: _pts(r["d_roi_coverage"], r["d_roi_coverage_se"]),
                ),
                ("right side", "", lambda r: _pts(r["d_direction"], r["d_direction_se"])),
                ("right move", "", lambda r: _pts(r["d_move_correct"], r["d_move_correct_se"])),
            ],
        )
    L += ["", "![Value of tests](value_of_tests.png)", ""]
    vo = t["value_overall"]
    L += [
        "### Significant or not: three ways to use a test",
        "",
        "All business models and profiles, sampled worlds. Change in ROI error against no tests.",
        "",
    ]
    rows = []
    for pid in KEY_PROGRAMMES[1:]:
        row = {"programme": pid}
        for a in ("pooled", "pooled_sig", "override"):
            r = _get(vo, variant="sampled", programme=pid, arm=a, truth=TRUTH, subset="all")
            row[a] = None if r is None else _pts(r["d_roi_ape"], r["d_roi_ape_se"])
        rows.append(row)
    L += _table(
        pd.DataFrame(rows),
        [
            ("programme", "", lambda r: atlas.programme_label(r["programme"])),
            ("weigh every result (pooled)", "", lambda r: r["pooled"]),
            ("significant only", "", lambda r: r["pooled_sig"]),
            ("significant replaces the model", "", lambda r: r["override"]),
        ],
    )
    # tests
    to = t.get("tests_overall")
    if to is not None and not to.empty:
        L += [
            "",
            "## The tests themselves",
            "",
            "Every geo go-dark test run, against its exact truth (the KPI the treated "
            "regions lose when the channel goes dark cleanly, per unit of spend removed). "
            "Leaky and contaminated tests are scored against the clean truth. Type S: a "
            "significant result with the wrong sign. Type M: how many times too big a "
            "significant result is (median).",
            "",
        ]
        to = to.sort_values(["power", "quality", "size"])
        L += _table(
            to,
            [
                ("power", "", lambda r: "well" if r["power"] == "high" else "under"),
                ("run", "", lambda r: r["quality"]),
                ("channel", "", lambda r: r["size"]),
                ("tests", "", lambda r: int(r["n_tests"])),
                ("formal design found", "", lambda r: _pct(r["formal_design"])),
                ("TBR read out", "", lambda r: int(r.get("tbr_n") or 0)),
                ("TBR significant", "", lambda r: _pct(r.get("tbr_significant"))),
                (
                    "TBR interval holds truth",
                    "",
                    lambda r: _pct(r.get("tbr_coverage"), r.get("tbr_coverage_se")),
                ),
                ("TBR type S", "", lambda r: _pct(r.get("tbr_type_s"), digits=1)),
                ("TBR type M", "", lambda r: _num(r.get("tbr_type_m_median"))),
                ("classic TBR holds truth", "", lambda r: _pct(r.get("classic_tbr_coverage"))),
                ("trimmed match holds truth", "", lambda r: _pct(r.get("trimmed_match_coverage"))),
                ("TBR median error", "", lambda r: _pct(r.get("tbr_median_rel_error"))),
            ],
        )
    # off-model
    co = t["cells_by_profile"]
    L += [
        "",
        "## Off-model worlds",
        "",
        "Same profiles, every channel's carryover, saturation or spend policy replaced by "
        "one the model doesn't assume (tanh saturation, demand-following spend, delayed "
        "Weibull carryover, or tanh with demand-following). No tests, model alone.",
        "",
    ]
    rows = []
    for p in PROFILES:
        a = _get(
            co, profile=p, variant="sampled", programme="none", arm="mmm", truth=TRUTH, subset="all"
        )
        b = _get(
            co,
            profile=p,
            variant="off_model",
            programme="none",
            arm="mmm",
            truth=TRUTH,
            subset="all",
        )
        if a is not None and b is not None:
            rows.append({"p": p, "a": a, "b": b})
    if rows:
        L += _table(
            pd.DataFrame(rows),
            [
                ("data", "", lambda r: r["p"]),
                (
                    "ROI error, sampled (typical brand)",
                    "",
                    lambda r: _pct(r["a"]["roi_ape_median"]),
                ),
                (
                    "ROI error, off-model (typical brand)",
                    "",
                    lambda r: _pct(r["b"]["roi_ape_median"]),
                ),
                ("right move, sampled", "", lambda r: _pct(r["a"]["move_correct"])),
                ("right move, off-model", "", lambda r: _pct(r["b"]["move_correct"])),
                ("coverage, sampled", "", lambda r: _pct(r["a"]["roi_coverage"])),
                ("coverage, off-model", "", lambda r: _pct(r["b"]["roi_coverage"])),
            ],
        )
    adv = _get(
        t["cells"],
        business_model="adversarial",
        programme="none",
        arm="mmm",
        truth=TRUTH,
        subset="all",
    )
    if adv is not None:
        L += [
            "",
            f"The adversarial stress world (two collinear, demand-following channels with "
            f"an unobserved confounder): ROI error {_pct(adv['roi_ape'])}, intervals hold "
            f"truth {_pct(adv['roi_coverage'])}, right move {_pct(adv['move_correct'])} "
            f"({int(adv['n_worlds'])} seeds).",
        ]
    # convergence
    cv = t["convergence"].copy()
    cv = cv[cv["variant"] == "sampled"]
    cv["bm_order"] = cv["business_model"].map({b: i for i, b in enumerate(MODELS)})
    cv["p_order"] = cv["profile"].map({p: i for i, p in enumerate(PROFILES)})
    cv = cv.sort_values(["bm_order", "p_order"])
    L += [
        "",
        "## Convergence and cost",
        "",
        "Default sampler settings (4 chains, "
        f"{meta['settings']['sampler']['warmup']} warmup, "
        f"{meta['settings']['sampler']['draws']} draws). Converged means Caliper's rule: "
        "R-hat < 1.01, bulk and tail ESS ≥ 400, no divergences. A fit is refused when the "
        "engine can't fit the brand (one region: it fits geo models; the screen still "
        "runs). Too slow: the fit was stopped at the per-world time budget (D253); it is "
        "counted apart from refusals and, like them, is not in the error numbers.",
        "",
    ]
    L += _table(
        cv,
        [
            ("business model", "", lambda r: r["business_model"]),
            ("data", "", lambda r: r["profile"]),
            ("brands", "", lambda r: int(r["n_worlds"])),
            ("fit refused", "", lambda r: _pct(r["fit_refused"])),
            ("too slow", "", lambda r: _pct(r.get("too_slow"))),
            ("converged", "", lambda r: _pct(r["converged"])),
            ("R-hat ≤ 1.05", "", lambda r: _pct(r["mixed"])),
            ("median max R-hat", "", lambda r: _num(r["rhat_max_median"], d=3)),
            ("median divergences", "", lambda r: _num(r["divergences_median"], d=0)),
            ("median fit (s)", "", lambda r: _num(r["fit_seconds_median"], d=0)),
        ],
    )
    conv_rows = []
    cbp = t["cells_by_profile"]
    for p in PROFILES:
        a = _get(
            cbp,
            profile=p,
            variant="sampled",
            programme="none",
            arm="mmm",
            truth=TRUTH,
            subset="all",
        )
        b = _get(
            cbp,
            profile=p,
            variant="sampled",
            programme="none",
            arm="mmm",
            truth=TRUTH,
            subset="converged",
        )
        c = _get(
            cbp,
            profile=p,
            variant="sampled",
            programme="none",
            arm="mmm",
            truth=TRUTH,
            subset="mixed",
        )
        if a is not None:
            conv_rows.append({"p": p, "a": a, "b": b, "c": c})
    if conv_rows:
        L += [
            "",
            "All fits against converged fits only, and against fits whose chains at least "
            "agreed (max R-hat ≤ 1.05, bulk ESS ≥ 100, divergences allowed); no tests, model "
            "alone:",
            "",
        ]
        L += _table(
            pd.DataFrame(conv_rows),
            [
                ("data", "", lambda r: r["p"]),
                ("brands, all", "", lambda r: int(r["a"]["n_worlds"])),
                (
                    "ROI error, all (typical brand)",
                    "",
                    lambda r: _pct(r["a"]["roi_ape_median"], r["a"].get("roi_ape_median_se")),
                ),
                ("coverage, all", "", lambda r: _pct(r["a"]["roi_coverage"])),
                (
                    "brands, converged",
                    "",
                    lambda r: 0 if r["b"] is None else int(r["b"]["n_worlds"]),
                ),
                (
                    "ROI error, converged (typical brand)",
                    "",
                    lambda r: "n/a" if r["b"] is None else _pct(r["b"]["roi_ape_median"]),
                ),
                (
                    "coverage, converged",
                    "",
                    lambda r: "n/a" if r["b"] is None else _pct(r["b"]["roi_coverage"]),
                ),
                (
                    "brands, R-hat ≤ 1.05",
                    "",
                    lambda r: 0 if r["c"] is None else int(r["c"]["n_worlds"]),
                ),
                (
                    "ROI error, R-hat ≤ 1.05 (typical brand)",
                    "",
                    lambda r: (
                        "n/a"
                        if r["c"] is None
                        else _pct(r["c"]["roi_ape_median"], r["c"].get("roi_ape_median_se"))
                    ),
                ),
            ],
        )
    # realism
    rz = t.get("realism")
    if rz is not None and not rz.empty:
        L += [
            "",
            "## Realism check",
            "",
            "Each sampled evaluation world's emergent numbers against the documented "
            "benchmark ranges (`docs/research/world-realism.md`): `sourced` ranges come from "
            "public benchmarks, `assumed` ones are our judgement, and that is where the check "
            "is weakest.",
            "",
        ]
        L += _table(
            rz.sort_values(["business_model", "check"]),
            [
                ("business model", "", lambda r: r["business_model"]),
                ("check", "", lambda r: r["check"]),
                ("basis", "", lambda r: r["basis"]),
                ("worlds", "", lambda r: int(r["n"])),
                ("in range", "", lambda r: _pct(r["pass_rate"])),
                ("median", "", lambda r: _num(r["median"], d=3)),
                ("range", "", lambda r: "" if pd.isna(r["lo"]) else f"{r['lo']:g} to {r['hi']:g}"),
            ],
        )
    L += ["", "## Method", "", *METHOD, "", "## Files", "", *FILES, ""]
    return "\n".join(L) + "\n"


METHOD = [
    "1. **Worlds.** Seven business models (DTC, omnichannel retail, freemium or "
    "subscription SaaS, mobile app, B2B lead generation, marketplace, local or QSR) x four "
    "data profiles (small, typical, large, hard) x two variants (as sampled, and off-model), "
    "plus an adversarial stress world. Worlds come from `caliper_sim.worlds.sample`; their "
    "ranges are sourced or assumed as documented in `docs/research/world-realism.md`.",
    "2. **Frozen evaluation set.** Seeds hashed from the cell and an index (disjoint from "
    "the dev seeds), each world's config hash and the lab settings hash are frozen in "
    "`eval_manifest.json` before the run. `caliper lab run --set eval` refuses changed "
    "worlds or settings; settings were chosen on the dev set only.",
    "3. **Data.** Each world is exported through the input data contract, validated and "
    "loaded exactly as a brand's data would be. The brand's history is what it has today; "
    "its tests run in the months after it.",
    "4. **Screen and fit.** The Robyn-style screen (2000 x 5) and the Rust core MMM "
    "(Meridian's geo model, default ROI prior, geometric adstock, Hill, one knot per four "
    "weeks), weekly, with convergence recorded per fit.",
    "5. **Tests.** Geo go-dark tests designed with TBR (meridian-geox's method, Rust port) "
    "on the data before each test; if no design passes its checks, once more relaxed, then "
    "a volume-matched holdout. Run in the simulator (clean, leaky: half the removed "
    "delivery still reaches the treated regions; contaminated: another channel's spend "
    "doubles there for the last two thirds of the test), read out with TBR, classic TBR "
    "and trimmed match. One test, or three in sequence on the biggest or smallest "
    "geo-targetable channels; well powered (8 weeks, up to 30% of volume) or under powered "
    "(3 weeks, up to 10%).",
    "6. **Combining.** The model's posterior is updated by each test's iROAS and standard "
    "error (importance reweighting of the joint draws, or a Gaussian combination when the "
    "test is far sharper than the model); variants use only significant results, or let a "
    "significant result replace the model's number.",
    "7. **Scoring.** Against exact truth from the generator (common random numbers). Monte "
    "Carlo error is the standard error over simulated brands; value-of-test numbers are "
    "paired within brands.",
    "8. **Extra arms and what is not included.** `calibrated` refits the core with each "
    "programme's tests in the ROI prior: the prior times the tests' likelihood, exact in "
    "the core (`caliper.calibration`, D258; one refit per listed programme); "
    "`count` refits count-KPI worlds with a negative binomial likelihood. Large worlds "
    "run neither (cost, D252); a fit that can't finish in the "
    "world's hour is recorded as too slow (D253). Stacking across "
    "specs and the screen's own lift calibration are not in this version (cost and scope). "
    "Every number here is computed and written by `caliper lab atlas`; none comes from an LLM.",
]
FILES = [
    "- `atlas.json`: what `caliper expect` reads (per cell and programme: each arm's metrics "
    "with Monte Carlo error, the value of the tests, convergence).",
    "- `cells.parquet`: every metric per business model x profile x variant x programme x "
    "arm x truth (business or estimand), over all fits, converged fits and fits whose chains "
    "agree (`subset`: all, converged, mixed).",
    "- `value.parquet`: paired value of each programme. `tests.parquet`: every test. "
    "`tests_summary.parquet`: tests by cell. `worlds.parquet`: one row per world. "
    "`world_scores.parquet`: per world, programme and arm.",
    "- `eval_manifest.json`: the frozen evaluation set. `spend.json`: every Modal batch, "
    "its measured and billed cost (a snapshot of the shared ledger, from "
    "`caliper lab spend --export`).",
    "- Rebuild: `caliper lab run --set eval --target modal` (resumes; refuses past the cap), "
    "then `caliper lab atlas`.",
]


def charts(t: dict[str, pd.DataFrame], out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    c = t["cells"]
    sel = c[
        (c["truth"] == TRUTH)
        & (c["subset"] == "all")
        & (c["programme"] == "none")
        & (c["variant"] == "sampled")
        & (c["arm"] == "mmm")
    ]
    if not sel.empty:
        grid = np.full((len(BUSINESS_MODELS), len(PROFILES)), np.nan)
        for _, r in sel.iterrows():
            if r["business_model"] in BUSINESS_MODELS:
                grid[BUSINESS_MODELS.index(r["business_model"]), PROFILES.index(r["profile"])] = r[
                    "roi_ape"
                ]
        fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
        im = ax.imshow(grid * 100, cmap="Blues", vmin=0, aspect="auto")
        ax.set_xticks(range(len(PROFILES)), PROFILES)
        ax.set_yticks(range(len(BUSINESS_MODELS)), [b.replace("_", " ") for b in BUSINESS_MODELS])
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isfinite(grid[i, j]):
                    v = grid[i, j] * 100
                    ax.text(
                        j,
                        i,
                        f"{v:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if v > np.nanmax(grid) * 60 else "#1a1a1a",
                    )
        ax.set_title("Median ROI error, model alone, no tests", fontsize=11, loc="left")
        ax.set_xlabel("data profile")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, label="ROI error (%)", shrink=0.8)
        fig.tight_layout()
        fig.savefig(out / "roi_error.png")
        plt.close(fig)
        written.append("roi_error.png")
    vo = t["value_overall"]
    v = vo[
        (vo["truth"] == TRUTH)
        & (vo["subset"] == "all")
        & (vo["variant"] == "sampled")
        & (vo["arm"] == "pooled")
        & (vo["programme"].isin(KEY_PROGRAMMES))
    ]
    if not v.empty:
        v = v.set_index("programme").reindex(
            [p for p in KEY_PROGRAMMES[1:] if p in set(v["programme"])]
        )
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
        y = np.arange(len(v))
        ax.barh(
            y,
            -100 * v["d_roi_ape"],
            xerr=100 * v["d_roi_ape_se"].fillna(0),
            color="#2a6fbb",
            height=0.6,
            error_kw={"elinewidth": 1, "ecolor": "#555"},
        )
        ax.set_yticks(y, [atlas.programme_label(p) for p in v.index], fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="#999", lw=0.8)
        ax.set_xlabel("ROI error reduction vs no tests (percentage points; right is better)")
        ax.set_title("What tests add (model + tests, pooled)", fontsize=11, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "value_of_tests.png")
        plt.close(fig)
        written.append("value_of_tests.png")
    return written


def write(records: list[dict], out: Path, meta: dict[str, Any]) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    t = atlas.build(records)
    prev = out / "v1" / "atlas.json"  # atlas v1, kept for the comparison (D259)
    if "previous" not in meta and prev.exists():
        meta = {**meta, "previous": json.loads(prev.read_text())}
    if t["scores"].empty:
        raise ValueError("no records to build an atlas from")
    refused = [r for r in records if r.get("data_refused")]
    failed = [r for r in records if r.get("failed")]
    meta = {
        **meta,
        "generated": datetime.now(UTC).isoformat(),
        "n_worlds": int(t["worlds"]["key"].nunique()),
        "n_data_refused": len(refused),
        "data_refused_codes": sorted({c for r in refused for c in r["data_refused"]["codes"]}),
        "n_failed": len(failed),
    }
    (out / "worlds_failed.json").write_text(
        json.dumps(
            [
                {
                    "task": r["task"],
                    "data_refused": r.get("data_refused"),
                    "failed": (r.get("failed") or "")[-600:] or None,
                }
                for r in refused + failed
            ],
            indent=1,
        )
        + "\n"
    )
    doc = {
        "atlas_version": "1",
        "set": meta.get("set", "eval"),
        **{
            k: meta[k]
            for k in (
                "generated",
                "eval_manifest_hash",
                "settings_hash",
                "n_worlds",
                "n_data_refused",
                "n_failed",
                "spend_usd",
            )
        },
        "truth": TRUTH,
        "claim": CLAIM,
        "arms_run": list(arms.RUN),
        "arms_pending": arms.PENDING,
        "programmes": {p: atlas.programme_label(p) for p in atlas.PROGRAMME_IDS},
        "business_models": {b: {} for b in MODELS},
        # the key programmes only (what `caliper expect` quotes); every programme is in
        # cells.parquet and value.parquet
        "expectations": [e for e in expectations(t) if e["programme"] in KEY_PROGRAMMES],
        "scenarios": {"scale_up": t.get("scale_up") or {}},
    }
    (out / "atlas.json").write_text(json.dumps(doc, separators=(",", ":"), default=_f) + "\n")
    t["cells"].to_parquet(out / "cells.parquet", index=False)
    pd.concat(
        [
            t["value"].assign(level="cell"),
            t["value_by_profile"].assign(level="profile"),
            t["value_overall"].assign(level="overall"),
        ]
    ).to_parquet(out / "value.parquet", index=False)
    t["tests"].to_parquet(out / "tests.parquet", index=False)
    t["tests_summary"].to_parquet(out / "tests_summary.parquet", index=False)
    t["worlds"].to_parquet(out / "worlds.parquet", index=False)
    ws = t["scores"][t["scores"]["truth"] == TRUTH].drop(columns=["truth"])
    ws.to_parquet(out / "world_scores.parquet", index=False)
    files = charts(t, out)
    (out / "README.md").write_text(readme(t, meta))
    return {
        "out": str(out),
        "n_worlds": meta["n_worlds"],
        "charts": files,
        "files": sorted(p.name for p in out.iterdir()),
    }
