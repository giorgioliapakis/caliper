"""The SBC bench report, `bench/sbc/`, rebuilt by `caliper sbc report`.

`bench/sbc/plan.json` names the runs in the report: exact SBC runs by their cache name
and the brand-shaped cells. For each, the compact summary is rewritten from the cache
(`data/cache/sbc/`) when it is there, else the committed summary in `results/` is kept,
so the report rebuilds on a fresh clone. Charts and the tables in README.md (between
the `<!-- tables:start -->` and `<!-- tables:end -->` markers) are regenerated; the
prose around them is written by hand and kept.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from caliper_sim.sbc import analysis, exact

#: The checkout (in a Modal container the package sits higher up; nothing there uses it).
_P = Path(__file__).resolve().parents
ROOT = _P[4] if len(_P) > 4 else _P[-1]
DEFAULT_OUT = ROOT / "bench" / "sbc"
START, END = "<!-- tables:start -->", "<!-- tables:end -->"


def _load_plan(out: Path) -> dict[str, Any]:
    p = out / "plan.json"
    return json.loads(p.read_text()) if p.exists() else {"exact": [], "brand": None}


def _write(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float) + "\n")


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _f(x: float | None, d: int = 2) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def exact_table(s: dict[str, Any]) -> str:
    lines = [
        f"**{s['design_label']}, {s['prior_set']} priors**: {s['n_ok']} replicates "
        f"({s['n_failed']} failed), {s['settings']['sampler']['chains']} chains x "
        f"{s['settings']['sampler']['warmup']} + {s['settings']['sampler']['draws']}, ranks "
        f"among {s['settings']['n_post']} draws.",
        "",
        "| quantity | verdict | adj. p | mean rank | spread | 90% coverage | 50% coverage | contraction | inconclusive |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for h in s.get("headline", []):
        none = {"observed": None, "low": None, "high": None}
        c9, c5 = h["coverage_90"] or none, h["coverage_50"] or none
        lines.append(
            f"| {h['display']} | {h['verdict'].replace('_', ' ')}{' (flagged)' if h['flagged'] else ''} "
            f"| {_f(h['p_adjusted'], 3)} | {_f(h['mean_rank'])} | {_f(h['spread_ratio'])} "
            f"| {_pct(c9['observed'])} ({_pct(c9['low'])}-{_pct(c9['high'])}) "
            f"| {_pct(c5['observed'])} | {_f(h['contraction'])} | {h.get('n_inconclusive', 0)} |"
        )
    o = s.get("others", {})
    sm = s.get("sampler", {})
    lines += [
        "",
        f"Other parameters: {o.get('n_flagged', 0)} of {o.get('n', 0)} flagged"
        + (f", {o['n_inconclusive']} inconclusive" if o.get("n_inconclusive") else "")
        + ". "
        f"Ranks count only where the fit mixed: {s.get('inconclusive_rule', 'all ranks')}; "
        f"up to {max((h.get('n_inconclusive', 0) for h in s.get('headline', [])), default=0)} "
        f"replicates per headline quantity were inconclusive and left out. "
        + (
            "Verdicts with every rank kept: "
            + ", ".join(
                f"{c['display']} {c['all_ranks']} (now {c['now']})" for c in s["verdict_changes"]
            )
            + ". "
            if s.get("verdict_changes")
            else "Keeping every rank gives the same verdicts. "
        )
        + f"Sampler: median {_f(sm.get('seconds_per_fit_median'), 1)} s per fit; "
        f"{_pct(sm.get('share_with_divergences'))} of fits had a divergence; "
        f"headline R-hat > 1.01 in {_pct(sm.get('share_headline_rhat_over_1_01'))}; "
        f"headline bulk ESS below the {s['settings']['n_post']} ranked draws in "
        f"{_pct(sm.get('share_headline_ess_below_n_post'))}.",
    ]
    co = s.get("converged_only", {})
    if co.get("headline"):
        bad = [h["display"] for h in co["headline"] if h["flagged"]]
        lines.append(
            f"On the {co['n']} replicates with no divergence and R-hat <= 1.01: "
            + (f"flagged {', '.join(bad)}." if bad else "nothing flagged.")
        )
    return "\n".join(lines)


def _group_order(g: dict[str, Any]) -> tuple[int, str]:
    kind = g["group"].split(":")[0]
    return ({"all": 0, "variant": 1, "profile": 2, "bm": 3}.get(kind, 4), g["group"])


def brand_table(b: dict[str, Any]) -> str:
    lines = [
        f"**Brand-shaped check (not exact SBC)**: {b['n_ok']} of {b['n_worlds']} worlds fitted "
        f"({b['status_counts']}), {b['n_channels']} channels; "
        f"{_pct(b.get('share_converged'))} of fits passed `caliper fit`'s convergence rule. "
        "Intervals: 95% bootstrap over whole worlds (a world and its off-model variant are one "
        "cluster); verdicts from cluster-robust z-tests, Holm over the groups.",
        "",
        "| quantity | group | worlds | channels | verdict | adj. p | mean rank | spread | z sd | 90% coverage | 50% coverage | median signed rel. error |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for what in ("roi", "mroi"):
        for g in sorted(b.get("groups", {}).get(what, []), key=_group_order):
            c9, c5 = g["coverage_90"], g["coverage_50"]
            lines.append(
                f"| {what} | {g['group']} | {g.get('n_worlds', '-')} | {g['n']} "
                f"| {g['verdict'].replace('_', ' ')} | {_f(g.get('p_adjusted'), 3)} "
                f"| {_f(g['mean_rank'])} | {_f(g['spread_ratio'])} "
                f"| {_f(g['z_sd'], 1)} | {_pct(c9['observed'])} ({_pct(c9['low'])}-{_pct(c9['high'])}) "
                f"| {_pct(c5['observed'])} ({_pct(c5['low'])}-{_pct(c5['high'])}) "
                f"| {_pct(g['median_relative_error'])} |"
            )
    return "\n".join(lines)


def _chart_exact(s: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = s.get("headline", [])
    if not hs:
        return
    n = len(hs)
    cols = 4
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.4 * rows), squeeze=False)
    for ax, h in zip(axes.flat, hs, strict=False):
        band = h.get("band")  # each quantity's own band: its rank count can differ
        if band and h.get("ecdf_diff"):
            x = band["expected"]
            ax.fill_between(x, band["lower"], band["upper"], color="#d9d9d9", step="mid")
            ax.plot(x, h["ecdf_diff"], color="#c0392b" if h["flagged"] else "#2c3e50", lw=1.2)
        ax.axhline(0, color="#888", lw=0.5)
        ax.set_title(f"{h['display']} (n={h['n']})", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(
        f"ECDF difference with 95% simultaneous band: {s['design_label']}, {s['prior_set']} priors",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _chart_brand(b: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, what in zip(axes[:2], ("roi", "mroi"), strict=True):
        g = next((x for x in b.get("groups", {}).get(what, []) if x["group"] == "all"), None)
        if g is None or not g.get("ecdf_diff"):
            ax.axis("off")
            continue
        d = g["ecdf_diff"]
        x = [(i + 1) / (len(d) + 1) for i in range(len(d))]
        ax.plot(x, d, color="#c0392b", lw=1.2)
        ax.axhline(0, color="#888", lw=0.5)
        ax.set_title(
            f"{what.upper()}: ECDF difference, {g['n']} channels in {g['n_worlds']} worlds\n"
            "(0 if calibrated; no band: channels of a world aren't independent)",
            fontsize=8,
        )
    ax = axes[2]
    rows = [g for g in b.get("groups", {}).get("roi", []) if g["group"].startswith("bm:")]
    obs = [g["coverage_90"]["observed"] for g in rows]
    err = [
        [o - g["coverage_90"]["low"] for o, g in zip(obs, rows, strict=True)],
        [g["coverage_90"]["high"] - o for o, g in zip(obs, rows, strict=True)],
    ]
    ax.bar([g["group"][3:] for g in rows], obs, yerr=err, color="#2c3e50", ecolor="#888", capsize=3)
    ax.axhline(0.9, color="#c0392b", lw=1, ls="--")
    ax.set_ylim(0, 1)
    ax.set_title("ROI 90% interval coverage by business model", fontsize=9)
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build(out: Path | None = None) -> dict[str, Any]:
    out = Path(out) if out else DEFAULT_OUT
    plan = _load_plan(out)
    res = out / "results"
    summaries = []
    for name in plan.get("exact", []):
        run = exact.load(name)
        p = res / f"{name}.json"
        if run is not None:
            s = analysis.summarise_exact(run)
            _write(p, s)
        elif p.exists():
            s = json.loads(p.read_text())
        else:
            continue
        summaries.append(s)
        _chart_exact(s, out / f"{name}.png")
    brand_summary = None
    if plan.get("brand"):
        from caliper_sim.sbc import brand, commands

        cfg = plan["brand"]
        tasks = brand.tasks(
            commands.parse_cells(cfg["cells"]),
            cfg["per_cell"],
            cfg.get("seed_base", brand.SEED_BASE),
        )
        recs = commands.brand_records(tasks)
        p = res / "brand.json"
        if recs:
            brand_summary = analysis.summarise_brand(recs)
            _write(p, brand_summary)
        elif p.exists():
            brand_summary = json.loads(p.read_text())
        if brand_summary:
            _chart_brand(brand_summary, out / "brand.png")
    tables = ["## Exact SBC", ""]
    for s in summaries:
        tables += [exact_table(s), "", f"![{s['name']}]({s['name']}.png)", ""]
    if brand_summary:
        tables += [
            "## Brand-shaped check",
            "",
            brand_table(brand_summary),
            "",
            "![brand](brand.png)",
            "",
        ]
    readme = out / "README.md"
    body = "\n".join(tables).rstrip() + "\n"
    text = readme.read_text() if readme.exists() else f"# SBC\n\n{START}\n{END}\n"
    if START in text and END in text:
        a, rest = text.split(START, 1)
        _, b = rest.split(END, 1)
        text = f"{a}{START}\n{body}{END}{b}"
    readme.write_text(text)
    return {
        "out": str(out),
        "exact_runs": [s["name"] for s in summaries],
        "brand": brand_summary is not None,
    }
