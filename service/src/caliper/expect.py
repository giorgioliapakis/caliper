"""`caliper expect`: what the expectations atlas says to expect for a brand like this one (D221).

The atlas (`bench/atlas/atlas.json`, built by `caliper lab atlas` from the frozen
evaluation set) holds, per business model x data profile x experiment
programme, how wrong the measurement was against simulated truth: ROI error,
interval coverage, budget-direction accuracy, the chance the suggested budget
move is right, ranking, and what tests added. `expect()` matches a brand's
profile to the nearest atlas cells and returns their numbers with Monte Carlo
error, plus deterministic sentences built from them. No number here comes from
an LLM, and none is invented: a cell the atlas doesn't have is reported missing.

Matching:
- data size: history length, regions and channels against each profile's
  documented ranges (small, typical, large), on a log scale for history and
  regions; the nearest wins, and `hard` (collinear, demand-following, short) is
  always quoted as the "if your data is hard" case;
- business model: the intake's free text, or the KPI type when that's all we know
  (count KPIs are SaaS, app, B2B, marketplace or QSR in the atlas); with no
  business model, the atlas's all-models cell for the profile;
- experiments: how many the brand has run (0, 1-2, 3+) picks the programme; the
  numbers for one and three clean, well-powered tests are given as what-ifs.

The atlas predicts outcomes for brands like the simulated ones. Real brands
will test that claim.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

ATLAS_FILE = "atlas.json"

#: Profile size ranges, as in caliper_sim.worlds.business.PROFILES.
PROFILE_RANGES = {
    "small": {"history_days": (182, 400), "n_geos": (1, 10), "n_channels": (3, 5)},
    "typical": {"history_days": (365, 1095), "n_geos": (10, 60), "n_channels": (4, 8)},
    "large": {"history_days": (730, 1095), "n_geos": (60, 200), "n_channels": (8, 15)},
}
PROFILE_PRIORITY = ("typical", "small", "large")

#: Free-text business model -> atlas business model (first match wins).
KEYWORDS = (
    ("marketplace", ("marketplace", "two-sided", "two sided", "platform with suppliers")),
    ("b2b", ("b2b", "lead gen", "lead-gen", "leads", "enterprise sales", "pipeline")),
    ("mobile_app", ("mobile app", "app install", "installs", "mobile game", "ios", "android")),
    ("saas", ("saas", "software", "subscription", "freemium", "link-in-bio", "signups")),
    ("qsr", ("qsr", "restaurant", "quick service", "food", "local", "footfall", "franchise")),
    ("omnichannel", ("omnichannel", "retail + online", "stores", "store", "retail")),
    (
        "dtc",
        (
            "dtc",
            "d2c",
            "direct to consumer",
            "direct-to-consumer",
            "ecommerce",
            "e-commerce",
            "online shop",
            "shopify",
        ),
    ),
)
COUNT_MODELS = ("saas", "mobile_app", "b2b", "marketplace", "qsr")
REVENUE_MODELS = ("dtc", "omnichannel")


def atlas_path() -> Path | None:
    """The atlas: `CALIPER_ATLAS`, else `bench/atlas/atlas.json` in this checkout or above
    the working directory."""
    env = os.environ.get("CALIPER_ATLAS")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    candidates = [here.parents[3] / "bench" / "atlas" / ATLAS_FILE]
    cwd = Path.cwd().resolve()
    candidates += [p / "bench" / "atlas" / ATLAS_FILE for p in (cwd, *cwd.parents)]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_atlas(path: Path | None = None) -> dict[str, Any] | None:
    p = path or atlas_path()
    if p is None or not p.is_file():
        return None
    return json.loads(p.read_text())


def match_business_model(text: str | None, kpi_type: str | None) -> tuple[str | None, str]:
    if text:
        t = text.lower()
        for bm, words in KEYWORDS:
            if any(re.search(rf"\b{re.escape(w)}\b", t) for w in words):
                return bm, f"from the business model you described ({text!r})"
    if kpi_type == "revenue":
        return None, "unknown; the KPI is revenue (DTC or omnichannel in the atlas)"
    if kpi_type == "count":
        return None, "unknown; the KPI is a count (SaaS, app, B2B, marketplace or QSR)"
    return None, "unknown"


def _dist(x: float | None, lo: float, hi: float, log: bool) -> float:
    if x is None or x <= 0:
        return 0.0
    f = math.log if log else (lambda v: v)
    if lo <= x <= hi:
        return 0.0
    edge = lo if x < lo else hi
    width = (math.log(hi) - math.log(lo)) if log else (hi - lo)
    return abs(f(x) - f(edge)) / max(width, 1e-9)


def match_profile(
    history_days: float | None, n_geos: float | None, n_channels: float | None
) -> list[dict[str, Any]]:
    """Profiles ranked by distance (0 = inside every range)."""
    out = []
    for name, r in PROFILE_RANGES.items():
        d = (
            _dist(history_days, *r["history_days"], log=True)
            + _dist(n_geos, *r["n_geos"], log=True)
            + 0.5 * _dist(n_channels, *r["n_channels"], log=False)
        )
        out.append({"profile": name, "distance": round(d, 4), "ranges": r})
    out.sort(key=lambda m: (m["distance"], PROFILE_PRIORITY.index(m["profile"])))
    return out


def programme_for(n_experiments: int) -> str:
    if n_experiments <= 0:
        return "none"
    return "1x_big_clean_high" if n_experiments < 3 else "3x_big_clean_high"


def _find(
    atlas: dict, bm: str | None, profile: str, programme: str, variant: str = "sampled"
) -> dict | None:
    for e in atlas.get("expectations", []):
        if (
            e["business_model"] == (bm or "all")
            and e["profile"] == profile
            and e["programme"] == programme
            and e["variant"] == variant
        ):
            return e
    return None


def _pct(x: float | None, se: float | None = None) -> str:
    if x is None:
        return "n/a"
    s = f"{100 * x:.0f}%"
    if se is not None:
        s += f" (±{100 * se:.0f})"
    return s


#: What the brand's numbers come from under a programme: the model alone with no tests;
#: with tests, the model updated by every test result (`pooled`, D215), the atlas's way of
#: using tests until the calibrated arm is run.
ARM_LABELS = {
    "mmm": "the model alone",
    "pooled": "the model combined with the tests' results",
}


def arm_for(programme: str) -> str:
    return "mmm" if programme == "none" else "pooled"


class AtlasProvenanceError(ValueError):
    """The atlas wasn't built from the frozen evaluation set."""


def check_provenance(atlas: dict) -> None:
    h = str(atlas.get("eval_manifest_hash") or "")
    if atlas.get("set") != "eval" or not re.fullmatch(r"[0-9a-f]{64}", h):
        raise AtlasProvenanceError(
            f"this atlas was built from the {atlas.get('set') or 'unknown'!s} set, not the "
            "frozen evaluation set"
        )


def sentences(e: dict, label: str, arm: str = "mmm") -> list[str]:
    m = e.get("arms", {}).get(arm) or {}
    whose = "the model's" if arm == "mmm" else "the model's, with the tests' results pooled in,"
    out = []
    if m.get("roi_ape") is not None:
        parts = [
            f"{label}: in {e['n_worlds']} simulated brands, {whose} ROI per channel was off by "
            f"a median {_pct(m['roi_ape'], m.get('roi_ape_se'))}"
        ]
        if m.get("roi_coverage") is not None:
            parts.append(
                "its 90% intervals held the true ROI for "
                f"{_pct(m['roi_coverage'], m.get('roi_coverage_se'))} of channels"
            )
        if m.get("direction") is not None:
            parts.append(
                f"it put {_pct(m['direction'], m.get('direction_se'))} of channels on the right "
                "side of break-even (spend more or less)"
            )
        if m.get("move_correct") is not None:
            parts.append(
                "moving budget from its worst to its best channel was right "
                f"{_pct(m['move_correct'], m.get('move_correct_se'))} of the time"
            )
        out.append("; ".join(parts) + ".")
    if m.get("false_confidence") is not None:
        out.append(
            "When it was sure (the interval cleared break-even), it was on the wrong side "
            f"{_pct(m['false_confidence'], m.get('false_confidence_se'))} of the time."
        )
    conv = e.get("converged_share")
    if conv is not None:
        mixed = e.get("mixed_share")
        agreed = (
            f"; its chains at least agreed (R-hat ≤ 1.05) in {_pct(mixed)}"
            if mixed is not None
            else ""
        )
        out.append(
            f"The sampler fully converged (Caliper's strict rule) in {_pct(conv)} of these "
            f"fits{agreed}."
        )
    refused, slow = e.get("fit_refused_share"), e.get("too_slow_share")
    gaps = []
    if refused:
        gaps.append(f"the engine refused {_pct(refused)} of these brands")
    if slow:
        gaps.append(f"{_pct(slow)} were too slow to fit in the time budget")
    if gaps:
        out.append(" and ".join(gaps).capitalize() + "; they aren't in these numbers.")
    return out


def expect(
    *,
    history_days: float | None = None,
    n_geos: float | None = None,
    n_channels: float | None = None,
    kpi_type: str | None = None,
    business_model: str | None = None,
    n_experiments: int = 0,
    atlas: dict | None = None,
) -> dict[str, Any]:
    """The nearest atlas cells' expectations for a brand profile (see the module doc).
    Raises FileNotFoundError when there is no atlas."""
    atlas = atlas if atlas is not None else load_atlas()
    if atlas is None:
        raise FileNotFoundError("no expectations atlas found")
    check_provenance(atlas)
    bm, bm_why = match_business_model(business_model, kpi_type)
    if bm is None and business_model in (atlas.get("business_models") or {}):
        bm, bm_why = business_model, "as given"
    profiles = match_profile(history_days, n_geos, n_channels)
    best = profiles[0]["profile"]
    prog = programme_for(n_experiments)
    warnings: list[str] = []
    cells: dict[str, Any] = {}

    def pick(profile: str, programme: str) -> dict | None:
        e = _find(atlas, bm, profile, programme)
        if e is None and bm is not None:
            e = _find(atlas, None, profile, programme)
            if e is not None:
                warnings.append(
                    f"The atlas has no {bm}/{profile} cell for {programme}; quoting all "
                    "business models together."
                )
        return e

    cells["now"] = pick(best, prog)
    for name, pid in (
        ("with_one_clean_test", "1x_big_clean_high"),
        ("with_three_clean_tests", "3x_big_clean_high"),
        ("with_three_underpowered_tests", "3x_big_clean_low"),
        ("with_three_leaky_tests", "3x_big_leaky_high"),
    ):
        if pid != prog:
            cells[name] = pick(best, pid)
    cells["if_data_is_hard"] = pick("hard", prog)
    cells["off_model"] = _find(atlas, bm, best, prog, variant="off_model") or _find(
        atlas, None, best, prog, variant="off_model"
    )
    if cells["now"] is None:
        warnings.append("The atlas has no cell for this profile yet.")
    label = f"{(bm or 'all business models').replace('_', ' ')}, {best} data"
    arm = arm_for(prog)
    text = (
        sentences(cells["now"], f"Brands like yours ({label}, {_prog_text(prog)})", arm)
        if cells["now"]
        else []
    )
    for name in ("with_one_clean_test", "with_three_clean_tests"):
        e = cells.get(name)
        if e and e.get("value", {}).get("pooled"):
            v = e["value"]["pooled"]
            d = v.get("d_roi_ape")
            if d is not None:
                text.append(
                    f"{'One' if 'one' in name else 'Three'} clean, well-powered geo test"
                    f"{'' if 'one' in name else 's'} on the biggest channel"
                    f"{'' if 'one' in name else 's'}, combined with the model, changed its "
                    f"median ROI error by {100 * d:+.0f} points (±{100 * (v.get('d_roi_ape_se') or 0):.0f}) "
                    f"and the right-move rate by {100 * (v.get('d_move_correct') or 0):+.0f} points."
                )
    text.append(
        atlas.get(
            "claim",
            "The atlas predicts outcomes for brands like the simulated "
            "ones; real brands will test that claim.",
        )
    )
    return {
        "atlas": {
            k: atlas.get(k)
            for k in (
                "atlas_version",
                "set",
                "generated",
                "eval_manifest_hash",
                "settings_hash",
                "n_worlds",
                "truth",
            )
        },
        "profile": {
            "history_days": history_days,
            "n_geos": n_geos,
            "n_channels": n_channels,
            "kpi_type": kpi_type,
            "n_experiments": n_experiments,
        },
        "matched": {
            "business_model": bm,
            "business_model_basis": bm_why,
            "profile": best,
            "profiles": profiles,
            "programme": prog,
            "arm": arm,
            "arm_means": ARM_LABELS[arm],
        },
        "expectations": cells,
        "summary": text,
        "pending_arms": atlas.get("arms_pending"),
        "warnings": warnings,
    }


def _prog_text(pid: str) -> str:
    return {
        "none": "no experiments yet",
        "1x_big_clean_high": "one or two experiments",
        "3x_big_clean_high": "three or more experiments",
    }.get(pid, pid)


QUOTE_METRICS = (
    "roi_ape",
    "roi_coverage",
    "direction",
    "move_correct",
    "rank_spearman",
    "false_confidence",
)


def quote(full: dict[str, Any]) -> dict[str, Any]:
    """The short form readiness and the plan record: what matched, the sentences, and the
    model's headline numbers now, with their Monte Carlo errors."""
    now = (full.get("expectations") or {}).get("now") or {}
    arm = full["matched"]["arm"]
    m_arm = (now.get("arms") or {}).get(arm) or {}
    return {
        "atlas": full["atlas"],
        "matched": {
            k: full["matched"][k]
            for k in ("business_model", "profile", "programme", "arm", "arm_means")
        },
        "summary": full["summary"],
        "now": {
            "n_worlds": now.get("n_worlds"),
            "converged_share": now.get("converged_share"),
            "mixed_share": now.get("mixed_share"),
            "fit_refused_share": now.get("fit_refused_share"),
            "too_slow_share": now.get("too_slow_share"),
            "arm": arm,
            "metrics": {k: m_arm.get(k) for m in QUOTE_METRICS for k in (m, f"{m}_se")},
        },
        "warnings": full["warnings"],
    }


def for_dataset(
    data, intake=None, atlas: dict | None = None, n_experiments: int | None = None
) -> dict[str, Any] | None:
    """Expectations for a loaded dataset (`MMMDataset`) and optional intake, or None when
    there is no atlas (readiness and the plan then just don't quote it)."""
    atlas = atlas if atlas is not None else load_atlas()
    if atlas is None:
        return None
    try:
        check_provenance(atlas)
    except AtlasProvenanceError:
        return None  # a dev atlas is never quoted to a brand
    days = len(data.dates)
    if len(data.dates) >= 2 and (data.dates[1] - data.dates[0]).days == 7:
        days *= 7
    n_exp = 0
    bm_text = None
    if intake is not None:
        bm_text = intake.business_model
        n_exp = len(intake.past_experiments)
    if n_experiments is not None:
        n_exp = max(n_exp, n_experiments)
    out = expect(
        history_days=days,
        n_geos=len(data.geos),
        n_channels=len(data.channels),
        kpi_type="revenue" if data.revenue_per_kpi is None else "count",
        business_model=bm_text,
        n_experiments=n_exp,
        atlas=atlas,
    )
    return out
