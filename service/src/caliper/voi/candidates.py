"""Candidate tests and what each would measure (D353, D354).

A candidate is a design on one channel (or the always-on set, for a scale test), a
length in weeks and the share of KPI volume it touches:

- `go_dark`: the channel off in the treated regions (multiplier 0);
- `heavy_up`: the channel at `multiplier` times its plan there (a scale test: it
  measures the curve above today's spend, which is what a scale-up decision needs);
- `flighting`: staggered flighting (brief 6.12): the regions split into two groups
  A (about `share` of the channel's volume) and B; A runs the channel at twice its plan
  while B pauses it, then they swap, every `block_weeks`. National spend is unchanged,
  so it costs little; it is read by the flighting contrast (`voi_contrast_readout`).

For each, `measure(...)` gives what the VOI engine needs:
- the signal: per posterior draw, the revenue the readout would see (the readout's
  estimate, before noise): treated minus the control-ratio counterfactual for go-dark
  and heavy-up (the ratio readout, D276), the alternating contrast for flighting;
- the noise: the readout's standard error, placebo-calibrated on the brand's own
  history: the same readout run as an A/A test on the last weeks before today, with
  the test's regions and length (`se` = interval half-width / z, as the lab pools a
  readout, D277);
- the window factor: with a growth loop, a window misses the loop units that arrive
  after it, so the readout is the long-run effect over c(L) (D240), with the brand's
  uncertainty about the loop as quantiles of c (D241);
- the model's expected cost: the revenue the change loses (or earns) over the test and
  its carryover, against the spend it saves (or adds).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import numpy as np

Z90 = 1.6448536269514722
#: The ratio readout's pre-test, as a multiple of the test's length (D234, D276).
PRETEST_MULTIPLE = 3
#: Placebo windows needed for an interval (the ratio readout's minimum).
MIN_PLACEBOS = 2
DESIGNS = ("go_dark", "heavy_up", "flighting")


@dataclass(frozen=True)
class Candidate:
    design: str
    channels: tuple[str, ...]
    weeks: int
    share: float
    multiplier: float = 0.0
    block_weeks: int = 2
    start_week: int = 0

    @property
    def key(self) -> str:
        ch = "+".join(self.channels)
        extra = (
            f"x{self.multiplier:g}"
            if self.design == "heavy_up"
            else (f"b{self.block_weeks}" if self.design == "flighting" else "")
        )
        return f"{self.design}:{ch}:{self.weeks}w:{round(100 * self.share)}%{extra}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["channels"] = list(self.channels)
        d["key"] = self.key
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Candidate:
        fields = cls.__dataclass_fields__
        return cls(**{k: (tuple(v) if k == "channels" else v) for k, v in d.items() if k in fields})

    def seed(self) -> int:
        h = hashlib.sha256(self.key.encode()).digest()
        return int.from_bytes(h[:4], "little")


@dataclass
class Panel:
    """The brand's daily history by region: KPI (G, D), as reported (unobserved days
    0), spend (G, D, M) in the model's channel order."""

    geos: list[str]
    kpi: np.ndarray
    spend: np.ndarray

    @classmethod
    def from_dataset(cls, ds, channels: list[str]) -> Panel:
        idx = [ds.channels.index(c) for c in channels]
        kpi = np.nan_to_num(np.asarray(ds.kpi, float), nan=0.0)
        if ds.kpi_observed is not None:
            kpi = np.where(np.asarray(ds.kpi_observed, bool), kpi, 0.0)
        return cls(geos=list(ds.geos), kpi=kpi, spend=np.asarray(ds.spend, float)[:, :, idx].copy())

    @property
    def n_days(self) -> int:
        return self.kpi.shape[1]


def testable(model, panel: Panel, min_geos: int = 2, recent_weeks: int = 4) -> list[str]:
    """Channels a brand can test by region, biggest planned spend first: spend in at
    least `min_geos` regions in the last `recent_weeks` and a plan that keeps running."""
    out = []
    recent = panel.spend[:, -7 * recent_weeks :, :].sum(axis=1)  # (G, M)
    plan = model.plan.sum(axis=2)  # (G, M)
    for j, c in enumerate(model.channels):
        if (recent[:, j] > 0).sum() >= min_geos and plan[:, j].sum() > 0:
            out.append(c)
    return sorted(out, key=lambda c: -float(plan[:, model.channels.index(c)].sum()))


def default_candidates(
    model,
    panel: Panel,
    start_week: int,
    weeks: tuple[int, ...] = (4, 8),
    shares: tuple[float, ...] = (0.2, 0.3),
    designs: tuple[str, ...] = DESIGNS,
    heavy_up_multiplier: float = 2.0,
    scale_channels: tuple[str, ...] | None = None,
    max_candidates: int | None = None,
) -> list[Candidate]:
    """Go-dark tests at every length x share, heavy-ups at every length (largest
    share) and one staggered flighting (longest length) per testable channel, biggest
    channel first; then one scale test of the adjustable channels together
    (`scale_channels`), when more than one is testable."""
    chans = testable(model, panel)
    out: list[Candidate] = []
    for c in chans:
        if "go_dark" in designs:
            for w in weeks:
                for s in shares:
                    out.append(Candidate("go_dark", (c,), w, s, 0.0, start_week=start_week))
        if "heavy_up" in designs:
            for w in weeks:
                out.append(
                    Candidate(
                        "heavy_up", (c,), w, max(shares), heavy_up_multiplier, start_week=start_week
                    )
                )
        if "flighting" in designs:
            out.append(Candidate("flighting", (c,), max(weeks), 0.5, 2.0, 2, start_week))
    if "heavy_up" in designs and scale_channels:
        sc = tuple(c for c in scale_channels if c in chans)
        if len(sc) > 1:
            out.append(
                Candidate(
                    "heavy_up",
                    sc,
                    max(weeks),
                    max(shares),
                    heavy_up_multiplier,
                    start_week=start_week,
                )
            )
    return out[:max_candidates] if max_candidates else out


def pick_regions(panel: Panel, eligible: list[int], share: float, seed: int) -> list[int]:
    """About `share` of the eligible regions' KPI volume: regions by volume, every k-th
    from a seeded offset, until the share is reached (the lab's volume-matched holdout,
    `experiments.Runner._fallback_design`). At least one region, and one left over."""
    vol = panel.kpi[eligible].sum(axis=1)
    if len(eligible) < 2 or vol.sum() <= 0:
        return []
    order = [eligible[i] for i in np.argsort(-vol, kind="mergesort")]
    v = {g: float(panel.kpi[g].sum()) for g in eligible}
    k = max(2, int(round(1 / share)))
    offset = int(np.random.default_rng(seed).integers(k))
    total = sum(v.values())
    treated, acc = [], 0.0
    for i, g in enumerate(order):
        if (i - offset) % k == 0 and acc + v[g] <= share * total * 1.5:
            treated.append(g)
            acc += v[g]
    if not treated:
        treated = [order[-1]]
    if len(treated) == len(eligible):
        treated = treated[:-1]
    return sorted(treated)


@dataclass
class Plan:
    """A candidate laid out on the model's axis and the brand's regions."""

    candidate: Candidate
    treated: list[int]  # region indices (group A for flighting)
    control: list[int]  # the rest (group B for flighting: eligible regions only)
    changes: list[tuple[int, np.ndarray]]  # (channel index, multipliers (G, T))
    weights: np.ndarray  # (G, T) the readout's weights on revenue
    test_weeks: tuple[int, int]  # axis weeks
    test_days: tuple[int, int]  # days from the first fitted day
    signs: np.ndarray | None = None  # flighting: per test day
    ratio: float | None = None  # flighting: A over B before the test
    spend_change: float = 0.0  # planned spend added (negative: saved)
    treated_share: float = 0.0
    problem: str | None = None


def layout(model, panel: Panel, cand: Candidate) -> Plan:
    """Where and when `cand` runs, its changes to the plan and the readout's weights."""
    g_n, t_n = len(model.geos), model.n_weeks
    js = [model.channels.index(c) for c in cand.channels]
    a = model.future(cand.start_week)
    b = a + cand.weeks
    d0 = 7 * (model.draws.n_weeks + cand.start_week)
    days = (d0, d0 + 7 * cand.weeks)
    weights = np.zeros((g_n, t_n))
    base = Plan(cand, [], [], [], weights, (a, b), days)
    if b > t_n:
        base.problem = "the test runs past the model's axis"
        return base
    if d0 < panel.n_days:
        base.problem = "the test would start before today"
        return base
    recent = panel.spend[:, -28:, :][:, :, js].sum(axis=(1, 2))
    eligible = [g for g in range(g_n) if recent[g] > 0]
    vol_all = float(panel.kpi.sum())
    if cand.design == "flighting":
        treated = pick_regions(panel, eligible, cand.share, cand.seed())
        control = [g for g in eligible if g not in treated]
    else:
        treated = pick_regions(panel, eligible, cand.share, cand.seed())
        control = [g for g in range(g_n) if g not in treated]
    base.treated, base.control = treated, control
    if not treated or not control:
        base.problem = "needs regions to treat and regions to compare with"
        return base
    base.treated_share = float(panel.kpi[treated].sum()) / vol_all if vol_all > 0 else 0.0
    changes = []
    spend_change = 0.0
    if cand.design in ("go_dark", "heavy_up"):
        m = 0.0 if cand.design == "go_dark" else float(cand.multiplier)
        for j in js:
            mult = np.ones((g_n, t_n))
            mult[np.ix_(treated, range(a, b))] = m
            changes.append((j, mult))
            spend_change += (m - 1.0) * float(model.spend[treated, j, a:b].sum())
        weights[np.ix_(treated, range(a, b))] = 1.0
    else:
        bw = max(1, int(cand.block_weeks))
        wsign = np.array([1.0 if (w // bw) % 2 == 0 else -1.0 for w in range(cand.weeks)])
        pre = PRETEST_MULTIPLE * 7 * cand.weeks
        ka = panel.kpi[treated, -pre:].sum()
        kb = panel.kpi[control, -pre:].sum()
        if kb <= 0:
            base.problem = "group B has no KPI before the test"
            return base
        r = float(ka / kb)
        hi = float(cand.multiplier) if cand.multiplier > 0 else 2.0
        for j in js:
            mult = np.ones((g_n, t_n))
            for w in range(cand.weeks):
                up = wsign[w] > 0
                mult[treated, a + w] = hi if up else 0.0
                mult[control, a + w] = 0.0 if up else hi
                spend_change += (mult[treated, a + w] - 1.0).dot(model.spend[treated, j, a + w]) + (
                    mult[control, a + w] - 1.0
                ).dot(model.spend[control, j, a + w])
            changes.append((j, mult))
        for w in range(cand.weeks):
            weights[treated, a + w] = wsign[w]
            weights[control, a + w] = -r * wsign[w]
        base.signs = np.repeat(wsign, 7)
        base.ratio = r
    base.changes = changes
    base.weights = weights
    base.spend_change = float(spend_change)
    return base


def predicted_se(panel: Panel, plan: Plan, revenue_per_kpi: float) -> tuple[float | None, dict]:
    """The readout's standard error (revenue), from the same readout run as an A/A test
    on the last `weeks` before today with the plan's regions (placebo windows before
    it). None, with why, when the history is too short for placebo windows."""
    from caliper.voi.model import _engine

    eng = _engine()
    L = 7 * plan.candidate.weeks
    n = panel.n_days
    pre = PRETEST_MULTIPLE * L
    t = panel.kpi[plan.treated].sum(axis=0)
    c = panel.kpi[plan.control].sum(axis=0)
    info: dict = {"aa_window_days": L, "pretest_days": pre}
    if n < pre + 2 * L + MIN_PLACEBOS:
        info["why"] = f"history of {n} days is too short to calibrate a {L}-day test"
        return None, info
    try:
        if plan.candidate.design == "flighting":
            r = eng.voi_contrast_readout(
                list(t), list(c), list(plan.signs), n - L, pre, 0.9, MIN_PLACEBOS
            )
            lo, hi, k = r["lower"], r["upper"], r["n_placebos"]
            scale = r["scale"]
        else:
            r = eng.geo_ratio_readout(t, c, n - L, pre, 0.9, 2, MIN_PLACEBOS)
            lo, hi = float(r["lower"][-1]), float(r["upper"][-1])
            k, scale = int(r["n_placebos"][-1]), float(r["scale"][-1])
    except ValueError as exc:
        info["why"] = str(exc)
        return None, info
    info.update(n_placebos=int(k), scale_kpi=float(scale))
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        info["why"] = "too few placebo windows for an interval"
        return None, info
    return revenue_per_kpi * (hi - lo) / (2 * Z90), info


def signal(model, plan: Plan) -> tuple[np.ndarray, np.ndarray]:
    """Per draw: the readout's expected value (revenue) and the change's total revenue
    effect over the test and every week after it on the axis."""
    s, tot = model.curves.signal(
        [(j, np.ascontiguousarray(m)) for j, m in plan.changes], np.ascontiguousarray(plan.weights)
    )
    return np.asarray(s), np.asarray(tot)
