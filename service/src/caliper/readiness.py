"""Readiness report (brief section 6.11): can this data answer each question?

Deterministic. For each channel it checks history, how much spend varies over
time and across regions, how tangled it is with other channels, whether spend
follows demand, its share of budget, and whether its likely effect would stand
out from KPI noise. Each check is green, amber or red, and every amber or red
comes with the cheapest action that would fix it.

A later version adds a quick simulation on brand-shaped synthetic worlds (fit
the engine on worlds that look like this brand and check truth recovery). That
needs the Rust engine, and lands with the trust layer (M4).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from caliper.data.rules import declared_spend_end
from caliper.engines import MMMDataset
from caliper.engines.checks import (
    LOCKSTEP_REFUSE,
    LOCKSTEP_WARN,
    VIF_REFUSE,
    LockstepUnavailableError,
    channel_lockstep,
    lockstep_text,
    panel_vif,
)

Status = Literal["green", "amber", "red"]
ORDER = {"green": 0, "amber": 1, "red": 2}

# Thresholds. Sources: Meridian and PyMC-Marketing guidance on data length
# (about 2 years weekly, 1 year minimum); VIF > 10 as the usual collinearity
# red line, 5 as a warning. The model is weekly, so "a year" is 52 full weeks.
MIN_WEEKS_GREEN = 52
MIN_DAYS_GREEN, MIN_DAYS_AMBER = MIN_WEEKS_GREEN * 7, 180
#: A channel whose first spend is at least this many days after the data starts
#: launched during the data: more history can't be backfilled, it builds up.
LAUNCHED_AFTER_DAYS = 28
VIF_AMBER, VIF_RED = 5.0, 10.0
CV_AMBER, CV_RED = 0.25, 0.10
SHARE_AMBER = 0.02
DEMAND_CORR_AMBER = 0.7
DETECT_AMBER, DETECT_RED = 0.3, 0.1
KPI_COVERAGE_AMBER, KPI_COVERAGE_RED = 0.98, 0.90
GEO_COVERAGE_AMBER, GEO_COVERAGE_RED = 0.95, 0.80
ASSUMED_ROI = 1.0  # used only to size a plausible effect for the detectability check
#: The demand-following action when nobody has said how budgets are set; the
#: plan replaces it with advice for the intake's answer (`budget_set_by`).
RECORD_BUDGETS = "Record how budgets are set; a geo test gives an unconfounded answer."


def share_text(x: float) -> str:
    """A share as a percentage that never rounds a gap away: 0.9996 is "99.9%", never
    "100.0%", and 0.0004 is "0.1%", never "0.0%". Exactly 1 and 0 are "100%" and "0%"."""
    import math

    if x >= 1:
        return "100%"
    if x <= 0:
        return "0%"
    v = x * 1000
    v = math.floor(v) if x > 0.5 else math.ceil(v)
    return f"{v / 10:.1f}%"


class Check(BaseModel):
    name: str
    value: float | None
    status: Status
    explanation: str


class ChannelReadiness(BaseModel):
    channel: str
    status: Status
    checks: list[Check]
    action: str | None = None
    tangled_with: list[str] = []


class ConfoundedGroup(BaseModel):
    channels: list[str]
    explanation: str
    joint_answerable: bool
    action: str


class ReadinessReport(BaseModel):
    readiness_version: str = "4"
    status: Status
    summary: str
    kpi_checks: list[Check] = []
    channels: list[ChannelReadiness]
    groups: list[ConfoundedGroup]
    n_days: int
    n_geos: int


def _weekly(x: np.ndarray) -> np.ndarray:
    """Sum a (T,) or (T, C) daily array into full weeks."""
    n = (x.shape[0] // 7) * 7
    return x[:n].reshape(n // 7, 7, *x.shape[1:]).sum(axis=1)


def _seasonal_basis(n_weeks: int) -> np.ndarray:
    t = np.arange(n_weeks)
    cols = [np.ones(n_weeks), t / max(n_weeks, 1)]
    for k in (1, 2):
        cols += [np.sin(2 * np.pi * k * t / 52.18), np.cos(2 * np.pi * k * t / 52.18)]
    return np.column_stack(cols)


def _residualise(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(basis, x, rcond=None)
    return x - basis @ beta


def _panel(data: MMMDataset) -> tuple[np.ndarray, np.ndarray]:
    """Geo-week spend panel (G*W, C) residualised on geo fixed effects plus a common
    trend and seasonality. Identification in a geo model comes from both time and
    regional variation, so collinearity is judged on this design, not national totals."""
    G, T, C = data.spend.shape
    W = T // 7
    x = data.spend[:, : W * 7].reshape(G, W, 7, C).sum(axis=2)  # (G, W, C)
    season = _seasonal_basis(W)  # (W, k)
    geo_fe = np.kron(np.eye(G), np.ones((W, 1)))  # (G*W, G)
    basis = np.column_stack([geo_fe, np.tile(season[:, 1:], (G, 1))])
    xr = _residualise(x.reshape(G * W, C), basis)
    return xr, basis


def _vif(target: np.ndarray, others: np.ndarray) -> float:
    """VIF of an already residualised column on other residualised columns."""
    ss_tot = (target**2).sum()
    if ss_tot <= 1e-12 * max(1.0, (np.abs(target).max() ** 2)):
        return float("inf")
    if others.size == 0:
        return 1.0
    beta, *_ = np.linalg.lstsq(others, target, rcond=None)
    r2 = 1 - ((target - others @ beta) ** 2).sum() / ss_tot
    return float("inf") if r2 >= 1 - 1e-12 else 1 / (1 - r2)


def _lockstep_check(
    name: str, pairs: list, raw_vif: dict[str, float], actions: list[tuple[int, str]]
) -> Check:
    """Is this channel's spend in lockstep with another's, nationally, within regions and
    region by week (D310)? Red: the fit refuses it (`E_COLLINEAR_CHANNELS`), so combine
    them. Amber: correlation of LOCKSTEP_WARN or more, the split will be uncertain."""
    mine = [p for p in pairs if name in (p.a, p.b)]
    vif = raw_vif.get(name)
    mix = vif is not None and vif >= VIF_REFUSE
    worst = max((p.worst for p in mine), default=0.0)
    if any(p.refuse for p in mine) or mix:
        if mine and any(p.refuse for p in mine):
            p = next(p for p in mine if p.refuse)
            other = p.b if p.a == name else p.a
            why = (
                f"{lockstep_text(p)}. No model can split credit between them, so a fit "
                f"with both is refused: combine them into one channel (add their spend)."
            )
            act = (
                f"Combine {name} and {other} into one channel (add their spend) and fit that; "
                f"to measure them apart, alternate them across regions for 6 to 8 weeks or "
                "run a geo test on one."
            )
        else:
            why = (
                f"Its spend is almost exactly a mix of other channels' (variance inflation "
                f"factor {vif:.0f}, region by week). No model can split credit, so the fit "
                "is refused: combine it with the channels it moves with."
            )
            act = (
                f"Combine {name} with the channels it moves with, or change its spend on its "
                "own for 6 to 8 weeks."
            )
        actions.append((ORDER["red"], act))
        return Check(name="lockstep", value=round(worst, 4), status="red", explanation=why)
    if mine:
        p = mine[0]
        other = p.b if p.a == name else p.a
        actions.append(
            (
                ORDER["amber"],
                f"Vary {name} and {other} apart (alternate them across regions for 6 to 8 "
                f"weeks), or combine them if their split doesn't matter.",
            )
        )
        return Check(
            name="lockstep",
            value=round(worst, 4),
            status="amber",
            explanation=(
                f"{lockstep_text(p)}. At {LOCKSTEP_WARN:g} or more the data can hardly split "
                f"credit between them; at {LOCKSTEP_REFUSE:g} a fit is refused."
            ),
        )
    return Check(
        name="lockstep",
        value=None,
        status="green",
        explanation=(
            f"Its spend doesn't move in step with any other channel's (correlation below "
            f"{LOCKSTEP_WARN:g} nationally, within regions and region by week)."
        ),
    )


def _worst(statuses: list[Status]) -> Status:
    return max(statuses, key=ORDER.__getitem__) if statuses else "green"


def _kpi_checks(data: MMMDataset, kpi_w: np.ndarray) -> list[Check]:
    observed = (
        data.kpi_observed if data.kpi_observed is not None else np.ones_like(data.kpi, dtype=bool)
    )
    cov = float(observed.mean()) if observed.size else 0.0
    st: Status = (
        "green" if cov >= KPI_COVERAGE_AMBER else "amber" if cov >= KPI_COVERAGE_RED else "red"
    )
    checks = [
        Check(
            name="kpi_coverage",
            value=float(cov),  # raw: formatting decides how to show a small gap
            status=st,
            explanation=f"The KPI is recorded on {share_text(cov)} of region-days. Missing days aren't zeros.",
        )
    ]
    varies = kpi_w.size > 2 and float(np.std(kpi_w)) > 1e-9 * max(1.0, float(np.abs(kpi_w).mean()))
    checks.append(
        Check(
            name="kpi_variation",
            value=None,
            status="green" if varies else "red",
            explanation=(
                "The KPI varies over time."
                if varies
                else "The KPI doesn't vary (or is all zero), so there's nothing to explain."
            ),
        )
    )
    return checks


def assess(data: MMMDataset, active: dict | None = None) -> ReadinessReport:
    """`active`: channels' declared live ranges from the load (`channels.active_from`/
    `active_to`, D195), as {channel: {"active_from": iso|None, "active_to": iso|None}}. A
    declared pause isn't read as possibly missing data, by the validator's own rule."""
    from datetime import date as _date

    active = active or {}
    G, T, C = data.spend.shape
    national = data.spend.sum(axis=0)  # (T, C)
    weekly = _weekly(national)  # (W, C) calendar weeks: the dataset's calendar is contiguous
    kpi_w = _weekly(data.kpi.sum(axis=0))
    kpi_checks = _kpi_checks(data, kpi_w)
    kpi_ok = all(c.status != "red" for c in kpi_checks)
    total_spend = national.sum()
    basis = _seasonal_basis(len(kpi_w))
    kpi_resid_sd = (
        float(np.std(kpi_w - basis @ np.linalg.lstsq(basis, kpi_w, rcond=None)[0]))
        if kpi_w.size
        else 0.0
    )
    panel, _ = _panel(data) if T >= 14 else (np.zeros((0, C)), None)
    lockstep_off = None
    try:
        lockstep = channel_lockstep(data) if T >= 21 else []
        raw_vif = panel_vif(data) if T >= 21 else {}
    except LockstepUnavailableError as exc:
        lockstep, raw_vif, lockstep_off = [], {}, str(exc)
    corr = np.corrcoef(panel.T) if C > 1 and panel.shape[0] > 2 else np.eye(C)
    corr = np.nan_to_num(corr)

    out: list[ChannelReadiness] = []
    for c, name in enumerate(data.channels):
        s = national[:, c]
        active_days = np.nonzero(s > 0)[0]
        # history runs from the first spend to the end of the data: quiet days at
        # the end still teach the model (they're zero spend); the recent_spend
        # check says whether they're a pause or late data
        first = int(active_days[0]) if active_days.size else T
        days = T - first
        checks: list[Check] = []
        actions: list[tuple[int, str]] = []

        st: Status = (
            "green" if days >= MIN_DAYS_GREEN else "amber" if days >= MIN_DAYS_AMBER else "red"
        )
        launched = bool(active_days.size) and first >= LAUNCHED_AFTER_DAYS
        aim = f"aim for {MIN_DAYS_GREEN}+, a year of full weeks"
        if launched:
            history = (
                f"{days} days of spend history since it launched on "
                f"{data.dates[first].isoformat()} ({aim})."
            )
        else:
            history = f"{days} days of spend history ({aim})."
        checks.append(Check(name="history", value=days, status=st, explanation=history))
        if st != "green":
            actions.append(
                (
                    ORDER[st],
                    (
                        f"{name} launched recently, so its history will build up as it runs: "
                        "model it with a wide interval now, or wait."
                    )
                    if launched
                    else "Backfill more history from the platform, or wait for more data.",
                )
            )

        until = (active.get(name) or {}).get("active_to")
        until = _date.fromisoformat(until) if isinstance(until, str) else until
        end, last_i = declared_spend_end(s, data.dates[0], until) if T else (None, -1)
        if end is None and last_i < T - 1:
            checks.append(
                Check(
                    name="recent_spend",
                    value=T - 1 - last_i,
                    status="green",
                    explanation=(
                        f"Paused after {data.dates[max(last_i, 0)].isoformat()}, as declared "
                        "(channels.active_to): its quiet days are zero spend, not missing data."
                    ),
                )
            )
        elif end is None:
            quiet = T - 1 - int(active_days[-1]) if active_days.size else None
            checks.append(
                Check(
                    name="recent_spend",
                    value=quiet,
                    status="green",
                    explanation=(
                        "No spend in this data."
                        if quiet is None
                        else "Spends up to the last day of the data."
                        if quiet == 0
                        else f"Last spend {quiet} day(s) before the end: a normal gap for a "
                        "channel that runs in flights."
                    ),
                )
            )
        else:
            since = data.dates[end.last].isoformat()
            if end.kind == "late":
                why = (
                    f"Spent on almost every day until {since}, then nothing for the last "
                    f"{end.days} day(s): its newest data may not have arrived."
                )
                act = (
                    "Check that its latest days are in the export; if they're late, end the "
                    "complete range earlier or wait for them, then load again."
                )
            else:
                why = (
                    f"No spend for the last {end.days} days (last spend {since}). If it's "
                    "paused, its effect is measured from when it ran; if it's still running, "
                    "its newest data is missing."
                )
                act = (
                    "Confirm with whoever runs it whether it's paused. If it's still running, "
                    "fix the export and load again."
                )
            checks.append(
                Check(name="recent_spend", value=end.days, status="amber", explanation=why)
            )
            actions.append((ORDER["amber"], act))

        gc = data.geo_coverage.get(name, 1.0)
        st = "green" if gc >= GEO_COVERAGE_AMBER else "amber" if gc >= GEO_COVERAGE_RED else "red"
        checks.append(
            Check(
                name="geo_coverage",
                value=float(gc),  # raw, as kpi_coverage
                status=st,
                explanation=(
                    "All of its spend is placed in a known region."
                    if gc >= 1
                    else f"{share_text(gc)} of spend is placed in a known region; the rest "
                    f"({share_text(1 - gc)}) is in UNKNOWN."
                ),
            )
        )
        if st != "green":
            actions.append(
                (ORDER[st], "Fix the geo mapping for this channel (see the prepare-data skill).")
            )

        w = weekly[:, c] if weekly.size else np.zeros(0)
        cv = float(w.std() / w.mean()) if w.size and w.mean() > 0 else 0.0
        geo_share = data.spend[:, :, c].sum(axis=1) / max(s.sum(), 1e-9)
        pop_share = data.population / max(data.population.sum(), 1e-9)
        geo_var = float(np.abs(geo_share - pop_share).sum() / 2) if G > 1 else 0.0
        st = "green" if cv >= CV_AMBER else "amber" if cv >= CV_RED else "red"
        if st != "green" and geo_var > 0.15:
            st = "amber" if st == "red" else "green"
        checks.append(
            Check(
                name="variation",
                value=round(cv, 3),
                status=st,
                explanation=(
                    f"Weekly spend varies by {cv:.0%} (coefficient of variation); "
                    f"regional mix differs from population by {geo_var:.0%}. "
                    "A model learns from changes in spend, so flat spend teaches it little."
                ),
            )
        )
        if st != "green":
            actions.append(
                (ORDER[st], "Pulse the budget: small, planned rises and falls in rotating regions.")
            )

        vif = _vif(panel[:, c], np.delete(panel, c, axis=1)) if panel.size else float("inf")
        tangled = [data.channels[j] for j in range(C) if j != c and abs(corr[c, j]) >= 0.8]
        st = "green" if vif < VIF_AMBER else "amber" if vif < VIF_RED else "red"
        checks.append(
            Check(
                name="collinearity",
                value=None if np.isinf(vif) else round(vif, 2),
                status=st,
                explanation=(
                    f"Variance inflation factor {vif:.1f}: how much of its region-by-week spend "
                    "is explained by other channels, region and season. Above 10, the model "
                    "can't separate it."
                    + (f" Moves with: {', '.join(tangled)}." if tangled else "")
                ),
            )
        )
        if st != "green":
            actions.append(
                (
                    ORDER[st],
                    (
                        f"Decorrelate by design: alternate {name} and {', '.join(tangled) or 'the overlapping channels'} "
                        "across regions or weeks for 6 to 8 weeks."
                    ),
                )
            )

        if lockstep_off is None:
            checks.append(_lockstep_check(name, lockstep, raw_vif, actions))
        else:
            checks.append(
                Check(
                    name="lockstep",
                    value=None,
                    status="amber",
                    explanation=f"Unavailable: {lockstep_off}. Whether this channel moves in "
                    "lockstep with another wasn't checked.",
                )
            )

        if kpi_ok:
            dc = float(np.corrcoef(w, kpi_w)[0, 1]) if w.std() > 0 and kpi_w.std() > 0 else 0.0
            st = "amber" if dc >= DEMAND_CORR_AMBER else "green"
            checks.append(
                Check(
                    name="demand_following",
                    value=round(dc, 3),
                    status=st,
                    explanation=(
                        f"Spend and KPI move together with correlation {dc:.2f}. If budgets are set "
                        "from sales, the model can mistake demand for ad effect."
                    ),
                )
            )
            if st != "green":
                actions.append((1, RECORD_BUDGETS))
            detect = float(w.std() * ASSUMED_ROI / kpi_resid_sd) if kpi_resid_sd > 0 else 0.0
            st = "green" if detect >= DETECT_AMBER else "amber" if detect >= DETECT_RED else "red"
            checks.append(
                Check(
                    name="detectability",
                    value=round(detect, 3),
                    status=st,
                    explanation=(
                        "How big this channel's week-to-week effect would be next to KPI noise, "
                        f"assuming ROI of {ASSUMED_ROI:g}: {detect:.2f} (aim for {DETECT_AMBER}+)."
                    ),
                )
            )
            if st != "green":
                actions.append(
                    (ORDER[st], "Run a geo holdout or scale test, sized by power analysis.")
                )
        else:
            checks.append(
                Check(
                    name="kpi",
                    value=None,
                    status="red",
                    explanation="The KPI data isn't usable yet, so no channel can be measured.",
                )
            )
            actions.append((2, "Fix the KPI data first: see the KPI checks."))

        share = float(s.sum() / total_spend) if total_spend > 0 else 0.0
        st = "green" if share >= SHARE_AMBER else "amber"
        checks.append(
            Check(
                name="spend_share",
                value=round(share, 4),
                status=st,
                explanation=f"{share:.1%} of total spend. Small channels get wide intervals.",
            )
        )
        if st != "green":
            actions.append((1, "Accept a wide interval, or group it with a similar channel."))

        status = _worst([ch.status for ch in checks])
        action = max(actions)[1] if actions else None
        out.append(
            ChannelReadiness(
                channel=name, status=status, checks=checks, action=action, tangled_with=tangled
            )
        )

    groups: list[ConfoundedGroup] = []
    seen: set[str] = set()
    by_name = {c.channel: c for c in out}
    for ch in out:
        if ch.tangled_with and ch.channel not in seen:
            members = sorted({ch.channel, *ch.tangled_with})
            seen.update(members)
            idx = [data.channels.index(m) for m in members]
            combined = panel[:, idx].sum(axis=1)
            joint_vif = _vif(combined, np.delete(panel, idx, axis=1))
            other_gates_ok = kpi_ok and all(
                k.status != "red"
                for m in members
                for k in by_name[m].checks
                if k.name in ("history", "geo_coverage")
            )
            joint_ok = bool(joint_vif < VIF_RED and other_gates_ok)
            names = " and ".join(members)
            groups.append(
                ConfoundedGroup(
                    channels=members,
                    explanation=(
                        f"{names} always move together, so the data can't split credit between them."
                        + (
                            " Their combined effect can still be measured."
                            if joint_ok
                            else " Even their combined effect can't be measured from this data."
                        )
                    ),
                    joint_answerable=joint_ok,
                    action=(
                        (
                            f"Report their combined return now. If the split would change a decision, alternate "
                            f"{names} across regions for 6 to 8 weeks, or run a geo test on one."
                        )
                        if joint_ok
                        else (
                            f"Fix the blocking data problems first, then alternate {names} across regions or run "
                            "a geo test on one."
                        )
                    ),
                )
            )

    overall = _worst([c.status for c in out] + [k.status for k in kpi_checks])
    reds = [c.channel for c in out if c.status == "red"]
    ambers = [c.channel for c in out if c.status == "amber"]
    if not kpi_ok:
        summary = "The KPI data isn't usable yet, so nothing can be measured. Fix it first."
    else:
        parts = [f"{len(out) - len(reds) - len(ambers)} of {len(out)} channels are ready to model"]
        if ambers:
            parts.append(f"{', '.join(ambers)} can be modelled with caveats")
        if reds:
            parts.append(f"{', '.join(reds)} can't be answered from this data alone")
        summary = "; ".join(parts) + "."
    return ReadinessReport(
        status=overall,
        summary=summary,
        channels=out,
        groups=groups,
        n_days=T,
        n_geos=G,
        kpi_checks=kpi_checks,
    )
