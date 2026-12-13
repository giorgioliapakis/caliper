"""`caliper data load`: validate, build the model's arrays, freeze a snapshot and
record the load as a run (D113).

The arrays cover exactly the manifest's complete range, every day:
- spend and impressions by geo, day and channel; a missing media row is zero;
  `NATIONAL` media is spread across the geos by population; `UNKNOWN` spend is
  left out of the arrays but counted in `geo_coverage`;
- the KPI by geo and day, with `kpi_observed` false wherever there is no
  observed row (absent or `observed: false`): unobserved, never zero (D111);
- controls by geo, day and control, when given.

Readiness, plans and fits then run on the snapshot id, never on the files.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from caliper.contracts import Actor
from caliper.contracts.data import NATIONAL_GEO, RESERVED_GEOS, UNKNOWN_GEO, DataManifest
from caliper.data.source import Source
from caliper.data.validate import DataReport, validate
from caliper.engines import MMMDataset

LOAD_ENGINE = "data_load"


def to_dataset(src: Source, m: DataManifest) -> MMMDataset:
    """The model's arrays from a validated source."""
    con = src.con
    start, end = m.complete.start, m.complete.end
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    geo_rows = con.execute(
        f"SELECT geo_id, population FROM geos WHERE geo_id NOT IN {RESERVED_GEOS} ORDER BY geo_id"
    ).fetchall()
    geos = [g for g, _ in geo_rows]
    pop = np.array([float(p) for _, p in geo_rows])
    listed = {r[0] for r in con.execute("SELECT channel_id FROM channels").fetchall()}
    rng = [start, end]
    media = con.execute(
        "SELECT date, geo_id, channel_id, sum(spend), sum(impressions), count(impressions) "
        # ordered, so sums (geo_coverage) add up in the same order every time and the
        # content-addressed snapshot id is the same for the same data
        "FROM media_daily WHERE date BETWEEN ? AND ? GROUP BY ALL ORDER BY 1, 2, 3",
        rng,
    ).fetchall()
    spent = {c for _, _, c, s, _, _ in media if s and s > 0 and c in listed}
    chans = sorted(spent)
    gi = {g: i for i, g in enumerate(geos)}
    ti = {d: i for i, d in enumerate(days)}
    ci = {c: i for i, c in enumerate(chans)}
    G, T, C = len(geos), len(days), len(chans)
    spend = np.zeros((G, T, C))
    imps = np.zeros((G, T, C))
    any_imps = False
    weights = pop / pop.sum() if G and pop.sum() > 0 else np.zeros(G)
    known = dict.fromkeys(chans, 0.0)
    total = dict.fromkeys(chans, 0.0)
    for d, g, c, s, im, n_im in media:
        if c not in ci or d not in ti:
            continue
        t, k = ti[d], ci[c]
        s, im = float(s or 0.0), float(im or 0.0)
        any_imps = any_imps or n_im > 0
        total[c] += s
        if g == NATIONAL_GEO:
            spend[:, t, k] += s * weights
            imps[:, t, k] += im * weights
            known[c] += s
        elif g in gi:
            spend[gi[g], t, k] += s
            imps[gi[g], t, k] += im
            known[c] += s
        # UNKNOWN: in total only
    kpi = np.zeros((G, T))
    observed = np.zeros((G, T), dtype=bool)
    for d, g, v in con.execute(
        "SELECT date, geo_id, value FROM kpi_daily WHERE kpi_name = ? AND observed "
        "AND value IS NOT NULL AND date BETWEEN ? AND ? ORDER BY 1, 2, 3",
        [m.kpi.name, start, end],
    ).fetchall():
        if g in gi and d in ti:
            kpi[gi[g], ti[d]] += float(v)
            observed[gi[g], ti[d]] = True
    controls, names = None, []
    if "controls_daily" in src.present:
        names = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT control_name FROM controls_daily ORDER BY 1"
            ).fetchall()
        ]
        if names:
            ki = {n: i for i, n in enumerate(names)}
            controls = np.zeros((G, T, len(names)))
            for d, g, n, v in con.execute(
                "SELECT date, geo_id, control_name, value FROM controls_daily "
                "WHERE date BETWEEN ? AND ? AND value IS NOT NULL ORDER BY 1, 2, 3, 4",
                rng,
            ).fetchall():
                if g in gi and d in ti:
                    controls[gi[g], ti[d], ki[n]] = float(v)
    return MMMDataset(
        dates=days,
        geos=geos,
        channels=chans,
        kpi=kpi,
        spend=spend,
        population=pop,
        exposure=imps if any_imps else None,
        controls=controls,
        control_names=names,
        revenue_per_kpi=None if m.kpi.is_revenue else m.kpi.revenue_per_kpi,
        kpi_observed=observed,
        geo_coverage={c: (known[c] / total[c] if total[c] > 0 else 1.0) for c in chans},
    )


def summarize(ds: MMMDataset) -> dict[str, Any]:
    """What a load produced, from the snapshot alone (so `caliper replay` can check it)."""
    spend = ds.spend.sum(axis=(0, 1)) if ds.channels else np.zeros(0)
    obs = ds.kpi_observed if ds.kpi_observed is not None else np.ones(ds.kpi.shape, bool)
    return {
        "first_day": ds.dates[0].isoformat() if ds.dates else None,
        "last_day": ds.dates[-1].isoformat() if ds.dates else None,
        "days": len(ds.dates),
        "geos": len(ds.geos),
        "channels": [
            {
                "channel_id": c,
                "spend_in_geos": round(float(spend[i]), 2),
                "geo_coverage": round(float(ds.geo_coverage.get(c, 1.0)), 6),
            }
            for i, c in enumerate(ds.channels)
        ],
        "kpi_observed_share": round(float(obs.mean()), 6) if obs.size else 0.0,
        "kpi_total_observed": round(float(ds.kpi[obs].sum()), 2),
        "controls": ds.control_names,
        "has_exposure": ds.exposure is not None,
    }


def load(
    session: Session,
    source: str | Path,
    *,
    manifest: Path | None = None,
    schema: str | None = None,
    workspace_id: str,
    actor: Actor | None = None,
    cfg=None,  # noqa: ANN001
    promote: bool = True,
) -> tuple[DataReport, dict[str, Any] | None]:
    """Validate; if there are no errors, freeze and record. Returns the report
    and, when loaded, {snapshot_id, run_id, ...summary}. The data belongs to
    `workspace_id`: only that workspace's readiness, plans and data health see it (D100).

    `promote=False` records a **reference-only** load (D194): the snapshot can be fitted
    with `--snapshot` (e.g. a `--clean`, gap-free copy for a Meridian reference fit), but
    it never becomes the workspace's current data, so readiness, data health and fits
    without `--snapshot` keep reading the newest promoted load."""
    from caliper import analyses
    from caliper.datasets import freeze

    report, src = validate(source, manifest, schema)
    if not report.ok:
        return report, None
    m = report.manifest
    ds = to_dataset(src, m)
    snap = freeze(session, ds, workspace_id=workspace_id, cfg=cfg)
    experiments = []
    if "experiments" in src.present:
        cur = src.con.execute("SELECT COLUMNS(c -> NOT starts_with(c, '_has_')) FROM experiments")
        cols = [d[0] for d in cur.description]
        experiments = [
            {
                k: (v.isoformat() if hasattr(v, "isoformat") else v)
                for k, v in zip(cols, r, strict=True)
            }
            for r in cur.fetchall()
        ]
    run_id, out = analyses.record(
        session,
        LOAD_ENGINE,
        snap,
        actor or Actor(kind="system", id="cli"),
        workspace_id=workspace_id,
        params={
            "origin": report.origin,
            "manifest": m.model_dump(mode="json"),
            "data_through": m.complete.end.isoformat(),
            "warnings": sorted({f.code for f in report.warnings}),
            # What data health shows: the validator's words, without the example rows.
            "warning_details": [
                {k: v for k, v in f.as_dict().items() if k != "examples"} for f in report.warnings
            ],
            "experiments": experiments,
            # only when set, so every other load's manifest is unchanged
            **({"reference_only": True} if not promote else {}),
            **({"channel_flags": flags} if (flags := _channel_flags(report)) else {}),
            **({"channel_active": act} if (act := _channel_active(src)) else {}),
            # what the experiment guard maps platform regions and campaigns by (D412)
            **({"geo_names": gn} if (gn := _geo_names(src)) else {}),
            **({"channel_platforms": cp} if (cp := _channel_platforms(src)) else {}),
        },
        reason=f"{'reference-only ' if not promote else ''}data load from {report.origin}",
    )
    return report, {"snapshot_id": snap, "run_id": run_id, "promoted": promote, **out}


def _channel_flags(report: DataReport) -> dict[str, list[str]]:
    """Per channel, the warning codes that named it (from each finding's examples), so data
    health can show a flagged channel as flagged."""
    out: dict[str, set[str]] = {}
    for f in report.warnings:
        for ex in f.examples:
            if isinstance(ex, dict) and isinstance(ex.get("channel_id"), str):
                out.setdefault(ex["channel_id"], set()).add(f.code)
    return {c: sorted(v) for c, v in sorted(out.items())}


def _channel_active(src) -> dict[str, dict[str, str | None]]:  # noqa: ANN001
    """Each channel's declared `active_from`/`active_to` (D195), when any is declared."""
    cols = [c for c in ("active_from", "active_to") if c in (src.columns.get("channels") or [])]
    if "channels" not in src.present or not cols:
        return {}
    rows = src.con.execute(f"SELECT channel_id, {', '.join(cols)} FROM channels").fetchall()
    out: dict[str, dict[str, str | None]] = {}
    for r in rows:
        vals = dict(zip(cols, r[1:], strict=True))
        if any(v is not None for v in vals.values()):
            out[r[0]] = {
                k: (vals[k].isoformat() if vals.get(k) is not None else None)
                for k in ("active_from", "active_to")
            }
    return out


def _geo_names(src) -> dict[str, dict[str, str | None]]:  # noqa: ANN001
    """Each geo's declared name and country, when the geos table has them."""
    cols = [c for c in ("name", "country") if c in (src.columns.get("geos") or [])]
    if "geos" not in src.present or not cols:
        return {}
    rows = src.con.execute(f"SELECT geo_id, {', '.join(cols)} FROM geos ORDER BY 1").fetchall()
    return {r[0]: dict(zip(cols, r[1:], strict=True)) for r in rows}


def _channel_platforms(src) -> dict[str, str]:  # noqa: ANN001
    """Each channel's declared ad platform, when the channels table has one."""
    if "channels" not in src.present or "platform" not in (src.columns.get("channels") or []):
        return {}
    rows = src.con.execute("SELECT channel_id, platform FROM channels ORDER BY 1").fetchall()
    return {r[0]: r[1] for r in rows if r[1]}


def load_params(session: Session, workspace_id: str, snapshot_id: str) -> dict:
    """The params of the workspace's newest load of this snapshot (promoted first)."""
    from caliper.db.models import Run

    newest = (
        _loads(workspace_id)
        .where(Run.data_snapshot_id == snapshot_id)
        .order_by(Run.created_at.desc(), Run.id.desc())
        .limit(1)
    )
    run = (
        session.scalars(
            newest.where(Run.manifest["params"]["reference_only"].astext.is_(None))
        ).first()
        or session.scalars(newest).first()
    )
    return ((run.manifest or {}).get("params") or {}) if run else {}


def _loads(workspace_id: str):
    from caliper.db.models import Run

    return select(Run).where(
        Run.engine == LOAD_ENGINE, Run.status == "succeeded", Run.workspace_id == workspace_id
    )


def latest_load(session: Session, workspace_id: str):  # noqa: ANN201 - Run | None
    """The workspace's newest successful, promoted `caliper data load` run: its current
    data. Only its own: a load recorded for another workspace, or for none, is never this
    one's data (D100). A reference-only load (`--no-promote`, D194) never is either; it's
    fitted only by its snapshot id."""
    from caliper.db.models import Run

    q = (
        _loads(workspace_id)
        .where(Run.manifest["params"]["reference_only"].astext.is_(None))
        .order_by(Run.created_at.desc(), Run.id.desc())
        .limit(1)
    )
    return session.scalars(q).first()


def declared_active(session: Session, workspace_id: str, snapshot_id: str) -> dict:
    """The channels' declared live ranges (D195) recorded by this workspace's newest
    promoted load of the snapshot, the one that is (or was) its current data. A
    reference-only load (`--no-promote`, D194) of the same snapshot never overrides it;
    its own declarations count only when the snapshot was never promoted. {} if none."""
    from caliper.db.models import Run

    newest = (
        _loads(workspace_id)
        .where(Run.data_snapshot_id == snapshot_id)
        .order_by(Run.created_at.desc(), Run.id.desc())
        .limit(1)
    )
    run = (
        session.scalars(
            newest.where(Run.manifest["params"]["reference_only"].astext.is_(None))
        ).first()
        or session.scalars(newest).first()
    )
    return ((run.manifest or {}).get("params") or {}).get("channel_active") or {} if run else {}


def latest_snapshot(session: Session, workspace_id: str) -> str | None:
    """The snapshot of the workspace's newest successful data load."""
    run = latest_load(session, workspace_id)
    return run.data_snapshot_id if run is not None else None


def loaded_in(session: Session, snapshot_id: str, workspace_id: str) -> bool:
    """Whether the workspace loaded this snapshot. Snapshots are content-addressed, so
    two workspaces loading the same files share one; each still has its own load run."""
    from caliper.db.models import Run

    q = _loads(workspace_id).where(Run.data_snapshot_id == snapshot_id).limit(1)
    return session.scalars(q).first() is not None


__all__ = [
    "LOAD_ENGINE",
    "UNKNOWN_GEO",
    "latest_load",
    "latest_snapshot",
    "load",
    "loaded_in",
    "summarize",
    "to_dataset",
]
