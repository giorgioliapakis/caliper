"""Read queries shared by the CLI, HTTP API and MCP server.

Every number leaves here as an `Answer` with its interval, provenance and
caveats, so all three surfaces say the same thing.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from caliper import claims
from caliper.contracts import Answer, Problem
from caliper.contracts.answer import ChannelChange, FitRef, RoiChanges
from caliper.db.models import Run, RunOutput

# Decision-ready and trust-graded are separate questions. Decision-ready says the
# sampler converged and the interval clears break-even (caliper.claims, D191: the one
# definition; for ROI the calibrated interval, D309); the trust grade (M4) says how far the model's claims held up against
# tests and checks. Until a trust report has been run the grade is None, and every
# answer says so (D58).
NOT_GRADED_YET = "Not graded yet: no trust report has been run."
NOT_CONVERGED = "The sampler didn't converge; treat this as unreliable."


def raw_label(ci_level: float | None) -> str:
    """How every surface names the model's own interval next to the calibrated one (D309),
    at the level it was recorded with (None: an older row, read as 90%)."""
    level = 0.9 if ci_level is None else ci_level
    return f"the model's own {level * 100:g}% posterior interval (not calibrated)"


def latest_fits(session: Session, workspace_id: str | None, n: int = 1) -> list[Run]:
    """The workspace's newest succeeded fit runs, newest first. A fit labelled
    `same_result_as` (a cache hit or rerun with an identical result) isn't a new model,
    so it's skipped (D164)."""
    q = (
        select(Run)
        .where(
            Run.kind == "fit",
            Run.status == "succeeded",
            Run.manifest["same_result_as"].astext.is_(None),
        )
        .order_by(Run.created_at.desc(), Run.id.desc())
        .limit(n)
    )
    if workspace_id:
        q = q.where(Run.workspace_id == workspace_id)
    return list(session.scalars(q))


def latest_fit(session: Session, workspace_id: str | None) -> Run | None:
    fits = latest_fits(session, workspace_id, 1)
    return fits[0] if fits else None


def workspace_exists(session: Session, workspace_id: str) -> bool:
    from caliper.db.models import Workspace

    return session.get(Workspace, workspace_id) is not None


def roi_answers(session: Session, run: Run, channel: str | None = None) -> list[Answer]:
    """One fit run's return on ad spend per channel, as Answers with every caveat."""
    q = select(RunOutput).where(RunOutput.run_id == run.id, RunOutput.metric == "roi")
    if channel:
        q = q.where(RunOutput.channel == channel)
    from caliper import interval_calibration as ivc

    converged = bool((run.diagnostics or {}).get("converged"))
    data_through = (run.manifest.get("params") or {}).get("data_through")
    feats = ivc.features_for_run(run.manifest or {}, run.diagnostics)
    answers = []
    for o in session.scalars(q.order_by(RunOutput.channel)):
        caveats = [] if converged else [NOT_CONVERGED]
        if o.trust_grade is None:
            caveats.append(NOT_GRADED_YET)
        cal = ivc.calibrated_block(
            "roi", o.ci_low, o.ci_high, o.ci_level, feats, converged, channel=o.channel
        )
        rule = claims.ruling("roi", o.ci_low, o.ci_high, converged, o.ci_level, cal)
        if cal is not None and rule["raw_ready"] and not cal["decision_ready"]:
            caveats.append(ivc.OPTIMISTIC)
        answers.append(
            Answer(
                question=f"What is {o.channel}'s return on ad spend?",
                channel=o.channel,
                estimate=o.estimate,
                ci_low=o.ci_low,
                ci_high=o.ci_high,
                ci_level=o.ci_level,
                unit="KPI per unit of spend",
                interval_label=raw_label(o.ci_level),
                decision_ready=rule["ready"],
                decision_ready_reason=rule["reason"],
                decision_interval=rule["interval"],
                raw_decision_ready=rule["raw_ready"],
                calibrated_interval=cal,
                trust_grade=o.trust_grade,
                model_version=run.id,
                data_through=data_through,
                caveats=caveats,
                run_ids=[run.id],
            )
        )
    return answers


def channel_roi(
    session: Session, workspace_id: str | None, channel: str | None = None
) -> list[Answer]:
    run = latest_fit(session, workspace_id)
    return roi_answers(session, run, channel) if run else []


# How many recent fits to search for one comparable with the latest.
MAX_FITS_SCANNED = 50


def fit_ref(session: Session, run: Run) -> FitRef:
    """What a fit measured and on which data: the basis for comparing two fits."""
    import json

    from caliper.db.models import DataSnapshot

    m = run.manifest or {}
    params = m.get("params") or {}
    spec = m.get("spec") or {}
    dataset = params.get("dataset")
    data_through = params.get("data_through")
    if data_through is None and run.data_snapshot_id:
        snap = session.get(DataSnapshot, run.data_snapshot_id)
        data_through = snap.data_through if snap else None
    engine = m.get("engine") or {}
    return FitRef(
        run_id=run.id,
        engine=run.engine,
        kpi=spec.get("kpi") or params.get("kpi"),
        spec_hash=run.spec_hash,
        model_hash=_model_hash(spec),
        sampler=spec.get("sampler"),
        dataset=json.dumps(dataset, sort_keys=True) if dataset is not None else None,
        data_from=params.get("data_from"),
        data_through=data_through,
        data_hash=params.get("dataset_hash") or run.data_snapshot_id,
        engine_version=engine.get("version"),
        adapter_version=params.get("adapter_version"),
        compute_variant=params.get("variant"),
    )


def _model_hash(spec: dict) -> str | None:
    """The spec's hash without its sampler settings: the model, not how it was sampled."""
    import hashlib
    import json

    if not spec:
        return None
    model = {k: v for k, v in spec.items() if k != "sampler"}
    return hashlib.sha256(json.dumps(model, sort_keys=True, default=str).encode()).hexdigest()


def _differences(a: FitRef, b: FitRef) -> list[str]:
    """Why fit `b` can't be compared with fit `a`, as plain phrases. Empty if comparable.
    A newer data window on the same dataset is a refresh, which is what we compare. An
    engine or adapter upgrade, or other hardware (D66: the same seed draws differently on
    CPU and GPU), can move estimates with no new data, so those aren't comparable (D103)."""
    out = []
    if a.engine != b.engine:
        out.append(f"a different engine ({b.engine}, now {a.engine})")
    elif a.engine_version != b.engine_version:
        out.append(
            f"a different {a.engine} version ({b.engine_version or 'unknown'}, "
            f"now {a.engine_version or 'unknown'})"
        )
    if a.adapter_version != b.adapter_version:
        out.append(
            f"a different adapter version ({b.adapter_version or 'none'}, "
            f"now {a.adapter_version or 'none'})"
        )
    if a.compute_variant != b.compute_variant:
        out.append(
            f"different compute ({b.compute_variant or 'unknown'}, now {a.compute_variant or 'unknown'})"
        )
    if a.kpi != b.kpi:
        out.append(f"a different KPI ({b.kpi or 'unknown'}, now {a.kpi or 'unknown'})")
    # Sampler settings only change how closely the draws approximate the same posterior
    # (D196): a refit with more draws, to converge, is still the same model.
    same_model = (
        a.model_hash == b.model_hash
        if a.model_hash is not None and b.model_hash is not None
        else a.spec_hash == b.spec_hash
    )
    if not same_model:
        out.append("a different model specification")
    if a.dataset != b.dataset:
        out.append("a different dataset")
    return out


def roi_changes(session: Session, workspace_id: str) -> RoiChanges:
    """How each channel's return on ad spend moved between the latest succeeded fit and
    the newest earlier fit comparable with it (same engine, KPI, spec and dataset; only
    the data refreshed). The pair always includes the latest fit, because the question
    is what changed in the model people are reading now (D62). Empty, with a reason,
    when there's nothing comparable."""
    fits = latest_fits(session, workspace_id, MAX_FITS_SCANNED)
    if not fits:
        return RoiChanges(status="no_fit", reason="No model has been fitted yet.")
    after_run, *earlier = fits
    after = fit_ref(session, after_run)
    if not earlier:
        return RoiChanges(
            status="one_fit",
            reason="Only one model has been fitted, so there's nothing to compare yet.",
            after=after,
        )
    refs = [(r, fit_ref(session, r)) for r in earlier]
    match = next(((r, ref) for r, ref in refs if not _differences(after, ref)), None)
    if match is None:
        why = _differences(after, refs[0][1])
        return RoiChanges(
            status="not_comparable",
            reason="The latest model can't be compared with an earlier one: the previous fit "
            f"used {' and '.join(why)}, and no earlier fit matches it.",
            after=after,
        )
    before_run, before = match
    old = {a.channel: a for a in roi_answers(session, before_run)}
    new = {a.channel: a for a in roi_answers(session, after_run)}
    same_data = (
        before.data_hash is not None
        and before.data_hash == after.data_hash
        and (before.data_from, before.data_through) == (after.data_from, after.data_through)
    )
    return RoiChanges(
        status="compared",
        change_kind="refit" if same_data else "data_refresh",
        note=_change_note(before, after, same_data),
        before=before,
        after=after,
        channels=[
            ChannelChange(channel=ch, before=old.get(ch), after=new.get(ch))
            for ch in sorted(old.keys() | new.keys())
        ],
    )


def _sampler_text(sampler: dict | None) -> str:
    if not sampler:
        return "unknown"
    keys = ("chains", "warmup", "draws", "seed")
    return ", ".join(f"{k} {sampler[k]}" for k in keys if k in sampler)


def _change_note(before: FitRef, after: FitRef, same_data: bool) -> str:
    resampled = (before.sampler or {}) != (after.sampler or {})
    if same_data and resampled:
        return (
            "A refit on the same data with other sampler settings "
            f"({_sampler_text(before.sampler)}, now {_sampler_text(after.sampler)}): the same "
            "model, so any movement is Monte Carlo noise or better mixing, not new evidence."
        )
    if same_data:
        return (
            "A refit on the same data: any movement is the sampler's Monte Carlo noise, "
            "not new evidence."
        )
    return (
        "A data refresh: the later fit read newer data with the same model, engine and compute"
        + (f", and other sampler settings ({_sampler_text(after.sampler)})." if resampled else ".")
    )


def roi_changes_guidance(out: RoiChanges) -> tuple[list[Problem], list[str]]:
    """Warnings and next steps for `roi_changes` when nothing was compared."""
    if out.status == "compared":
        return [], []
    code, step = {
        "no_fit": ("W_NO_FIT", "caliper fit --engine meridian ..."),
        "one_fit": ("W_ONE_FIT", "Refit when new data lands; changes show from the second fit on."),
        "not_comparable": (
            "W_NOT_COMPARABLE",
            "Refit the latest model's specification on refreshed data; changes show from then on.",
        ),
    }[out.status]
    return [Problem(code=code, message=out.reason or "")], [step]


def _iso(v: Any) -> str | None:
    """ISO 8601, with an offset for every timestamp. Load times (`_loaded_at`) are stored
    as naive UTC; without the offset a browser reads them as local time."""
    if v is None:
        return None
    if isinstance(v, datetime) and v.tzinfo is None:
        v = v.replace(tzinfo=UTC)
    return v.isoformat()


def data_health(session: Session, workspace_id: str) -> dict[str, Any]:
    """What the workspace's newest data load holds (D100, D113). Missing days are null.

    - `complete`: the range the company vouched for in `dataset.yaml`; the model
      reads exactly these days.
    - `last_observed_kpi_day` and `kpi_observed_share`: the KPI is unobserved, not
      zero, where there was no observed row (D111).
    - per channel, `geo_coverage`: the share of its spend placed in a geo, not UNKNOWN.
    - `warnings`: what the validator flagged when the data was loaded.

    Only this workspace's loads count. Everything comes from `_newest_load`, so this is
    the one place that knows where loaded data lives."""
    load = _newest_load(session, workspace_id)
    if load is None:
        return {
            "workspace_id": workspace_id,
            "loaded": False,
            "load": None,
            "brand": None,
            "kpi": None,
            "complete": None,
            "last_observed_kpi_day": None,
            "kpi_observed_share": None,
            "geos": 0,
            "channels": [],
            "warnings": [],
        }
    run, data = load
    params = (run.manifest or {}).get("params") or {}
    manifest = params.get("manifest") or {}
    kpi = manifest.get("kpi") or {}
    channels: list[dict[str, Any]] = []
    last_kpi = None
    flags = params.get("channel_flags") or {}
    declared = params.get("channel_active") or {}
    if data is not None:
        spend = data.spend.sum(axis=0)  # (T, C), placed in geos
        for i, c in enumerate(data.channels):
            days = [data.dates[t] for t in range(len(data.dates)) if spend[t, i] > 0]
            placed = float(spend[:, i].sum())
            cov = float(data.geo_coverage.get(c, 1.0))
            channels.append(
                {
                    "channel_id": c,
                    "spend": placed / cov if cov > 0 else placed,
                    "spend_in_geos": placed,
                    "geo_coverage": cov,
                    "first_spend_day": _iso(days[0]) if days else None,
                    "last_spend_day": _iso(days[-1]) if days else None,
                    # the validator's warnings that named this channel when it was loaded
                    "flags": flags.get(c, []),
                    # its declared live range in `channels` (D195), when declared
                    "active_from": (declared.get(c) or {}).get("active_from"),
                    "active_to": (declared.get(c) or {}).get("active_to"),
                }
            )
        observed = data.kpi_observed if data.kpi_observed is not None else None
        if observed is not None and observed.any():
            last_kpi = data.dates[int(observed.any(axis=0).nonzero()[0].max())]
    complete = manifest.get("complete")
    return {
        "workspace_id": workspace_id,
        "loaded": True,
        "load": {
            "run_id": run.id,
            "snapshot_id": run.data_snapshot_id,
            "loaded_at": _iso(run.created_at),
            "origin": params.get("origin"),
            # False when the snapshot's object isn't in this storage: only the load's
            # manifest and warnings are known then.
            "snapshot_available": data is not None,
        },
        "brand": manifest.get("brand"),
        "kpi": {"name": kpi.get("name"), "is_revenue": kpi.get("is_revenue")} if kpi else None,
        "complete": {"start": complete["start"], "end": complete["end"]} if complete else None,
        "last_observed_kpi_day": _iso(last_kpi),
        "kpi_observed_share": _observed_share(data),
        "geos": len(data.geos) if data is not None else None,
        "channels": channels,
        "warnings": params.get("warning_details")
        or [{"code": code, "message": None, "hint": None} for code in params.get("warnings", [])],
    }


def _observed_share(data: Any) -> float | None:
    """Share of the complete range's geo-days with an observed KPI."""
    if data is None or not data.kpi.size:
        return None
    if data.kpi_observed is None:
        return 1.0
    return float(data.kpi_observed.mean())


def brand_timezone(session: Session, workspace_id: str) -> str:
    """The IANA zone the brand reports in: the newest load's `dataset.yaml` timezone,
    else `[brand] reporting_timezone` in caliper.toml. Dates people read (decided, effective
    from, "today" for budgets) are shown in it."""
    from caliper.config import load_config
    from caliper.data import latest_load

    run = latest_load(session, workspace_id)
    m = (run.manifest or {}) if run is not None else {}
    tz = ((m.get("params") or {}).get("manifest") or {}).get("timezone")
    return tz or load_config().brand.reporting_timezone


def _newest_load(session: Session, workspace_id: str):  # noqa: ANN202
    """(run, dataset or None) for the workspace's newest data load, or None. The
    dataset is None when the snapshot's object isn't in this storage."""
    from caliper.data import latest_load
    from caliper.datasets import load_snapshot

    run = latest_load(session, workspace_id)
    if run is None:
        return None
    try:
        data = load_snapshot(session, run.data_snapshot_id)
    except (FileNotFoundError, KeyError, ValueError):
        data = None
    return run, data


# Readiness needs at least this many days before the checks mean anything.
MIN_READINESS_DAYS = 28


def readiness(
    session: Session, workspace_id: str, kpi_name: str = "revenue"
) -> dict[str, Any] | None:
    """The readiness report: computed live from the newest data load (D113) when
    it holds enough data, otherwise the last report saved in the workspace
    settings (the demo seed saves one). None when neither exists. The KPI is
    the loaded dataset's; `kpi_name` is kept for callers."""
    from caliper.data import latest_snapshot
    from caliper.data.load import declared_active
    from caliper.datasets import load_snapshot
    from caliper.db.models import Workspace
    from caliper.readiness import assess

    snap = latest_snapshot(session, workspace_id)
    data = None
    if snap is not None:
        try:
            data = load_snapshot(session, snap)
        except (FileNotFoundError, KeyError, ValueError):
            data = None  # the snapshot's object isn't in this storage: use the saved report
    if data is not None and data.channels and len(data.dates) >= MIN_READINESS_DAYS:
        return {
            "source": "live",
            "computed_at": None,
            "note": None,
            "report": assess(data, declared_active(session, workspace_id, snap)).model_dump(
                mode="json"
            ),
        }
    ws = session.get(Workspace, workspace_id)
    saved = (ws.settings or {}).get("readiness") if ws else None
    return saved or None


def runs(
    session: Session, workspace_id: str, kind: str | None = None, limit: int = 10
) -> list[dict[str, Any]]:
    """Recent runs with the plain-English reason and data freshness."""
    q = (
        select(Run)
        .where(Run.workspace_id == workspace_id)
        .order_by(Run.created_at.desc())
        .limit(limit)
    )
    if kind:
        q = q.where(Run.kind == kind)
    return [
        {
            "run_id": r.id,
            "kind": r.kind,
            "status": r.status,
            "engine": r.engine,
            "reason": (r.manifest or {}).get("reason"),
            "data_through": ((r.manifest or {}).get("params") or {}).get("data_through"),
            "converged": (r.diagnostics or {}).get("converged"),
            "cache_hit": (r.manifest or {}).get("cache_hit"),
            "same_result_as": (r.manifest or {}).get("same_result_as"),
            "created_at": _iso(r.created_at),
            "finished_at": _iso(r.finished_at),
        }
        for r in session.scalars(q)
    ]


def run_detail(session: Session, run_id: str) -> dict[str, Any] | None:
    """One run's summary and its outputs (estimates with intervals)."""
    r = session.get(Run, run_id)
    if r is None:
        return None
    outputs = session.scalars(
        select(RunOutput).where(RunOutput.run_id == run_id).order_by(RunOutput.id)
    )
    return {
        "run_id": r.id,
        "kind": r.kind,
        "status": r.status,
        "engine": r.engine,
        "reason": (r.manifest or {}).get("reason"),
        "created_at": _iso(r.created_at),
        "outputs": [
            {
                "channel": o.channel,
                "geo": o.geo,
                "metric": o.metric,
                "estimate": o.estimate,
                "ci_low": o.ci_low,
                "ci_high": o.ci_high,
                "ci_level": o.ci_level,
            }
            for o in outputs
        ],
    }


def activity(
    session: Session, workspace_id: str, limit: int = 20, action: str | None = None
) -> list[dict[str, Any]]:
    """The workspace's audit trail, newest first: who did what, when and why."""
    from caliper.db.models import AuditLog

    q = (
        select(AuditLog)
        .where(AuditLog.workspace_id == workspace_id)
        .order_by(AuditLog.ts.desc(), AuditLog.id.desc())
        .limit(limit)
    )
    if action:
        q = q.where(AuditLog.action == action)
    return [
        {
            "ts": _iso(a.ts),
            "actor": f"{a.actor_kind}:{a.actor_id}",
            "action": a.action,
            "target": a.target,
            "reason": a.reason,
            "run_ids": a.run_ids or [],
        }
        for a in session.scalars(q)
    ]
