"""Platform lift studies, imported where the platform offers them (D415).

A finished lift study (Meta's conversion lift) is read once and recorded as a run
(`readout` kind, engine `lift_import`) whose params hold the studies as data-contract
`experiments` rows: kind `platform_lift`, unit `incremental_kpi`, the platform's own
interval. `caliper fit --calibrate --readout <run>` then calibrates with them as with a
geo readout. Only a study of the data's KPI is imported: the same outcome measured the
same way (a count, or value in the data's currency); the rest are listed as skipped. The platform measured them; Caliper only copies the numbers, so the run's
replay checks the recorded rows, not a recomputation.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from caliper import audit as audit_log
from caliper.contracts import Actor, Diagnostics, EngineInfo, Estimate, RunKind, RunResult, RunStatus
from caliper.guard.clients import LiftStudy
from caliper.guard.context import connect
from caliper.guard.errors import GuardError

LIFT_ENGINE = EngineInfo(name="lift_import", version="1")


def rows_hash(rows: list[dict[str, Any]]) -> str:
    body = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def _norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def mismatch(
    study: LiftStudy, kpi: dict[str, Any], currency: str | None, objective: str | None
) -> str | None:
    """Why a study's outcome isn't the data's KPI, or None when it is. The study must
    measure the same event (its name is the KPI's, or the one a person named with
    --objective) the same way: a count for a count KPI, money in the data's currency
    for a revenue KPI."""
    name = kpi.get("name")
    wanted = objective or name
    if _norm(study.objective) != _norm(wanted):
        return f"measured '{study.objective}', not '{wanted}'" + (
            "" if objective else " (the KPI); name the outcome with --objective if it's the same"
        )
    want = "value" if kpi.get("is_revenue") else "count"
    if study.measure != want:
        got = study.measure or "an unknown measure"
        return f"measured {got}, but the KPI is a {'revenue' if want == 'value' else 'count'}"
    if want == "value" and (study.currency or "").upper() != (currency or "").upper():
        return f"measured value in {study.currency or 'an unknown currency'}, not {currency}"
    return None


def lift_rows(
    session: Session,
    workspace_id: str,
    platform: str,
    snapshot_id: str,
    objective: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The calibration rows, and why any other finished study was left out."""
    from caliper.config import load_config
    from caliper.data.load import load_params

    params = load_params(session, workspace_id, snapshot_id)
    manifest = params.get("manifest") or {}
    kpi = manifest.get("kpi") or {}
    if not kpi.get("name"):
        raise GuardError(
            "E_LIFT_NO_KPI",
            "The snapshot doesn't say what its KPI is, so a study can't be matched to it.",
            hint="Reload the data with a dataset.yaml that defines `kpi`.",
        )
    client = connect(platform, load_config().guard, params)
    client.check_credentials()
    by_campaign = {c.id: c.channel for c in client.campaigns()}
    rows, skipped = [], []
    for s in client.lift_studies():
        if s.estimate is None or s.ci_low is None or s.ci_high is None:
            continue
        why = mismatch(s, kpi, manifest.get("reporting_currency"), objective)
        if why:
            skipped.append(f"{platform} study '{s.name}' {why}")
            continue
        channels = sorted({ch for c in s.campaigns if (ch := by_campaign.get(c))})
        if len(channels) != 1:  # a study across channels can't calibrate one channel
            skipped.append(f"{platform} study '{s.name}' covers {len(channels)} channels, not one")
            continue
        rows.append(
            {
                "experiment_id": f"lift_{platform}_{s.id}",
                "channel_id": channels[0],
                "kind": "platform_lift",
                "start_date": s.start.isoformat(),
                "end_date": s.end.isoformat(),
                "geo_ids": None,
                "kpi_name": kpi["name"],
                "estimate": float(s.estimate),
                "ci_low": float(s.ci_low),
                "ci_high": float(s.ci_high),
                "ci_level": float(s.ci_level or 0.9),
                "unit": "incremental_kpi",
                "notes": f"{platform} lift study '{s.name}' on '{s.objective}' "
                f"({s.measure}{', ' + s.currency if s.currency else ''}), "
                "as the platform reported it",
            }
        )
    return rows, skipped


def import_lift(
    session: Session,
    workspace_id: str,
    actor: Actor,
    platform: str,
    snapshot_id: str,
    *,
    objective: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    from caliper.manifest import build_manifest
    from caliper.runs.store import save_result

    rows, skipped = lift_rows(session, workspace_id, platform, snapshot_id, objective)
    if not rows:
        if skipped:
            raise GuardError(
                "E_LIFT_KPI_MISMATCH",
                f"No finished {platform} lift study measures the data's KPI: "
                + "; ".join(skipped)
                + ".",
                hint="Only a study of the same outcome, counted the same way, can calibrate "
                "the model.",
            )
        raise GuardError(
            "E_LIFT_NONE",
            f"No finished {platform} lift study with an interval on one channel.",
            hint="Studies show up here once the platform reports their results.",
        )
    if dry_run:
        return {"run_id": None, "dry_run": True, "experiments": rows, "skipped": skipped}
    manifest = build_manifest(
        RunKind.READOUT,
        LIFT_ENGINE,
        actor,
        params={"platform": platform, "objective": objective, "experiment_rows": rows},
        data_snapshot_id=snapshot_id,
        reason=f"{platform} lift studies imported",
    )
    done = manifest.model_copy(
        update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
    )
    save_result(
        session,
        RunResult(
            manifest=done,
            diagnostics=Diagnostics(converged=True),
            estimates=[
                Estimate(
                    channel=r["channel_id"],
                    metric="incremental_kpi",
                    estimate=r["estimate"],
                    ci_low=r["ci_low"],
                    ci_high=r["ci_high"],
                    ci_level=r["ci_level"],
                )
                for r in rows
            ],
            result_hash=rows_hash(rows),
        ),
        workspace_id=workspace_id,
    )
    audit_log.record(
        session,
        actor,
        "experiment.lift_import",
        target=platform,
        run_ids=[manifest.run_id],
        payload={"experiments": [r["experiment_id"] for r in rows]},
        workspace_id=workspace_id,
    )
    session.flush()
    return {"run_id": manifest.run_id, "dry_run": False, "experiments": rows, "skipped": skipped}


def _replay(manifest):  # noqa: ANN001, ANN202
    done = manifest.model_copy(
        update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
    )
    return RunResult(
        manifest=done,
        diagnostics=Diagnostics(converged=True),
        estimates=[],
        result_hash=rows_hash(manifest.params["experiment_rows"]),
    )


def _register() -> None:
    from caliper.runs import register

    register(LIFT_ENGINE.name)(_replay)


_register()
