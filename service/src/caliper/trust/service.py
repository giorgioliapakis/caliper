"""The trust report for a recorded fit: the CLI's, the MCP tool's, the API's and replay's
one path (D510).

`record_report` refits the fit's manifest on its frozen snapshot with its own seed and its
pointwise log-likelihood (the core is bit-identical per seed: the result hash is
checked, so these are the run's draws), runs the checks (`report.build`), and records
the report as a `trust_report` run (kind report, parent the fit) whose params hold the
options, the business model and the geo-test readouts it used. The full report (with
timing) is kept in object storage under the run id, and the fit's ROI rows get their
grades (`RunOutput.trust_grade`), so every surface that reads an answer shows them.
`caliper replay` recomputes it; timing is left out of the hashed output.

Reading (`latest_report`, `get_report`) never computes: the MCP tool and the app only
read stored reports.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

from caliper.trust.report import Options, build, refused

ENGINE_NAME = "trust_report"
ENGINE_VERSION = "5"  # 2: fit checks (D665); 3: refit (D666); 4: prior (D667); 5: D687

#: Business models the recoverability table knows (D501), and words that name them in a
#: brand's intake (`business_model` is free text there).
BUSINESS_MODELS = ("dtc", "omnichannel", "saas", "mobile_app", "b2b", "marketplace", "qsr", "plg")
_WORDS = (
    ("plg", r"\bplg\b|product[- ]led|freemium"),
    ("mobile_app", r"\bapps?\b|mobile"),
    ("saas", r"\bsaas\b|subscription software|software"),
    ("b2b", r"\bb2b\b|business[- ]to[- ]business|enterprise|lead gen"),
    ("marketplace", r"marketplace|two[- ]sided"),
    ("qsr", r"\bqsr\b|quick[- ]service|restaurant|fast food|food delivery"),
    ("omnichannel", r"omni|retail \+|stores? and online|retail and online|bricks"),
    ("dtc", r"\bdtc\b|\bd2c\b|direct[- ]to[- ]consumer|e-?commerce|online store"),
)


class TrustError(Exception):
    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.hint = hint


def business_model_of(text: str | None) -> str | None:
    """A business model key from free text (an intake's), or None if none is named."""
    if not text:
        return None
    t = text.strip().lower()
    if t in BUSINESS_MODELS:
        return t
    for key, pat in _WORDS:
        if re.search(pat, t):
            return key
    return None


def _intake_business_model(session, workspace: str) -> tuple[str | None, str | None]:
    """The business model of the workspace's latest measurement plan's intake."""
    from sqlalchemy import select

    from caliper.db.models import Run

    q = (
        select(Run)
        .where(Run.workspace_id == workspace, Run.engine == "plan", Run.status == "succeeded")
        .order_by(Run.created_at.desc())
        .limit(1)
    )
    run = session.scalar(q)
    if run is None:
        return None, None
    text = (((run.manifest or {}).get("params") or {}).get("intake") or {}).get("business_model")
    key = business_model_of(text)
    return key, (f'the measurement plan\'s intake ("{text}")' if key else None)


def _as_roi(session, workspace: str, row: dict, spec, snapshot_id: str | None, cache: dict):
    """An `incremental_kpi` row (an imported platform lift study, D415) as ROI, the way
    calibration converts it (`caliper.calibration.calibrate`, D202): divided by the
    channel's spend in the test's geos and days, times revenue per KPI unit for a
    non-revenue KPI. The interval scales with it. (None, why) where calibration would
    skip it: another KPI, no spend, days outside the data, no revenue per KPI."""
    from statistics import NormalDist

    from caliper.calibration import calibrate
    from caliper.datasets import load_snapshot
    from caliper.experiments.store import kpi_of

    if snapshot_id is None or spec is None:
        return None, "the fit has no snapshot to read the test's spend from"
    if "data" not in cache:
        try:
            cache["data"] = load_snapshot(session, snapshot_id)
        except ValueError as exc:
            cache["data"] = None
            cache["why"] = f"the fit's snapshot can't be read ({exc})"
        except Exception as exc:  # noqa: BLE001 - a store failure: the envelope
            raise TrustError(
                "E_TRUST_DATA",
                f"The fit's data snapshot {snapshot_id} couldn't be read: "
                f"{type(exc).__name__}: {exc}"[:500],
                hint="Check the object store (storage.url in caliper.toml).",
            ) from exc
        cache["kpi"] = kpi_of(session, snapshot_id, workspace)
    if cache["data"] is None:
        return None, cache["why"]
    _spec, rep = calibrate(spec, cache["data"], [row], cache["kpi"])
    if rep.skipped:
        return None, rep.skipped[0].reason
    src = rep.channels[0].calibration.experiments[0]
    z = NormalDist().inv_cdf(0.5 + float(row.get("ci_level") or 0.9) / 2)
    se = (float(row["ci_high"]) - float(row["ci_low"])) / (2 * z)
    f = src.roi_se / se  # the conversion is linear: the interval scales by the same factor
    return {
        "estimate": float(row["estimate"]) * f,
        "ci_low": float(row["ci_low"]) * f,
        "ci_high": float(row["ci_high"]) * f,
        "converted_from": "incremental_kpi",
    }, None


def _tests(
    session,
    workspace: str,
    channels: list[str],
    spec=None,
    snapshot_id: str | None = None,
) -> tuple[dict[str, dict], list[str]]:
    """Per channel, its latest geo test or lift study readout in ROI with an interval
    (holdout readouts and imported lift studies: `readout_rows`). Imported lift studies
    report incremental KPI and are converted to ROI as calibration does (`_as_roi`).
    Also returns why any readout on a model channel wasn't used."""
    from sqlalchemy import select

    from caliper.db.models import Run
    from caliper.experiments.store import readout_rows

    runs = session.scalars(
        select(Run)
        .where(Run.workspace_id == workspace, Run.kind == "readout", Run.status == "succeeded")
        .order_by(Run.created_at)
    ).all()
    out: dict[str, dict] = {}
    skipped: list[str] = []
    cache: dict = {}
    for run in runs:
        try:
            rows = readout_rows(session, workspace, [run.id])
        except Exception:  # noqa: BLE001 - a readout that can't calibrate (a scale test) is skipped
            continue
        for r in rows:
            ch = r.get("channel_id")
            if ch not in channels or r.get("ci_low") is None or r.get("ci_high") is None:
                continue
            if r.get("unit") == "roi":
                got = {
                    "estimate": float(r["estimate"]),
                    "ci_low": float(r["ci_low"]),
                    "ci_high": float(r["ci_high"]),
                }
            elif r.get("unit") == "incremental_kpi":
                got, why = _as_roi(session, workspace, r, spec, snapshot_id, cache)
                if got is None:
                    skipped.append(f"{r.get('experiment_id')} ({ch}): {why}")
                    continue
            else:
                skipped.append(f"{r.get('experiment_id')} ({ch}): a {r.get('unit')} readout")
                continue
            out[ch] = {
                **got,
                "ci_level": float(r.get("ci_level") or 0.9),
                "readout_run_id": run.id,
                "experiment_id": r.get("experiment_id"),
            }
    return out, skipped


def _in_workspace(row, workspace: str | None) -> bool:
    """A run belongs to `workspace`; a run recorded with no workspace (an older local
    run) only to the default one. `workspace=None` is replay's: the run's own."""
    if workspace is None:
        return True
    return row.workspace_id == workspace or (row.workspace_id is None and workspace == "default")


def _fit_run(session, run_id: str, workspace: str | None):
    from caliper.db.models import Run
    from caliper.runs.store import load_manifest

    row = session.get(Run, run_id)
    if row is None or not _in_workspace(row, workspace):
        raise TrustError(
            "E_RUN_NOT_FOUND",
            f"No fit {run_id} in workspace {workspace}.",
            hint="List fits: caliper runs list",
        )
    got = load_manifest(session, run_id)
    if got is None:
        raise TrustError("E_RUN_NOT_FOUND", f"No run {run_id}.")
    manifest, result_hash = got
    if str(manifest.kind) != "fit":
        raise TrustError("E_NOT_A_FIT", f"Run {run_id} is a {manifest.kind}, not a fit.")
    if manifest.engine.name != "caliper":
        raise TrustError(
            "E_TRUST_ENGINE",
            f"Run {run_id} was fitted by {manifest.engine.name}; the trust report refits with "
            "the Caliper engine (its ensemble, backtests and influence checks are refits).",
            hint="Fit the same spec with --engine caliper, then run the trust report on that run.",
        )
    return row, manifest, result_hash


def stable(report: dict) -> dict:
    """The report without wall times, which a replay can't reproduce (hashed)."""

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in ("seconds", "timing")}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    return strip(report)


def compute(
    session,
    fit_run_id: str,
    options: Options,
    business_model: str | None,
    business_model_source: str | None,
    tests: dict[str, dict],
    workspace: str | None = None,
    fit_checks: bool = True,
    refit_stability: bool = True,
    prior_sensitivity: bool = True,
    recalibrated: bool = True,
) -> dict:
    """The report for a fit (computes; records nothing). `fit_checks=False` is a version 1
    report's, recorded before the fit checks (D665); `refit_stability=False` a version 2
    report's, recorded before refit stability (D666); `prior_sensitivity=False` a version 3
    report's, recorded before prior sensitivity (D667); `recalibrated=False` a version 4
    report's, recorded before the recalibrated checks (D687)."""
    from caliper.datasets import load_snapshot
    from caliper.engines.caliper_rust import ENGINE, load_fit_data
    from caliper.manifest import result_hash as hash_of

    _row, manifest, result_hash = _fit_run(
        session, fit_run_id, workspace or _row_ws(session, fit_run_id)
    )
    try:
        weekly = load_fit_data(session, manifest)
        daily = load_snapshot(session, manifest.data_snapshot_id)
    except ValueError as exc:
        return refused(f"the fit's data can't be loaded as it was fitted ({exc}).", fit_run_id)
    except Exception as exc:  # noqa: BLE001 - a missing object or a store failure: the envelope
        raise TrustError(
            "E_TRUST_DATA",
            f"The fit's data snapshot {manifest.data_snapshot_id} couldn't be read: "
            f"{type(exc).__name__}: {exc}"[:500],
            hint="Check the object store (storage.url in caliper.toml) and `caliper replay` on "
            "the run.",
        ) from exc
    spec = manifest.spec
    try:
        main = ENGINE.fit(spec, weekly, seed=manifest.seeds.get("engine"), log_lik=True)
    except Exception as exc:  # noqa: BLE001 - the envelope, not a traceback
        raise TrustError(
            "E_TRUST_FIT",
            f"Refitting run {fit_run_id} failed: {type(exc).__name__}: {exc}"[:500],
            hint="Check `caliper replay` on the run.",
        ) from exc
    if result_hash and hash_of(main.estimates) != result_hash:
        raise TrustError(
            "E_TRUST_REFIT",
            f"Refitting run {fit_run_id} didn't reproduce its result (hash mismatch), so a "
            "report on it would describe a different fit.",
            hint="Check `caliper replay` on the run; fit again if the data or engine changed.",
        )
    try:
        return build(
            spec,
            weekly,
            daily,
            main,
            options=options,
            business_model=business_model,
            business_model_source=business_model_source,
            tests=tests,
            fit_run_id=fit_run_id,
            fit_checks=fit_checks,
            refit_stability=fit_checks and refit_stability,
            prior_sensitivity=fit_checks and refit_stability and prior_sensitivity,
            recalibrated=fit_checks and refit_stability and prior_sensitivity and recalibrated,
        )
    except TrustError:
        raise
    except Exception as exc:  # noqa: BLE001 - the envelope, not a traceback
        raise TrustError(
            "E_TRUST_CHECKS",
            f"The trust report's checks failed on run {fit_run_id}: {type(exc).__name__}: {exc}"[
                :500
            ],
        ) from exc


def _row_ws(session, run_id: str) -> str | None:
    from caliper.db.models import Run

    row = session.get(Run, run_id)
    return None if row is None else row.workspace_id


def _key(run_id: str) -> str:
    return f"reports/trust/{run_id}.json"


def _put(run_id: str, report: dict) -> str:
    import obstore

    from caliper.storage import get_store

    store, url = get_store()
    key = _key(run_id)
    obstore.put(store, key, json.dumps(report, sort_keys=True, default=str).encode())
    return f"{url.rstrip('/')}/{key}"


def _get(run_id: str) -> dict | None:
    """A stored report; None if the store has no such object. Any other failure (the
    store unreachable, the object unreadable) is an error, never read as "no report"."""
    import obstore
    from obstore.exceptions import NotFoundError

    from caliper.storage import get_store

    try:
        store, _ = get_store()
        return json.loads(bytes(obstore.get(store, _key(run_id)).bytes()))
    except (NotFoundError, FileNotFoundError):  # obstore raises either for a missing key
        return None
    except Exception as exc:  # noqa: BLE001 - the envelope, not a traceback
        raise TrustError(
            "E_TRUST_STORE",
            f"Trust report {run_id} couldn't be read from the object store: "
            f"{type(exc).__name__}: {exc}"[:500],
            hint="Check the object store (storage.url in caliper.toml); "
            f"`caliper replay {run_id}` recomputes it.",
        ) from exc


def _set_grades(session, fit_run_id: str, report: dict) -> None:
    from sqlalchemy import select

    from caliper.db.models import RunOutput

    grades = {c["channel"]: c.get("grade") for c in report.get("claims", [])}
    for o in session.scalars(
        select(RunOutput).where(RunOutput.run_id == fit_run_id, RunOutput.metric == "roi")
    ):
        if o.geo is None:
            # a channel this report didn't grade (or a refused report) loses any grade an
            # earlier report gave it: grades are the newest report's
            o.trust_grade = grades.get(o.channel)


def record_report(
    session,
    fit_run_id: str,
    options: Options,
    actor,
    workspace: str,
    business_model: str | None = None,
) -> tuple[str, dict]:
    """Run the trust report on fit `fit_run_id` and record it (a `trust_report` run).
    Returns (report run id, report)."""
    from caliper.analyses import output_hash
    from caliper.contracts import Diagnostics, EngineInfo, RunKind, RunResult, RunStatus
    from caliper.db.models import Run
    from caliper.manifest import build_manifest
    from caliper.runs.store import save_result

    _row, manifest, _ = _fit_run(session, fit_run_id, workspace)
    if business_model is not None:
        if business_model not in BUSINESS_MODELS:
            raise TrustError(
                "E_TRUST_OPTION",
                f"Unknown business model {business_model!r}.",
                hint=f"One of: {', '.join(BUSINESS_MODELS)}.",
            )
        bm, source = business_model, "given"
    else:
        bm, source = _intake_business_model(session, workspace)
    channels = [c.name for c in manifest.spec.channels]
    tests, tests_skipped = _tests(
        session, workspace, channels, manifest.spec, manifest.data_snapshot_id
    )
    from caliper.trust import grade as gr
    from caliper.trust import recover

    params = {
        "fit_run_id": fit_run_id,
        "options": options.to_params(),
        "business_model": bm,
        "business_model_source": source,
        "tests": tests,
        "tests_skipped": tests_skipped,
        # what the report read besides the fit, so a replay that disagrees says why
        "versions": {
            "grading": (gr.load() or {}).get("version"),
            "recoverability": (recover.table() or {}).get("version"),
        },
    }
    report = compute(session, fit_run_id, options, bm, source, tests, workspace)
    run = build_manifest(
        RunKind.REPORT,
        EngineInfo(name=ENGINE_NAME, version=ENGINE_VERSION),
        actor,
        params=params,
        data_snapshot_id=manifest.data_snapshot_id,
        parent_run_id=fit_run_id,
        reason="trust report",
    )
    report = {**report, "report_run_id": run.run_id}
    # stored before the run is recorded: a store that fails leaves no run without a report
    try:
        uri = _put(run.run_id, report)
    except Exception as exc:  # noqa: BLE001
        raise TrustError(
            "E_TRUST_STORE",
            f"The report was computed but couldn't be stored: {exc}",
            hint="Check the object store (storage.url in caliper.toml).",
        ) from exc
    done = run.model_copy(update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)})
    hashed = {k: v for k, v in report.items() if k != "report_run_id"}
    save_result(
        session,
        RunResult(
            manifest=done,
            diagnostics=Diagnostics(converged=True),
            estimates=[],
            result_hash=output_hash(stable(hashed)),
        ),
        workspace_id=workspace,
    )
    row = session.get(Run, run.run_id)
    if row is not None:
        row.draws_uri = uri
    _set_grades(session, fit_run_id, report)
    return run.run_id, report


def replay_output(manifest, session=None) -> dict:
    """The `trust_report` run's hashed output, recomputed from its params."""
    p = manifest.params

    def go(s):
        return stable(
            compute(
                s,
                p["fit_run_id"],
                Options.from_params(p["options"]),
                p.get("business_model"),
                p.get("business_model_source"),
                p.get("tests") or {},
                fit_checks=manifest.engine.version != "1",
                refit_stability=manifest.engine.version not in ("1", "2"),
                prior_sensitivity=manifest.engine.version not in ("1", "2", "3"),
                recalibrated=manifest.engine.version not in ("1", "2", "3", "4"),
            )
        )

    if session is not None:
        return go(session)
    from caliper.db import session_scope

    with session_scope() as s:
        return go(s)


def latest_report(session, workspace: str, fit_run_id: str | None = None) -> dict | None:
    """The newest recorded trust report in `workspace` (of `fit_run_id`, if given). Reads
    only; None when none is recorded. If the newest can't be read it is an error
    (`E_TRUST_NOT_STORED`, `E_TRUST_STORE`), never an older report: the fit's grades
    are the newest report's, so an older one would show grades that were replaced."""
    from sqlalchemy import select

    from caliper.db.models import Run

    q = select(Run).where(
        Run.workspace_id == workspace, Run.engine == ENGINE_NAME, Run.status == "succeeded"
    )
    if fit_run_id:
        q = q.where(Run.parent_run_id == fit_run_id)
    run = session.scalars(q.order_by(Run.created_at.desc()).limit(1)).first()
    if run is None:
        return None
    rep = _get(run.id)
    if rep is None:
        raise TrustError(
            "E_TRUST_NOT_STORED",
            f"The newest trust report, {run.id}, isn't in the object store.",
            hint=f"`caliper replay {run.id}` recomputes it; `caliper trust run` makes a new one.",
        )
    return {**rep, "report_run_id": run.id}


def get_report(session, workspace: str, run_id: str) -> dict:
    """A stored report by its own run id or its fit's (the newest). Reads only."""
    from caliper.db.models import Run

    row = session.get(Run, run_id)
    if row is None or not _in_workspace(row, workspace):
        raise TrustError("E_RUN_NOT_FOUND", f"No run {run_id} in workspace {workspace}.")
    if row.engine == ENGINE_NAME:
        rep = _get(run_id)
        if rep is None:
            raise TrustError(
                "E_TRUST_NOT_STORED",
                f"Trust report {run_id} isn't in the object store.",
                hint=f"`caliper replay {run_id}` recomputes it.",
            )
        return {**rep, "report_run_id": run_id}
    rep = latest_report(session, workspace, run_id)
    if rep is None:
        raise TrustError(
            "E_TRUST_NO_REPORT",
            f"No trust report on fit {run_id} yet.",
            hint=f"`caliper trust run {run_id}` makes one (minutes: it refits the model).",
        )
    return rep


def summary(report: dict) -> dict[str, Any]:
    """The report's headline: status, grades and decision-ready per claim, and from version
    2 its fit checks (D665: `caliper report` reads them from `caliper trust run`'s output), from
    version 3 its refit stability (D666), from version 4 its prior sensitivity (D667), from
    version 5 the recalibrated lines and the prior notes (D687) inside the same parts."""
    out = {
        "report_run_id": report.get("report_run_id"),
        "fit_run_id": report.get("fit_run_id"),
        "status": report.get("status"),
        "summary": report.get("summary"),
        "claims": [
            {
                "channel": c["channel"],
                "grade": c.get("grade"),
                "grade_reason": c.get("grade_reason"),
                "decision_ready": c.get("decision_ready"),
            }
            for c in report.get("claims", [])
        ],
    }
    if "fit_checks" in report:
        out["trust_report_version"] = report.get("trust_report_version")
        out["fit_checks"] = report["fit_checks"]
    if "refit_stability" in report:  # version 3 (D666)
        out["refit_stability"] = report["refit_stability"]
    if "prior_sensitivity" in report:  # version 4 (D667)
        out["prior_sensitivity"] = report["prior_sensitivity"]
    return out


__all__ = [
    "BUSINESS_MODELS",
    "ENGINE_NAME",
    "TrustError",
    "business_model_of",
    "get_report",
    "latest_report",
    "record_report",
    "replay_output",
    "stable",
    "summary",
]
