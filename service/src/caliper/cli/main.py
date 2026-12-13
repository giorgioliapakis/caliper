"""The `caliper` command. Every command returns the standard envelope; pass --json for agents."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer

from caliper import __version__
from caliper.cli.output import emit
from caliper.config import load_config
from caliper.contracts import EXPORTED, Actor, EngineInfo, Envelope, ModelSpec, Problem, RunKind

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
contracts_app = typer.Typer(no_args_is_help=True, help="Versioned contracts.")
db_app = typer.Typer(no_args_is_help=True, help="Database.")
runs_app = typer.Typer(no_args_is_help=True, help="Runs and manifests.")
app.add_typer(contracts_app, name="contracts")
app.add_typer(db_app, name="db")
app.add_typer(runs_app, name="runs")
ws_app = typer.Typer(no_args_is_help=True, help="Workspaces, users and roles.")
proposals_app = typer.Typer(no_args_is_help=True, help="Proposals: create, review, approve, apply.")
jobs_app = typer.Typer(no_args_is_help=True, help="Background jobs.")
app.add_typer(ws_app, name="workspace")
app.add_typer(proposals_app, name="proposals")
app.add_typer(jobs_app, name="jobs")
auth_app = typer.Typer(no_args_is_help=True, help="API tokens and who you are.")
budgets_app = typer.Typer(no_args_is_help=True, help="The budget ledger caps are checked against.")
app.add_typer(auth_app, name="auth")
app.add_typer(budgets_app, name="budgets")
audit_app = typer.Typer(no_args_is_help=True, help="The audit log: who did what, when and why.")
app.add_typer(audit_app, name="audit")
data_app = typer.Typer(no_args_is_help=True, help="The input data contract: validate and load.")
app.add_typer(data_app, name="data")
lab_app = typer.Typer(
    no_args_is_help=True,
    help="The scenario lab: simulated brands through the whole loop, and the expectations atlas.",
)
app.add_typer(lab_app, name="lab")
sbc_app = typer.Typer(
    no_args_is_help=True,
    help="Simulation-based calibration of the MMM core, and the brand-shaped calibration check.",
)
app.add_typer(sbc_app, name="sbc")
trust_app = typer.Typer(
    no_args_is_help=True,
    help="The trust report: an A-D grade for every channel ROI claim of a fit, and why.",
)
app.add_typer(trust_app, name="trust")

JsonOpt = Annotated[bool, typer.Option("--json", help="Emit the JSON envelope.")]
DryRunOpt = Annotated[bool, typer.Option("--dry-run", help="Check and report, change nothing.")]
WsOpt = Annotated[
    str, typer.Option("--workspace", "-w", envvar="CALIPER_WORKSPACE", help="Workspace id.")
]
TokenOpt = Annotated[
    str | None,
    typer.Option(
        "--token",
        envvar="CALIPER_TOKEN",
        help="API token (decides who you are). Agents use agent tokens.",
    ),
]


def _txn(fn, json_: bool):
    """Run `fn(session)` in one transaction and return its value; domain errors become the envelope."""
    from sqlalchemy.exc import SQLAlchemyError

    from caliper.db import session_scope
    from caliper.decisions import DecisionError
    from caliper.workspaces import AccessError

    try:
        with session_scope() as s:
            return fn(s)
    except (DecisionError, AccessError) as exc:
        emit(Envelope(ok=False, errors=exc.problems), json_)
    except SQLAlchemyError as exc:
        emit(
            Envelope.failure("E_DB", str(exc).splitlines()[0], hint="Is Postgres up and migrated?"),
            json_,
        )


def _call(fn, json_: bool, next_steps=None):
    """Run a write in one transaction, turning domain errors into the envelope."""
    data = _txn(fn, json_)
    emit(Envelope.success(data, next_steps=next_steps or []), json_)


def _who(s, token: str | None) -> Actor:
    from caliper.auth import resolve
    from caliper.workspaces import AccessError

    actor = resolve(s, token)
    if actor is None:
        raise AccessError(
            "E_UNAUTHENTICATED",
            "A valid API token is required for this.",
            hint="Pass --token or set CALIPER_TOKEN.",
        )
    return actor


def _operator() -> Actor:
    """Who a local command without a token acts as: the operator, anyone who can reach the
    database with this checkout's configuration (D171). Audited as `system:cli`, with the
    OS user in the payload."""
    return Actor(kind="system", id="cli")


def _os_user() -> str | None:
    import getpass

    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - no user name on this platform
        return None


def _actor_or_operator(s, token: str | None, workspace: str) -> Actor:
    """The token's actor, if a token is given (it must be able to use the workspace);
    otherwise the local operator."""
    from caliper.workspaces import require_access

    if not token:
        return _operator()
    actor = _who(s, token)
    require_access(s, workspace, actor)
    return actor


def _require_workspace(s, workspace: str) -> None:
    from caliper.db.models import Workspace
    from caliper.workspaces import AccessError

    if s.get(Workspace, workspace) is None:
        raise AccessError(
            "E_WORKSPACE_NOT_FOUND",
            f"No workspace {workspace}.",
            hint="Pass -w <workspace> or set CALIPER_WORKSPACE; create one with "
            "`caliper workspace create <id> --admin <email>`.",
        )


def _invalid(
    code: str, what: str, exc: Exception, schema: str | None, data: object = None
) -> Envelope:
    """Every validation error with its field path and a hint, not "N validation errors" (D166).
    `data` is the document (parsed, or its JSON text), so paths read as it does."""
    from caliper.contracts.envelope import validation_problems

    return Envelope(ok=False, errors=validation_problems(exc, code, what, schema, data))


def _read_file(path: Path, json_: bool) -> str:
    try:
        return sys.stdin.read() if str(path) == "-" else path.read_text()
    except OSError as exc:
        emit(Envelope.failure("E_FILE", f"Can't read {path}: {exc.strerror}"), json_)
        raise  # unreachable


@app.command()
def version(json_: JsonOpt = False) -> None:
    """Print the Caliper version."""
    emit(Envelope.success({"version": __version__}), json_)


@app.command()
def doctor(
    workspace: WsOpt = "default",
    offline: Annotated[
        bool, typer.Option("--offline", help="Don't ask Modal whether its credentials work.")
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """Check the environment: config, database, storage, engine, paid compute, toolchain.

    `ok` is false if anything blocks normal use (the database unreachable or not
    migrated to this checkout's schema, or loaded data that can't be read)."""
    from sqlalchemy import text

    from caliper.db import current_revision, get_engine, head_revision

    cfg = load_config()
    checks: dict[str, dict] = {}
    warnings: list[Problem] = []
    errors: list[Problem] = []

    from caliper.data.source import _redact

    checks["config"] = {"ok": True, "path": cfg.source_path}
    db_ok = False
    # which database: a second stack that didn't set its own URL would use the first's
    where = {"url": _redact(cfg.database.url), "url_source": cfg.database_url_source}
    try:
        engine = get_engine(cfg)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        rev, head = current_revision(engine), head_revision()
        db_ok = rev == head
        checks["database"] = {"ok": db_ok, **where, "revision": rev, "head": head}
        if rev is None:
            errors.append(
                Problem(
                    code="E_DB_NOT_MIGRATED",
                    message="The database has no Caliper schema yet.",
                    hint="Run `uv run caliper db migrate`.",
                )
            )
        elif rev != head:
            errors.append(
                Problem(
                    code="E_DB_NOT_MIGRATED",
                    message=f"The database is at schema revision {rev}; this checkout needs {head}.",
                    hint="Run `uv run caliper db migrate`.",
                )
            )
    except Exception as exc:  # noqa: BLE001
        checks["database"] = {"ok": False, **where}
        errors.append(
            Problem(
                code="E_DB_UNREACHABLE",
                message=str(exc).splitlines()[0],
                hint="Start it with `docker compose up -d --wait`, or check CALIPER_DATABASE_URL.",
            )
        )
    # loaded data needs a migrated database: otherwise there's nothing to read, and the
    # raw SQL error would only repeat the database problem above
    if db_ok:
        checks["geo_coverage"] = _geo_coverage(warnings, errors, workspace)
    else:
        checks["geo_coverage"] = {"ok": False, "skipped": "the database isn't ready"}
    checks["storage"] = {"ok": True, "url": cfg.storage.url}
    for tool in ("cargo", "uv", "git", "Rscript", "docker"):
        checks[f"tool:{tool}"] = {"ok": shutil.which(tool) is not None}
        if not checks[f"tool:{tool}"]["ok"]:
            warnings.append(Problem(code="W_TOOL_MISSING", message=f"{tool} not found on PATH"))
    try:
        import _caliper_engine  # type: ignore[import-not-found]

        checks["engine"] = {
            "ok": True,
            "version": _caliper_engine.version(),
            "core_version": getattr(_caliper_engine, "core_version", None),
        }
    except ImportError:
        checks["engine"] = {"ok": False}
        errors.append(
            Problem(
                code="E_ENGINE_NOT_BUILT",
                message="The Rust engine extension isn't built, so `caliper fit` can't run.",
                hint="Run `make engine` (after every `uv sync`).",
            )
        )
    checks["compute"] = _compute_status(warnings, verify=not offline)
    env = Envelope(ok=not errors, data=checks, warnings=warnings, errors=errors)
    emit(env, json_)


def _compute_status(warnings: list[Problem], verify: bool) -> dict:
    """Paid compute (Modal, for the reference engines only): switched on, and authenticated."""
    try:
        from caliper_adapters import compute
    except ImportError:
        return {"ok": True, "modal_enabled": False, "installed": False}
    st = compute.status(verify=verify)
    if st["modal_enabled"] and not st["credentials"]:
        warnings.append(
            Problem(
                code="W_MODAL_NOT_AUTHENTICATED",
                message="Paid compute is on, but there are no Modal credentials.",
                hint="A person runs `modal token new` (or sets MODAL_TOKEN_ID and "
                "MODAL_TOKEN_SECRET). Only `--engine meridian` and `--engine pymc-marketing` "
                "need Modal; the default engine runs here.",
            )
        )
    elif st["modal_enabled"] and st["authenticated"] is False:
        warnings.append(
            Problem(
                code="W_MODAL_NOT_AUTHENTICATED",
                message="Paid compute is on, but Modal refused the configured credentials.",
                hint="A person renews them with `modal token new`.",
            )
        )
    note = (
        "The default engine (caliper) runs on this machine. Reference fits on Modal also need "
        "`[compute] modal_enabled = true` in caliper.toml, which a person sets."
    )
    return {"ok": True, **st, "note": note}


@contracts_app.command("export")
def contracts_export(
    out: Annotated[Path, typer.Option(help="Directory to write JSON Schemas to.")] = Path(
        "contracts/schemas"
    ),
    check: Annotated[
        bool, typer.Option(help="Fail if files on disk differ instead of writing.")
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """Export contracts as JSON Schema (CI runs this with --check)."""
    out.mkdir(parents=True, exist_ok=True)
    stale: list[str] = []
    written: list[str] = []
    for name, model in EXPORTED.items():
        path = out / f"{name}.schema.json"
        body = json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"
        if check:
            if not path.is_file() or path.read_text() != body:
                stale.append(str(path))
        else:
            path.write_text(body)
            written.append(str(path))
    if stale:
        emit(
            Envelope.failure(
                "E_SCHEMAS_STALE",
                f"{len(stale)} schema file(s) out of date: {stale}",
                hint="Run `caliper contracts export` and commit.",
            ),
            json_,
        )
    emit(Envelope.success({"written": written} if not check else {"checked": len(EXPORTED)}), json_)


@db_app.command("migrate")
def db_migrate(json_: JsonOpt = False) -> None:
    """Create schemas and upgrade the database to the latest migration."""
    from caliper.db import migrate

    try:
        head = migrate()
    except Exception as exc:  # noqa: BLE001
        emit(
            Envelope.failure(
                "E_DB_MIGRATE",
                str(exc).splitlines()[0],
                hint="Is Postgres up? `docker compose up -d --wait`",
            ),
            json_,
        )
    emit(Envelope.success({"revision": head}), json_)


@runs_app.command("toy")
def runs_toy(
    seed: Annotated[int, typer.Option(help="Engine seed.")] = 0,
    spec_file: Annotated[Path | None, typer.Option(help="ModelSpec JSON file.")] = None,
    reason: Annotated[str, typer.Option(help="Why this run was started.")] = "toy run",
    json_: JsonOpt = False,
) -> None:
    """Run the deterministic toy engine and record it. For testing the run path."""
    from caliper.db import session_scope
    from caliper.manifest import build_manifest
    from caliper.runs import execute
    from caliper.runs.store import save_result

    try:
        spec = ModelSpec.model_validate_json(spec_file.read_text()) if spec_file else None
    except ValueError as exc:
        emit(_invalid("E_BAD_SPEC", "spec", exc, "model_spec"), json_)
    manifest = build_manifest(
        RunKind.FIT,
        EngineInfo(name="toy", version="1", implementation="python"),
        Actor(kind="system", id="cli"),
        spec=spec,
        seeds={"engine": seed},
        reason=reason,
    )
    result = execute(manifest)
    with session_scope() as s:
        save_result(s, result)
    emit(
        Envelope.success(
            {"run_id": manifest.run_id, "result_hash": result.result_hash},
            next_steps=[f"caliper replay {manifest.run_id}"],
        ),
        json_,
    )


@runs_app.command("list")
def runs_list(limit: int = 20, json_: JsonOpt = False) -> None:
    """List recent runs."""
    from caliper.db import session_scope
    from caliper.runs.store import list_runs

    with session_scope() as s:
        data = list_runs(s, limit)
    emit(Envelope.success(data), json_)


@runs_app.command("show")
def runs_show(
    run_id: str,
    estimates: Annotated[
        bool,
        typer.Option(
            "--estimates",
            help="Only the estimates: ROI, marginal ROI and contribution per channel, each with "
            "its interval, plus whether the fit converged.",
        ),
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """Show a run: its manifest, diagnostics and estimates (with intervals). No refit needed."""
    from sqlalchemy import select

    from caliper.db import session_scope
    from caliper.db.models import Run, RunOutput
    from caliper.runs.store import load_manifest

    with session_scope() as s:
        found = load_manifest(s, run_id)
        row = s.get(Run, run_id)
        diagnostics = row.diagnostics if row is not None else None
        outputs = [
            {
                "channel": o.channel,
                "geo": o.geo,
                "metric": o.metric,
                "estimate": o.estimate,
                "ci_low": o.ci_low,
                "ci_high": o.ci_high,
                "ci_level": o.ci_level,
                "trust_grade": o.trust_grade,
            }
            for o in s.scalars(
                select(RunOutput).where(RunOutput.run_id == run_id).order_by(RunOutput.id)
            )
        ]
    grades = {
        o["channel"]: o.pop("trust_grade")
        for o in outputs
        if o["metric"] == "roi" and o["geo"] is None and o.get("trust_grade")
    }
    for o in outputs:
        o.pop("trust_grade", None)
    if found is None:
        emit(Envelope.failure("E_RUN_NOT_FOUND", f"No run {run_id}"), json_)
    manifest, rhash = found
    from caliper import claims
    from caliper import interval_calibration as ivc
    from caliper.queries import raw_label

    converged = (diagnostics or {}).get("converged")
    feats = ivc.features_for_run(manifest.model_dump(mode="json"), diagnostics)
    optimistic: list[str] = []
    by_channel: dict[str, dict] = {}
    for o in outputs:
        if o["channel"] is not None and o["geo"] is None:
            entry = {k: o[k] for k in ("estimate", "ci_low", "ci_high", "ci_level")}
            cal = None
            if manifest.kind.value == "fit":  # interval calibration (D303): a second interval
                cal = ivc.calibrated_block(
                    o["metric"],
                    o["ci_low"],
                    o["ci_high"],
                    o["ci_level"],
                    feats,
                    converged,
                    channel=o["channel"],
                )
                if cal is not None:
                    entry["interval_label"] = raw_label(o["ci_level"])
                    entry["calibrated_interval"] = cal
            if o["metric"] in claims.REFERENCE:  # the one rule (D191, D309), as the API says
                rule = claims.ruling(
                    o["metric"], o["ci_low"], o["ci_high"], converged, o["ci_level"], cal
                )
                entry["decision_ready"] = rule["ready"]
                entry["decision_ready_reason"] = rule["reason"]
                entry["decision_interval"] = rule["interval"]
                entry["raw_decision_ready"] = rule["raw_ready"]
                if cal is not None and rule["raw_ready"] and not cal["decision_ready"]:
                    optimistic.append(f"{o['channel']} {o['metric']}")
            by_channel.setdefault(o["channel"], {})[o["metric"]] = entry
    summary = {
        "run_id": run_id,
        "kind": manifest.kind.value,
        "status": manifest.status.value,
        "engine": manifest.engine.model_dump(),
        "data_snapshot_id": manifest.data_snapshot_id,
        "converged": converged,
        "trust_grade": grades or None,
        "trust_note": None if grades else _not_graded_note(),
        "cache_hit": manifest.cache_hit,
        "same_result_as": manifest.same_result_as,
        "channels": by_channel,
        "interval_calibration": ivc.provenance() if manifest.kind.value == "fit" else None,
    }
    warnings = []
    if optimistic:
        warnings.append(
            Problem(
                code="W_INTERVAL_OPTIMISTIC",
                message=f"{', '.join(optimistic)}: " + ivc.OPTIMISTIC,
                hint="Each estimate's calibrated_interval has the widened interval and why; "
                "a geo test on the channel is the way to settle it.",
            )
        )
    if outputs and converged is False:
        warnings.append(
            Problem(
                code="W_NOT_CONVERGED",
                message="The sampler didn't converge, so these estimates aren't decision-ready.",
                hint="See data.diagnostics.problems (or `caliper runs show <run_id>`); change the "
                "spec or sampler settings and fit again.",
            )
        )
    if estimates:
        emit(Envelope.success(summary, warnings=warnings), json_)
    emit(
        Envelope.success(
            {
                "manifest": manifest.model_dump(mode="json"),
                "result_hash": rhash,
                "diagnostics": diagnostics,
                "estimates": outputs,
                "summary": summary,
            },
            warnings=warnings,
        ),
        json_,
    )


def _not_graded_note() -> str:
    from caliper.queries import NOT_GRADED_YET

    return NOT_GRADED_YET + " `caliper trust run <fit run id>` grades every ROI claim (D510)."


@app.command()
def replay(
    run_id: str,
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Reference engines: refit on Modal as a new run (parent = this run) and compare.",
        ),
    ] = False,
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Rerun a past run from its manifest and check the result hash matches.

    Reference fits replay their stored result. Anything that needs a paid Modal call
    (a cache miss, or --no-cache) needs --token with the analyst role or above."""
    from caliper.auth import resolve
    from caliper.db import session_scope
    from caliper.db.models import Run
    from caliper.jobs import execution_options
    from caliper.manifest import git_state, lockfile_hashes
    from caliper.runs import as_caller, execute, refitter
    from caliper.workspaces import AccessError

    with session_scope() as s:
        from caliper.runs.store import load_manifest

        found = load_manifest(s, run_id)
        row = s.get(Run, run_id)
        workspace_id = row.workspace_id if row is not None else None
        actor = resolve(s, token)
    if found is None:
        emit(Envelope.failure("E_RUN_NOT_FOUND", f"No run {run_id}"), json_)
    if token and actor is None:
        emit(Envelope.failure("E_UNAUTHENTICATED", "That token isn't valid."), json_)
    manifest, original_hash = found
    refit = refitter(manifest.engine.name) if no_cache else None
    if refit is not None:
        try:
            data = refit(run_id, actor)
        except AccessError as exc:
            emit(Envelope(ok=False, errors=exc.problems), json_)
        except Exception as exc:  # noqa: BLE001 - the refit run is marked failed; report it
            emit(
                Envelope.failure(
                    "E_REFIT_FAILED",
                    f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}",
                ),
                json_,
            )
        new_id = data["run_id"]
        steps = [f"caliper runs show {new_id}"]
        if data["match"] or data["within_mc_error"]:
            emit(Envelope.success(data, next_steps=steps), json_)
        if data["within_mc_error"] is None:
            emit(
                Envelope(
                    ok=True,
                    data=data,
                    next_steps=steps,
                    warnings=[
                        Problem(
                            code="W_REFIT_NOT_COMPARED",
                            message="The refit differs and Monte Carlo error couldn't be computed "
                            "for every estimate.",
                        )
                    ],
                ),
                json_,
            )
        emit(
            Envelope(
                ok=False,
                data=data,
                next_steps=steps,
                errors=[
                    Problem(
                        code="E_REFIT_DIFFERS",
                        message="The refit differs from the original beyond Monte Carlo error.",
                        hint=f"See data.comparison; both runs are kept ({run_id}, {new_id}).",
                    )
                ],
            ),
            json_,
        )
    warnings = []
    sha, _ = git_state()
    if manifest.git_commit and sha and manifest.git_commit != sha:
        warnings.append(
            Problem(
                code="W_REPLAY_CODE_DIFFERS",
                message=f"Run was made at {manifest.git_commit[:10]}, now at {sha[:10]}.",
                hint=f"For an exact replay: git worktree add /tmp/replay {manifest.git_commit}",
            )
        )
    if manifest.lockfile_hashes and manifest.lockfile_hashes != lockfile_hashes():
        warnings.append(
            Problem(code="W_REPLAY_DEPS_DIFFER", message="Lockfiles changed since this run.")
        )
    try:
        # --no-cache applies to this replay only, never the rest of the process (D104)
        with (
            execution_options({"no_cache": True} if no_cache else None),
            as_caller(actor, workspace_id),
        ):
            result = execute(manifest)
    except AccessError as exc:  # e.g. a paid call without a token, or compute switched off
        emit(Envelope(ok=False, errors=exc.problems), json_)
    except KeyError as exc:
        emit(Envelope.failure("E_ENGINE_UNKNOWN", str(exc)), json_)
    except (ValueError, RuntimeError) as exc:
        from caliper.engines.errors import IncompatibleRunError

        # a run this checkout can't rerun says so, with what to do (D160)
        incompatible = isinstance(exc, IncompatibleRunError)
        emit(
            Envelope.failure(
                exc.code if incompatible else "E_REPLAY_FAILED",
                str(exc).splitlines()[0] if str(exc) else type(exc).__name__,
                hint=exc.hint if incompatible else None,
            ),
            json_,
        )
    match = result.result_hash == original_hash
    data = {
        "run_id": run_id,
        "original_hash": original_hash,
        "replay_hash": result.result_hash,
        "match": match,
    }
    if not match:
        emit(
            Envelope(
                ok=False,
                data=data,
                warnings=warnings,
                errors=[
                    Problem(
                        code="E_REPLAY_MISMATCH",
                        message="Replay produced different results.",
                        hint="Check the warnings: code or dependencies may have changed.",
                    )
                ],
            ),
            json_,
        )
    emit(Envelope(ok=True, data=data, warnings=warnings), json_)


@ws_app.command("create")
def workspace_create(
    workspace_id: str,
    admin: Annotated[str, typer.Option(help="Email of the first admin.")],
    name: str = "",
    json_: JsonOpt = False,
) -> None:
    """Create a workspace with its first admin and the safety policy from caliper.toml.

    Prints the admin's API token once. Running it again changes nothing."""
    from caliper.auth import issue
    from caliper.workspaces import create_workspace

    def go(s):
        ws, created = create_workspace(s, workspace_id, admin, load_config().safety, name or None)
        data = {"workspace_id": ws.id, "created": created, "safety": ws.settings.get("safety")}
        if created:
            data["admin_token"] = issue(
                s, Actor(kind="user", id=admin), created_by="system:bootstrap", workspace_id=ws.id
            )
        return data

    warnings = []
    if load_config().source_path is None:
        warnings.append(
            Problem(
                code="W_NO_CONFIG",
                message="No caliper.toml found; the workspace gets the default safety policy "
                "(no protected channels).",
                hint="An admin can change it with `caliper workspace caps --set`.",
            )
        )
    data = _txn(go, json_)
    emit(
        Envelope.success(
            data,
            warnings=warnings,
            next_steps=[
                "Store the admin token somewhere safe; it isn't shown again. It works only in "
                "this workspace.",
                f"Give someone a role: caliper workspace grant <email> approver -w {workspace_id}",
                f"Then their own token: caliper auth token --for user:<email> -w {workspace_id}",
            ],
        ),
        json_,
    )


@ws_app.command("grant")
def workspace_grant(
    email: str,
    role: str,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Give a user a role: viewer, analyst, approver or admin (admins only)."""
    from caliper.workspaces import ROLES, grant

    if role not in ROLES:
        emit(Envelope.failure("E_BAD_ROLE", f"role must be one of {ROLES}"), json_)
    _call(
        lambda s: (
            grant(s, workspace, email, role, actor=_who(s, token))
            or {"workspace_id": workspace, "email": email, "role": role}
        ),
        json_,
    )


@ws_app.command("caps")
def workspace_caps(
    workspace: WsOpt = "default",
    set_file: Annotated[
        Path | None, typer.Option("--set", help="SafetyCaps JSON to set (admins only).")
    ] = None,
    reason: str = "",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Show the workspace's safety policy, or set it (admins only, audited)."""
    from caliper.config import SafetyCaps
    from caliper.workspaces import safety_policy, set_safety_policy

    if set_file is None:
        _call(lambda s: safety_policy(s, workspace).model_dump(), json_)
    raw_caps = _read_file(set_file, json_)
    try:
        caps = SafetyCaps.model_validate_json(raw_caps)
    except ValueError as exc:
        emit(_invalid("E_BAD_CAPS", "safety policy", exc, None, raw_caps), json_)
    _call(
        lambda s: (
            set_safety_policy(s, workspace, _who(s, token), caps, reason or "unspecified")
            or caps.model_dump()
        ),
        json_,
    )


@auth_app.command("token")
def auth_token(
    for_: Annotated[
        str, typer.Option("--for", help="user:<email>, agent:<name> or schedule:<name>")
    ],
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Issue an API token for one workspace (admins of it only); audited, never shown again.

    A person's token is how they sign in to the web app (paste it on the sign-in page)
    and use the CLI; they must already have a role (`caliper workspace grant`). An agent's
    token is how an admin grants an agent the workspace: it can read and propose there,
    nowhere else, and never approve."""
    from caliper.auth import issue
    from caliper.workspaces import AccessError, require_role, role_of

    kind, _, ident = for_.partition(":")
    if kind not in ("user", "agent", "schedule") or not ident:
        emit(
            Envelope.failure("E_BAD_ACTOR", "use user:<email>, agent:<name> or schedule:<name>"),
            json_,
        )
    target = Actor(kind=kind, id=ident)  # type: ignore[arg-type]

    def go(s):
        admin = _who(s, token)
        require_role(s, workspace, admin, {"admin"})
        if kind == "user" and role_of(s, workspace, target) is None:
            raise AccessError(
                "E_NOT_A_MEMBER", f"{ident} isn't a member of {workspace}; grant a role first."
            )
        return {
            "for": for_,
            "workspace_id": workspace,
            "token": issue(s, target, created_by=f"user:{admin.id}", workspace_id=workspace),
        }

    _call(
        go,
        json_,
        next_steps=_token_next_steps(kind, workspace),
    )


def _token_next_steps(kind: str, workspace: str) -> list[str]:
    """What to do with a new token. Only a person's token signs in to the web app."""
    if kind == "user":
        return [
            "The token isn't shown again and works only in this workspace. Never give a "
            "person's token to an agent.",
            "The person signs in to the web app by pasting it on the sign-in page.",
        ]
    return [
        "The token isn't shown again and works only in this workspace. Store it where the "
        f"{kind} reads its secrets.",
        f"The {kind} passes it as CALIPER_TOKEN (or --token) with -w {workspace}, or as a "
        "Bearer token to the API and MCP server. It can read and propose; never approve.",
    ]


@auth_app.command("whoami")
def auth_whoami(token: TokenOpt = None, json_: JsonOpt = False) -> None:
    """Show who your token belongs to and your role in each workspace."""
    from caliper.auth import whoami

    _call(lambda s: whoami(s, _who(s, token)).model_dump(mode="json"), json_)


@audit_app.command("list")
def audit_list(
    workspace: WsOpt = "default",
    limit: Annotated[int, typer.Option(help="At most this many entries, newest first.")] = 50,
    action: Annotated[
        str | None, typer.Option(help="Only this action, e.g. proposal.approve.")
    ] = None,
    json_: JsonOpt = False,
) -> None:
    """The workspace's audit log, newest first (reads the database directly, like
    `caliper proposals list`; the API serves the same at /api/workspaces/{ws}/activity)."""
    from caliper import queries

    def go(s):
        if not queries.workspace_exists(s, workspace):
            from caliper.workspaces import AccessError

            raise AccessError("E_WORKSPACE_NOT_FOUND", f"No workspace {workspace}.")
        events = queries.activity(s, workspace, max(1, min(limit, 1000)), action=action)
        return events

    _call(go, json_)


@budgets_app.command("set")
def budgets_set(
    channel: str,
    daily: float,
    effective_from: Annotated[str, typer.Option(help="YYYY-MM-DD")],
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Record a channel's current daily budget in the ledger (admins only). Caps are checked against it."""
    from datetime import date

    from caliper import audit
    from caliper.workspaces import require_role, set_budget

    def go(s):
        admin = _who(s, token)
        require_role(s, workspace, admin, {"admin"})
        set_budget(
            s,
            workspace,
            channel,
            daily,
            date.fromisoformat(effective_from),
            source=f"admin:{admin.id}",
        )
        audit.record(
            s,
            admin,
            "budget.set",
            target=channel,
            payload={"daily": daily, "from": effective_from},
            workspace_id=workspace,
        )
        return {"channel": channel, "daily": daily, "effective_from": effective_from}

    _call(go, json_)


@budgets_app.command("list")
def budgets_list(
    workspace: WsOpt = "default",
    on: Annotated[
        str | None,
        typer.Option(
            help="YYYY-MM-DD. Default: today in the brand's timezone. For a proposal, the day "
            "before its effective_from: current_daily must match `daily` on that day."
        ),
    ] = None,
    json_: JsonOpt = False,
) -> None:
    """Each channel's daily budget on a day, as the caps read it: the ledger plus approved
    changes not yet applied. A read for whoever can reach the database (D171)."""
    from datetime import date, timedelta

    from caliper import clock, queries
    from caliper.decisions.caps import budgets_on

    try:
        day = date.fromisoformat(on) if on else None
    except ValueError:
        emit(Envelope.failure("E_BAD_DATE", f"Not a date: {on!r}.", hint="Use YYYY-MM-DD."), json_)

    def go(s):
        if not queries.workspace_exists(s, workspace):
            from caliper.workspaces import AccessError

            raise AccessError("E_WORKSPACE_NOT_FOUND", f"No workspace {workspace}.")
        return budgets_on(s, workspace, day or clock.today(queries.brand_timezone(s, workspace)))

    data = _txn(go, json_)
    effective = (date.fromisoformat(data["on"]) + timedelta(days=1)).isoformat()
    steps = (
        [
            f"For a proposal effective {effective}, these are its current_daily: "
            f"caliper proposals create proposal.json -w {workspace} --dry-run --json"
        ]
        if data["channels"]
        else [
            "Nothing on record: a workspace admin records budgets with "
            f"caliper budgets set <channel> <daily> --effective-from <date> -w {workspace}"
        ]
    )
    emit(Envelope.success(data, next_steps=steps), json_)


@proposals_app.command("create")
def proposals_create(
    file: Annotated[Path, typer.Argument(help="ProposalIn JSON file, or - for stdin.")],
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    dry_run: DryRunOpt = False,
    json_: JsonOpt = False,
) -> None:
    """Submit a proposal. Caps are checked first; the same proposal twice returns the original."""
    from caliper.contracts.proposal import ProposalIn
    from caliper.decisions import create, dry_run_result

    raw = _read_file(file, json_)
    try:
        proposal = ProposalIn.model_validate_json(raw)
    except ValueError as exc:
        emit(_invalid("E_BAD_PROPOSAL", "proposal", exc, "proposal_in", raw), json_)

    def go(s):
        out = create(s, workspace, _who(s, token), proposal, dry_run=dry_run)
        return out.model_dump(mode="json") if out else dry_run_result(s, workspace, proposal)

    _call(go, json_, next_steps=["An approver reviews it on the Approvals page."])


@proposals_app.command("list")
def proposals_list(
    workspace: WsOpt = "default", status: str | None = None, json_: JsonOpt = False
) -> None:
    """List proposals, newest first."""
    from caliper.decisions import list_proposals

    _call(
        lambda s: [p.model_dump(mode="json") for p in list_proposals(s, workspace, status)], json_
    )


@proposals_app.command("approve")
def proposals_approve(
    proposal_id: str, token: TokenOpt = None, note: str | None = None, json_: JsonOpt = False
) -> None:
    """Approve a pending proposal (approver or admin; not your own)."""
    from caliper.decisions import approve

    _call(
        lambda s: approve(s, proposal_id, _who(s, token), note).model_dump(mode="json"),
        json_,
        next_steps=[f"caliper proposals apply {proposal_id} --dry-run"],
    )


@proposals_app.command("reject")
def proposals_reject(
    proposal_id: str, token: TokenOpt = None, note: str | None = None, json_: JsonOpt = False
) -> None:
    """Reject a pending proposal."""
    from caliper.decisions import reject

    _call(lambda s: reject(s, proposal_id, _who(s, token), note).model_dump(mode="json"), json_)


@proposals_app.command("apply")
def proposals_apply(
    proposal_id: str, token: TokenOpt = None, dry_run: DryRunOpt = False, json_: JsonOpt = False
) -> None:
    """Carry out an approved proposal. Use --dry-run to see exactly what would change."""
    from caliper.decisions import apply

    _call(lambda s: apply(s, proposal_id, _who(s, token), dry_run=dry_run), json_)


@jobs_app.command("status")
def jobs_status(job_id: str, json_: JsonOpt = False) -> None:
    """Show a job's status."""
    from caliper import jobs
    from caliper.db import session_scope

    with session_scope() as s:
        info = jobs.get(s, job_id)
    if info is None:
        emit(Envelope.failure("E_JOB_NOT_FOUND", f"No job {job_id}"), json_)
    emit(Envelope.success(info), json_)


@jobs_app.command("work")
def jobs_work(once: bool = False, poll_seconds: float = 2.0) -> None:
    """Run a worker that processes queued jobs."""
    import time

    from caliper import jobs

    while True:
        info = jobs.work_one()
        if info is not None:
            run = f" (run {info['run_id']})" if info.get("run_id") else ""
            sys.stderr.write(f"{info['job_id']} {info['kind']} -> {info['status']}{run}\n")
        if once:
            return
        if info is None:
            time.sleep(poll_seconds)


SnapshotOpt = Annotated[
    str | None,
    typer.Option(
        "--snapshot",
        help="Data snapshot id (from `caliper data load`). Default: the newest load.",
    ),
]


def _snapshot(s, snapshot: str | None, workspace: str, json_: bool) -> str:
    """The snapshot to run on: the one asked for, or the workspace's newest data load.
    Either way it must be data this workspace loaded (D100): another workspace's
    snapshot is not found, the same as one that doesn't exist."""
    from caliper.data import latest_snapshot, loaded_in

    _require_workspace(s, workspace)
    if snapshot is not None:
        if not loaded_in(s, snapshot, workspace):
            emit(
                Envelope.failure(
                    "E_SNAPSHOT_NOT_FOUND",
                    f"No data snapshot {snapshot} loaded in workspace {workspace}.",
                    hint=f"`caliper data load -w {workspace} <dir>` prints the snapshot id.",
                ),
                json_,
            )
        return snapshot
    found = latest_snapshot(s, workspace)
    if found is None:
        emit(
            Envelope.failure(
                "E_NO_DATA",
                f"No data loaded in workspace {workspace} yet.",
                hint="Prepare the data (prepare-data skill), then `caliper data validate <dir>` "
                f"and `caliper data load -w {workspace} <dir>`.",
            ),
            json_,
        )
    return found


@app.command()
def readiness(
    kpi: Annotated[
        str | None, typer.Option(help="Deprecated: the KPI is the snapshot's (dataset.yaml).")
    ] = None,
    snapshot: SnapshotOpt = None,
    workspace: WsOpt = "default",
    json_: JsonOpt = False,
) -> None:
    """Can the loaded data answer each channel's question? Green, amber or red, with the fix.

    Runs on a data snapshot and records the result as a replayable run."""
    from caliper import analyses

    def go(s):
        snap = _snapshot(s, snapshot, workspace, json_)
        run_id, out = analyses.record(
            s,
            "readiness",
            snap,
            Actor(kind="system", id="cli"),
            workspace_id=workspace,
            params={
                "snapshot": snap,
                **_declared(s, workspace, snap),
                **_expectations(s, workspace, snap),
            },
            reason="readiness check",
        )
        return {"run_id": run_id, "data_snapshot_id": snap, **out}

    result = _txn(go, json_)
    emit(Envelope.success(result, next_steps=[f"caliper replay {result['run_id']}"]), json_)


def _declared(s, workspace: str, snap: str) -> dict:
    """The load's declared channel ranges (D195) for a readiness or plan run's params; only
    when declared, so other runs' manifests are unchanged."""
    from caliper.data.load import declared_active

    act = declared_active(s, workspace, snap)
    return {"channel_active": act} if act else {}


def _expectations(s, workspace: str, snap: str, intake=None) -> dict:
    """The expectations atlas's quote for this data (D221), for readiness and plan params;
    only when an atlas exists, so runs without one are unchanged."""
    from caliper import expect as ex

    atlas = ex.load_atlas()
    if atlas is None:
        return {}
    from caliper.datasets import load_snapshot
    from caliper.screen import experiments_for

    full = ex.for_dataset(
        load_snapshot(s, snap),
        intake,
        atlas=atlas,
        n_experiments=len(experiments_for(s, snap, workspace)),
    )
    return {"expectations": ex.quote(full)} if full else {}


def _read_intake(intake: Path, json_: bool):
    """The intake's answers (`Intake`) and a warning for every key it doesn't define;
    emits the error and exits when the file is missing or invalid."""
    import yaml

    from caliper.contracts.intake import Intake, unknown_keys

    if not intake.is_file():
        emit(
            Envelope.failure(
                "H_INTAKE_MISSING",
                f"{intake} doesn't exist.",
                hint="Run the setup skill: it interviews a person and writes the intake.",
            ),
            json_,
        )
    try:
        raw = yaml.safe_load(intake.read_text())
    except yaml.YAMLError as exc:
        emit(_invalid("E_INTAKE_INVALID", "intake", exc, "intake"), json_)
    unknown = [
        Problem(
            code="W_INTAKE_UNKNOWN_KEY",
            message=f"{intake}: {key} isn't an intake field, so it was ignored.",
            hint="Check the spelling and where it sits against contracts/schemas/intake.schema.json "
            "(the setup skill lists the fields), then move or rename it.",
        )
        for key in unknown_keys(raw)
    ]
    try:
        answers = Intake.model_validate(raw)
    except ValueError as exc:
        # a misspelt required field shows up both ways: invalid, and an unknown key
        failed = _invalid("E_INTAKE_INVALID", "intake", exc, "intake", raw)
        emit(failed.model_copy(update={"warnings": unknown}), json_)
    return answers, unknown


@app.command()
def plan(
    intake: Annotated[Path, typer.Option(help="Intake answers.")] = Path("context/intake.yaml"),
    snapshot: SnapshotOpt = None,
    write: Annotated[bool, typer.Option(help="Write context/measurement-plan.md")] = False,
    workspace: WsOpt = "default",
    json_: JsonOpt = False,
) -> None:
    """Build the measurement plan from the intake and the readiness report (recorded as a run)."""

    from caliper import analyses
    from caliper.plan import render_markdown

    answers, unknown = _read_intake(intake, json_)

    def go(s):
        snap = _snapshot(s, snapshot, workspace, json_)
        run_id, out = analyses.record(
            s,
            "plan",
            snap,
            Actor(kind="system", id="cli"),
            workspace_id=workspace,
            params={
                "intake": answers.model_dump(mode="json"),
                **_declared(s, workspace, snap),
                **_expectations(s, workspace, snap, answers),
            },
            reason="measurement plan",
        )
        return {"run_id": run_id, "data_snapshot_id": snap, **out}

    result = _txn(go, json_)
    if write:
        out = intake.parent / "measurement-plan.md"
        out.write_text(render_markdown(result) + f"\n<!-- run {result['run_id']} -->\n")
        result["written_to"] = str(out)
    emit(Envelope.success(result, warnings=unknown), json_)


@app.command("screen")
def screen_cmd(
    snapshot: SnapshotOpt = None,
    space: Annotated[
        Path | None, typer.Option(help="ScreenSpace JSON file (bounds and settings); - for stdin.")
    ] = None,
    iterations: Annotated[int, typer.Option(help="Fits per trial.")] = 2000,
    trials: Annotated[int, typer.Option(help="Independent searches.")] = 5,
    seed: Annotated[int, typer.Option(help="Search seed (trial t uses seed + t).")] = 0,
    specs: Annotated[int, typer.Option(help="ModelSpecs to propose from the best models.")] = 3,
    workspace: WsOpt = "default",
    json_: JsonOpt = False,
) -> None:
    """Screen model specifications Robyn-style: thousands of ridge fits, Pareto fronts.

    Runs on a data snapshot (with its experiments, as lift calibration) and records
    the screen as a replayable run. Returns the Pareto models and ModelSpecs for the
    best of them."""
    import time

    from caliper import analyses
    from caliper.contracts.screen import ScreenResult, ScreenSpace
    from caliper.screen import ScreenError, experiments_for, kpi_for, to_model_specs

    space_json: dict = {}
    if space is not None:
        try:
            space_json = ScreenSpace.model_validate_json(_read_file(space, json_)).model_dump(
                mode="json"
            )
        except ValueError as exc:
            emit(Envelope.failure("E_SCREEN_SPACE", str(exc).splitlines()[0]), json_)
    if iterations < 1 or trials < 1:
        emit(
            Envelope.failure("E_SCREEN_SETTINGS", "iterations and trials must be at least 1."),
            json_,
        )

    def go(s):
        snap = _snapshot(s, snapshot, workspace, json_)
        params = {
            "space": space_json,
            "iterations": iterations,
            "trials": trials,
            "seed": seed,
            "experiments": experiments_for(s, snap, workspace),
            "kpi": kpi_for(s, snap, workspace),
        }
        t0 = time.perf_counter()
        try:
            run_id, out = analyses.record(
                s,
                "screen",
                snap,
                Actor(kind="system", id="cli"),
                workspace_id=workspace,
                params=params,
                reason="screen",
            )
        except ScreenError as exc:
            return {"_error": (exc.code, str(exc), exc.hint)}
        seconds = time.perf_counter() - t0
        return {"run_id": run_id, "data_snapshot_id": snap, "out": out, "seconds": seconds}

    got = _txn(go, json_)
    if "_error" in got:
        code, msg, hint = got["_error"]
        emit(Envelope.failure(code, msg, hint=hint), json_)
    n = got["out"]["n_models"] + got["out"]["failed_fits"]
    result = ScreenResult.model_validate(
        {
            **got["out"],
            "timing": {"seconds": got["seconds"], "fits_per_second": n / max(got["seconds"], 1e-9)},
        }
    )
    proposed = to_model_specs(result, n=specs)
    warnings = [Problem(code="W_SCREEN", message=w) for w in result.warnings]
    emit(
        Envelope.success(
            {
                "run_id": got["run_id"],
                "data_snapshot_id": got["data_snapshot_id"],
                "result": result.model_dump(mode="json"),
                "model_specs": [p.model_dump(mode="json") for p in proposed],
            },
            warnings=warnings,
            next_steps=[
                "Save one of data.model_specs as spec.json, then: caliper fit --spec spec.json "
                f"--snapshot {got['data_snapshot_id']}",
                f"caliper replay {got['run_id']}",
            ],
        ),
        json_,
    )


def _loss_guard(text: str) -> tuple[float, float] | None:
    """`--loss-guard`: 'none', or 'PERCENTILE,SHARE'."""
    if text.strip().lower() == "none":
        return None
    parts = [x.strip() for x in text.split(",")]
    if len(parts) != 2:
        raise ValueError("loss_guard is 'PERCENTILE,SHARE' (e.g. '10,0.05') or 'none'")
    return float(parts[0]), float(parts[1])


def _floats(x: str | None, what: str, json_: bool, cast=float) -> tuple | None:
    if x is None:
        return None
    try:
        return tuple(cast(v) for v in x.split(",") if v.strip())
    except ValueError:
        emit(Envelope.failure("E_VOI_OPTION", f"--{what} must be a comma-separated list."), json_)
        raise  # unreachable


@app.command("recommend-test")
def recommend_test_cmd(
    run_id: Annotated[str, typer.Argument(help="The fit run to rank tests on.")],
    weeks: Annotated[str, typer.Option(help="Test lengths in weeks, comma-separated.")] = "4,8",
    shares: Annotated[
        str, typer.Option(help="Shares of KPI volume to treat, comma-separated.")
    ] = "0.2,0.3",
    designs: Annotated[
        str, typer.Option(help="Designs: go_dark, heavy_up, flighting.")
    ] = "go_dark,heavy_up,flighting",
    horizon_weeks: Annotated[int, typer.Option(help="Weeks the budget plan covers.")] = 26,
    cap_monthly: Annotated[
        float | None,
        typer.Option(help="Monthly spend the plan may reach (default: today's total)."),
    ] = None,
    adjustable: Annotated[
        str | None, typer.Option(help="Channels the plan may change (default: all).")
    ] = None,
    max_multiplier: Annotated[
        float, typer.Option(help="Most a channel may grow to (x today's plan).")
    ] = 1.5,
    min_multiplier: Annotated[
        float, typer.Option(help="Least a channel may be cut to (x today's plan; 0: stop).")
    ] = 0.5,
    loop_k: Annotated[
        float | None, typer.Option(help="Growth loop: units each new unit brings later.")
    ] = None,
    loop_lag_days: Annotated[
        float | None, typer.Option(help="Growth loop: mean lag of those units, days.")
    ] = None,
    widen: Annotated[
        str | None,
        typer.Option(
            help="Widen the posterior before ranking: a model-error tau, 'none', or "
            "'calibrated' (the interval calibration, when installed). Default 0.5 (D355)."
        ),
    ] = "0.5",
    n_outer: Annotated[int, typer.Option(help="Simulated readouts per test.")] = 512,
    seed: Annotated[int, typer.Option(help="Seed of the simulated readouts.")] = 0,
    gate: Annotated[
        float | None,
        typer.Option(
            help="Also show the confident re-plan at this confidence (D624): only channels "
            "the data has informed move, to the plan whose bad case (the 1 - gate quantile "
            "of its gain) is best. Pass 0.8, the shipped re-plan (chosen on dev; the "
            "prepare-budget-proposal skill proposes from it). Off unless given."
        ),
    ] = None,
    loss_guard: Annotated[
        str | None,
        typer.Option(
            help="The loss guard on the confident re-plan (D678): 'PERCENTILE,SHARE' (the "
            "plan is shrunk or not made if its gain at that percentile of the posterior "
            "loses more than that share of planned spend; it never moves a channel against "
            "the mean plan's direction), or 'none'. Default '10,0.05' (D679)."
        ),
    ] = None,
    top: Annotated[int, typer.Option(help="Candidates to show (0: all).")] = 10,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Suggest tests, ranked by the model's estimate of their worth to the budget (advice).

    For each candidate (channel x design x length x share of regions), the expected
    gain from re-planning after its readout (value of information), its expected cost,
    the chance it changes the plan and how; suggested only when worth more than it
    costs. Advice, not a proven pick: on simulated brands the ranking has not chosen a
    better channel to test than chance (D642, D643), so it always warns
    W_VOI_ADVICE_ONLY. Recorded as a replayable analysis run."""
    from caliper.voi.service import Options, VoiError, parse_widen, record_recommendation, slim

    try:
        w = parse_widen(widen)
    except ValueError as exc:
        emit(Envelope.failure("E_VOI_OPTION", f"--{exc}"), json_)
    wk = _floats(weeks, "weeks", json_, int)
    sh = _floats(shares, "shares", json_)
    if loss_guard is not None and gate is None and loss_guard.strip().lower() != "none":
        emit(
            Envelope.failure(
                "E_VOI_OPTION", "--loss-guard applies to the confident re-plan: pass --gate too."
            ),
            json_,
        )
    try:
        opt = Options(
            weeks=wk,
            shares=sh,
            designs=tuple(d.strip() for d in designs.split(",") if d.strip()),
            horizon_weeks=horizon_weeks,
            cap_monthly=cap_monthly,
            adjustable=tuple(a.strip() for a in adjustable.split(",")) if adjustable else None,
            max_multiplier=max_multiplier,
            min_multiplier=min_multiplier,
            loop_k=loop_k,
            loop_lag_days=loop_lag_days,
            widen=w,
            n_outer=n_outer,
            seed=seed,
            gate=gate,
            **({} if loss_guard is None else {"loss_guard": _loss_guard(loss_guard)}),
        )
    except (TypeError, ValueError) as exc:
        emit(Envelope.failure("E_VOI_OPTION", f"Invalid option: {exc}."), json_)

    def go(s):
        _require_workspace(s, workspace)
        actor = _actor_or_operator(s, token, workspace)
        try:
            rid, out, secs = record_recommendation(s, run_id, opt, actor, workspace)
        except VoiError as exc:
            return {"_error": (exc.code, str(exc), exc.hint)}
        return {"run_id": rid, "out": out, "seconds": secs}

    got = _txn(go, json_)
    if "_error" in got:
        code, msg, hint = got["_error"]
        emit(Envelope.failure(code, msg, hint=hint), json_)
    out = got["out"]
    warnings = [Problem(code="W_VOI", message=m) for m in out.get("warnings", [])]
    warnings.append(Problem(code="W_VOI_ADVICE_ONLY", message=out["advice_note"]))
    emit(
        Envelope.success(
            {"run_id": got["run_id"], "seconds": got["seconds"], **slim(out, top)},
            warnings=warnings,
            next_steps=[f"caliper replay {got['run_id']}"],
        ),
        json_,
    )


@app.command("forecast")
def forecast_cmd(
    advice_run_id: Annotated[
        str, typer.Argument(help="The advice run (`caliper recommend-test <fit> --gate 0.8`).")
    ],
    out: Annotated[
        Path | None, typer.Option(help="Also write the predictions to this file (JSON).")
    ] = None,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Write down what the fit predicts, dated, so later data can check it (D693).

    For the advice run's plan weeks: the national KPI over 26 weeks under today's plan and
    under the suggested shift, with 80% and 90% ranges (rules that held on simulated brands,
    D691-D692), and the suggested shift's expected profit change, its range and chance of a
    gain (as the re-plan stated them; later data can't check those alone). Refits the fit
    (bit-identical) for its full posterior. Recorded as a replayable `forecast` run; the
    report writes the same file as predictions.json."""
    from caliper.clock import today
    from caliper.forecast.service import record_forecast
    from caliper.voi.service import VoiError

    def go(s):
        _require_workspace(s, workspace)
        actor = _actor_or_operator(s, token, workspace)
        try:
            rid, pred = record_forecast(s, advice_run_id, today().isoformat(), actor, workspace)
        except VoiError as exc:
            return {"_error": (exc.code, str(exc), exc.hint)}
        except ValueError as exc:  # the fit's data changed since it ran, an old option set
            return {"_error": ("E_FORECAST_SETUP", str(exc), None)}
        return {"run_id": rid, "predictions": pred}

    got = _txn(go, json_)
    if "_error" in got:
        code, msg, hint = got["_error"]
        emit(Envelope.failure(code, msg, hint=hint), json_)
    pred = got["predictions"]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(pred, indent=2) + "\n")
    warnings = []
    if pred.get("fit_converged") is False:
        warnings.append(Problem(code="W_FORECAST_UNCONVERGED", message="The fit didn't converge."))
    emit(
        Envelope.success(
            {"run_id": got["run_id"], "file": None if out is None else str(out), **pred},
            warnings=warnings,
            next_steps=[f"caliper replay {got['run_id']}"],
        ),
        json_,
    )


@app.command("scenario")
def scenario_cmd(
    advice_run_id: Annotated[
        str, typer.Argument(help="The advice run (`caliper recommend-test <fit> --gate 0.8`).")
    ],
    total: Annotated[
        list[float] | None,
        typer.Option(
            help="Scale every channel's planned spend by this (0.8 cuts 20%); repeatable."
        ),
    ] = None,
    pause: Annotated[list[str] | None, typer.Option(help="Pause this channel; repeatable.")] = None,
    shift: Annotated[
        list[str] | None,
        typer.Option(
            help="FROM:TO[:SHARE]: move SHARE (default 0.2) of FROM's planned spend to TO, the "
            "total kept; repeatable."
        ),
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Also write the scenarios to this file.")] = None,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Budget what-ifs with probabilities (D700): a total cut or raise, a channel paused, a
    share moved between channels.

    For each, over the advice run's plan weeks and their carryover: the KPI change, the
    profit change with its 50/80/90% ranges and its chance of a gain, raw and recalibrated
    (per direction: cuts and pauses, raises, shifts; maps that passed a pre-registered
    holdout on 74 simulated brands, D699), and what that holdout measured for the kind.
    With no option, the standard set: the total x0.8, 0.9, 1.1, 1.25 and each channel
    paused. Refits the fit (bit-identical) for its full posterior. Recorded as a replayable
    `scenario` run."""
    from caliper.forecast.scenarios import record_scenarios, requests
    from caliper.voi.service import VoiError

    try:
        reqs = requests(total, pause, shift)
    except VoiError as exc:
        emit(Envelope.failure(exc.code, str(exc), hint=exc.hint), json_)

    def go(s):
        _require_workspace(s, workspace)
        actor = _actor_or_operator(s, token, workspace)
        try:
            rid, res = record_scenarios(s, advice_run_id, reqs, actor, workspace)
        except VoiError as exc:
            return {"_error": (exc.code, str(exc), exc.hint)}
        except ValueError as exc:  # the fit's data changed since it ran, an old option set
            return {"_error": ("E_FORECAST_SETUP", str(exc), None)}
        return {"run_id": rid, "scenarios": res}

    got = _txn(go, json_)
    if "_error" in got:
        code, msg, hint = got["_error"]
        emit(Envelope.failure(code, msg, hint=hint), json_)
    res = got["scenarios"]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2) + "\n")
    warnings = []
    if res.get("fit_converged") is False:
        warnings.append(Problem(code="W_SCENARIO_UNCONVERGED", message="The fit didn't converge."))
    untested = [x["id"] for x in res["scenarios"] if x["size"] != "tested"]
    if untested:
        warnings.append(
            Problem(
                code="W_SCENARIO_UNTESTED_SIZE",
                message=f"{', '.join(untested)}: a size the holdout didn't test; its "
                "reliability is the direction's, or unmeasured.",
            )
        )
    emit(
        Envelope.success(
            {"run_id": got["run_id"], "file": None if out is None else str(out), **res},
            warnings=warnings,
            next_steps=[f"caliper replay {got['run_id']}"],
        ),
        json_,
    )


@trust_app.command("run")
def trust_run(
    run_id: Annotated[str, typer.Argument(help="The fit run to grade.")],
    business_model: Annotated[
        str | None,
        typer.Option(
            help="The brand's business model, for the simulated evidence: dtc, omnichannel, "
            "saas, mobile_app, b2b, marketplace, qsr or plg (default: read from the "
            "measurement plan's intake, else every model)."
        ),
    ] = None,
    ensemble: Annotated[bool, typer.Option(help="Refit under other reasonable specs.")] = True,
    backtests: Annotated[
        bool, typer.Option(help="Rolling backtests against a seasonal baseline.")
    ] = True,
    region: Annotated[bool, typer.Option(help="Refit without the largest region.")] = True,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Grade every channel ROI claim of a fit, A (held up best) to D, with a reason.

    Refits the model under other reasonable specs, backtests it against a simple seasonal
    forecast, checks how much single weeks and the largest region move each claim,
    quotes how well ROI was recovered on simulated brands like this one, and compares
    with any geo test readouts. Takes minutes (it refits the model). Recorded as a
    replayable run; the grades show on the fit's answers from then on."""
    from caliper.trust.report import Options
    from caliper.trust.service import TrustError, record_report, summary

    try:
        opt = Options(ensemble=ensemble, backtests=backtests, region=region)
    except ValueError as exc:
        emit(Envelope.failure("E_TRUST_OPTION", f"Invalid option: {exc}."), json_)

    def go(s):
        _require_workspace(s, workspace)
        actor = _actor_or_operator(s, token, workspace)
        rid, rep = record_report(s, run_id, opt, actor, workspace, business_model)
        return {"run_id": rid, "report": rep}

    try:
        # a TrustError leaves the transaction by raising, so nothing it wrote is committed
        got = _txn(go, json_)
    except TrustError as exc:
        emit(Envelope.failure(exc.code, str(exc), hint=exc.hint), json_)
    rep = got["report"]
    warnings = [Problem(code="W_TRUST", message=m) for m in rep.get("warnings", [])]
    if rep.get("status") == "refused":
        warnings.append(Problem(code="W_TRUST_REFUSED", message=rep.get("refusal") or ""))
    warnings += [
        Problem(code=x["code"], message=x["message"], hint=x.get("hint"))
        for x in [
            *((rep.get("fit_checks") or {}).get("warnings") or []),
            *((rep.get("refit_stability") or {}).get("warnings") or []),
            *((rep.get("prior_sensitivity") or {}).get("warnings") or []),
        ]
    ]  # D665, D666, D667
    emit(
        Envelope.success(
            {**summary(rep), "seconds": rep.get("seconds")},
            warnings=warnings,
            next_steps=[f"caliper trust show {got['run_id']}", f"caliper replay {got['run_id']}"],
        ),
        json_,
    )


@trust_app.command("show")
def trust_show(
    run_id: Annotated[
        str, typer.Argument(help="A trust report's run id, or a fit's (its newest report).")
    ],
    full: Annotated[
        bool, typer.Option("--full", help="Every check's value, not just the grades.")
    ] = False,
    workspace: WsOpt = "default",
    json_: JsonOpt = False,
) -> None:
    """Show a stored trust report. Reads only; never refits."""
    from caliper.trust.service import TrustError, get_report, summary

    def go(s):
        _require_workspace(s, workspace)
        return {"report": get_report(s, workspace, run_id)}

    try:
        got = _txn(go, json_)
    except TrustError as exc:
        emit(Envelope.failure(exc.code, str(exc), hint=exc.hint), json_)
    rep = got["report"]
    emit(Envelope.success(rep if full else summary(rep)), json_)


def _read_previous(path: Path) -> tuple[dict | None, str | None]:
    """(the earlier report as the bundle keeps it, None) or (None, why it can't be used)."""
    from caliper.brand_report.suggestions import previous_entry

    def no_nan(c: str):
        raise ValueError(f"it has a non-finite number ({c})")

    if not path.is_file():
        return None, "it doesn't exist or isn't a file"
    try:
        raw = json.loads(path.read_text(), parse_constant=no_nan)
        return previous_entry(raw, str(path)), None
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        return None, str(exc) or type(exc).__name__


def _read_actions(path: Path, json_: bool) -> list[dict]:
    """The actions log's entries as plain JSON; emits the error and exits when the file is
    missing or invalid."""
    import yaml

    from caliper.contracts.actions import ActionLog

    if not path.is_file():
        emit(
            Envelope.failure(
                "E_ACTIONS_MISSING",
                f"{path} doesn't exist or isn't a file.",
                hint="Create it when someone acts on a suggestion (skill read-report), or "
                "leave out --actions.",
            ),
            json_,
        )
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except OSError as exc:
        emit(Envelope.failure("E_FILE", f"Can't read {path}: {exc.strerror}"), json_)
    except yaml.YAMLError as exc:
        emit(_invalid("E_ACTIONS_INVALID", "actions log", exc, "action_log"), json_)
    try:
        log = ActionLog.model_validate(raw)
    except ValueError as exc:
        emit(_invalid("E_ACTIONS_INVALID", "actions log", exc, "action_log"), json_)
    return [a.model_dump(mode="json") for a in log.actions]


def _read_twin(path: Path, json_: bool) -> dict:
    """A `twin_leans.json` (`caliper-sim twin --fit report`, D685) as plain JSON; emits the
    error and exits when the file is missing or invalid."""
    from caliper.contracts.twin import TwinLeans

    if not path.is_file():
        emit(
            Envelope.failure(
                "E_TWIN_MISSING",
                f"{path} doesn't exist or isn't a file.",
                hint="Build it with `caliper-sim twin <folder> --salt <new salt> --n 4 --fit "
                "report --out <dir>` (it writes <dir>/twin_leans.json), or leave out --twin.",
            ),
            json_,
        )
    raw = _read_file(path, json_)
    try:
        doc = TwinLeans.model_validate_json(raw)
    except ValueError as exc:
        emit(_invalid("E_TWIN_INVALID", "twin leans file", exc, "twin_leans", raw), json_)
    return {"file": str(path), "leans": doc.model_dump(mode="json")}


def _twin_warnings(rep: dict) -> list[Problem]:
    from caliper.brand_report.render import twin_not_shown_because

    tw = rep.get("twin")
    if not tw or tw.get("shown"):
        return []
    why = twin_not_shown_because(tw)
    return [
        Problem(
            code="W_TWIN_NOT_SHOWN",
            message=f"{tw.get('file')}: the look-alike leans aren't shown ({'; '.join(why)}).",
            hint="The report's Look-alike brands section says how to fix it (usually: rebuild "
            "from this folder with `caliper-sim twin <folder> --salt <new salt> --n 4 --fit "
            "report --out <dir>`, no --sampler).",
        )
    ]


def _tracking_warnings(rep: dict) -> list[Problem]:
    sp = rep.get("since_previous") or {}
    out = []
    if sp and not sp.get("comparable"):
        out.append(
            Problem(
                code="W_PREVIOUS_OTHER_BRAND",
                message=f"Not compared with {sp['previous'].get('file')}: {sp.get('reason')}.",
                hint="Pass --previous with the same brand's earlier report, or --no-compare.",
            )
        )
    if sp.get("unknown_actions"):
        out.append(
            Problem(
                code="W_ACTION_UNKNOWN",
                message="The actions log names suggestions neither this report nor the "
                f"earlier one made: {', '.join(sp['unknown_actions'])}.",
                hint="Use the ids in report.json's suggestions[].id.",
            )
        )
    return out


def _write_predictions(out_dir: Path, step: dict | None, rep: dict) -> Path | None:
    """predictions.json beside the report (D693), and a copy under predictions/ named by
    its issue date and run, so earlier predictions stay to be checked. A report that made
    none removes predictions.json (its copy stays) rather than leave an older one looking
    current."""
    from caliper.contracts.forecast import Predictions

    latest = out_dir / "predictions.json"
    pr = rep.get("predictions") or {}

    def archive() -> bool:
        """Keep the current predictions.json under predictions/ (it may have come from
        `caliper forecast --out`, with no dated copy); True when it's safe to replace."""
        if not latest.is_file():
            return True
        try:
            old = Predictions.model_validate_json(latest.read_text())
        except ValueError:
            return False  # not ours
        keep = out_dir / "predictions" / f"{old.issued_on}-{old.forecast_run_id}.json"
        keep.parent.mkdir(exist_ok=True)
        if not keep.exists():
            keep.write_text(latest.read_text())
        return keep.read_text() == latest.read_text()

    if not (step and step.get("ok") and pr.get("ok")):
        if latest.is_file() and archive():
            latest.unlink()
        return None
    d = {k: v for k, v in (step.get("data") or {}).items() if k not in ("run_id", "file")}
    pred = Predictions.model_validate(d)
    text = pred.model_dump_json(indent=2) + "\n"
    archive()  # an earlier set is never lost (D696)
    latest.write_text(text)
    keep = out_dir / "predictions" / f"{pred.issued_on}-{pred.forecast_run_id}.json"
    keep.parent.mkdir(exist_ok=True)
    keep.write_text(text)
    return latest


@app.command("check")
def check_cmd(
    predictions: Annotated[
        Path,
        typer.Argument(
            help="predictions.json, or the folder `caliper report` wrote (its predictions.json "
            "and every dated copy under predictions/)."
        ),
    ],
    data: Annotated[
        Path, typer.Argument(help="The later dataset (input contract) to check them against.")
    ],
    ledger: Annotated[
        Path | None,
        typer.Option(help="The ledger to update (default: checks.json in the report folder)."),
    ] = None,
    write: Annotated[
        bool, typer.Option("--write/--no-write", help="Update the ledger (default) or only show.")
    ] = True,
    as_run: Annotated[
        bool,
        typer.Option(
            "--as-run",
            help="Also re-make each forecast under the spend that actually ran (same fit, same "
            "rules; refits the fit once per prediction set; needs the workspace's database).",
        ),
    ] = False,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Check earlier KPI forecasts against later data, and keep score (D694, D695).

    For each forecast whose window the data now covers: the national KPI the data reports
    over it, whether the 80% and 90% ranges held, and whether the spend that ran was the
    plan the forecast assumed (only those count towards the score). Windows the data
    doesn't reach yet stay pending; a region-day with no KPI leaves the sum unknown (never
    zero). The suggested shift's profit prediction can't be checked by later data alone and
    is left out. Results go into checks.json; without --as-run it reads files only, no
    database.

    A brand rarely spends exactly what a forecast assumed. With --as-run, each prediction
    set's fit forecasts the same window again under the weekly spend the later data shows
    (never its KPI), with the same rules and ranges, and that forecast is the one that
    counts (D695)."""
    from caliper.clock import today
    from caliper.forecast import check as ck

    def as_run_fn(sets, later):  # noqa: ANN001, ANN202
        from caliper.forecast.service import as_run_for_sets

        def go(s):  # noqa: ANN001, ANN202
            _require_workspace(s, workspace)
            _actor_or_operator(s, token, workspace)
            return as_run_for_sets(s, sets, later, workspace)

        return _txn(go, json_)

    try:
        got = ck.run_check(predictions, data, today().isoformat(), as_run_fn if as_run else None)
        path = ledger or ck.default_ledger(predictions)
        try:
            old = ck.read_ledger(path)
        except ck.CheckError:
            if write:
                raise
            old = None  # a dry run shows this check alone
        led = ck.merge(old, got["entries"])
        if write:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(led, indent=2) + "\n")
            except OSError as exc:
                raise ck.CheckError(
                    "E_CHECK_LEDGER",
                    f"Couldn't write the ledger {path}: {exc}",
                    hint="Pass a writable --ledger file, or --no-write.",
                ) from exc
    except typer.Exit:
        raise  # an envelope from the --as-run transaction (E_DB, access): already emitted
    except ck.CheckError as exc:
        emit(Envelope.failure(exc.code, str(exc), hint=exc.hint), json_)
    except Exception as exc:  # noqa: BLE001 - one envelope, always
        emit(
            Envelope.failure(
                "E_CHECK_INTERNAL",
                f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}",
                hint="Check both paths (`caliper data validate <later data>`), then report it "
                "if it persists.",
            ),
            json_,
        )
    entries = got["entries"]
    warnings = []
    pend = [e for e in entries if e["status"] == "pending"]
    if pend:
        last = max(e["window"]["last_day"] for e in pend)
        warnings.append(
            Problem(
                code="W_CHECK_PENDING",
                message=f"{len(pend)} forecast(s) cover days the data doesn't reach yet "
                f"(the last ends {last}).",
                hint="Check again once the data runs past the window.",
            )
        )
    inc = [e for e in entries if e["status"] == "incomplete"]
    if inc:
        warnings.append(
            Problem(
                code="W_CHECK_INCOMPLETE",
                message=f"{len(inc)} forecast(s) can't be scored: some regions' KPI is "
                "missing on some days of the window (missing is unknown, not zero).",
                hint="Fill the KPI gaps (or mark them observed) and check again.",
            )
        )
    sets_ran = {e["key"].rsplit("/", 1)[0] for e in entries if e["plan_ran"]}
    lost = {
        e["key"].rsplit("/", 1)[0]
        for e in entries
        if e["status"] == "scored" and e["key"].rsplit("/", 1)[0] not in sets_ran
    }
    if lost:
        extra = sorted({c for e in entries if e["spend"] for c in e["spend"]["unassumed"]})
        warnings.append(
            Problem(
                code="W_CHECK_PLAN_DIFFERS",
                message=f"In {len(lost)} prediction set(s) the spend that ran differs from "
                f"every plan forecast (more than {ck.TOTAL_TOLERANCE:.0%} in total or "
                f"{ck.MIX_TOLERANCE:.0%} of the mix), so a hit or miss there says little"
                + (
                    f"; {', '.join(extra)} spent but no forecast assumed any spend there"
                    if extra
                    else ""
                )
                + ".",
                hint="See each entry's spend: total_change, mix_distance and unassumed.",
            )
        )
    for f in got["as_run_failed"]:
        warnings.append(
            Problem(
                code="W_CHECK_AS_RUN",
                message=f"No re-forecast under the spend that ran for {f['set']}: "
                f"{f['code']}: {f['message']}",
                hint="Its forecasts are still checked as they were written.",
            )
        )
    if got["skipped"]:
        warnings.append(
            Problem(
                code="W_CHECK_SKIPPED",
                message=f"{len(got['skipped'])} JSON file(s) in the folder aren't predictions "
                f"and were skipped: {', '.join(got['skipped'][:3])}.",
            )
        )
    if any(e["status"] == "scored" and e["fit_converged"] is False for e in entries):
        warnings.append(
            Problem(
                code="W_CHECK_UNCONVERGED",
                message="Some forecasts came from a fit that didn't converge.",
            )
        )
    if got["data_warnings"]:
        warnings.append(
            Problem(
                code="W_CHECK_DATA",
                message=f"The later data has {len(got['data_warnings'])} warning(s).",
                hint=f"caliper data validate {data} --json",
            )
        )
    emit(
        Envelope.success(
            {
                "ledger": str(path) if write else None,
                "prediction_sets": got["sets"],
                "checked": entries,
                # the keys of this check's forecasts that count (at most one per set)
                "counted": [e["key"] for e in ck.counted(entries)],
                "summary": led["summary"],
            },
            warnings=warnings,
            next_steps=([f"caliper check {predictions} <later data> --json"] if pend else [])
            + (
                [
                    f"caliper check {predictions} {data} --as-run -w {workspace} --token <token> --json"
                ]
                if lost and not as_run
                else []
            ),
        ),
        json_,
    )


@app.command("report")
def report_cmd(
    source: Annotated[
        Path, typer.Argument(help="A data folder in the input contract (dataset.yaml and tables).")
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            help="Where to write report.md and report.json (default: caliper-report/<workspace>)."
        ),
    ] = None,
    spec_file: Annotated[
        Path | None,
        typer.Option(
            "--spec",
            help="A ModelSpec JSON to fit instead of the default, the configuration Caliper's "
            "calibrated ranges were learned on (D644).",
        ),
    ] = None,
    trust: Annotated[
        bool,
        typer.Option(
            "--trust/--no-trust",
            help="Grade every channel with the trust report (refits the model several times: "
            "minutes to tens of minutes). On by default.",
        ),
    ] = True,
    business_model: Annotated[
        str | None,
        typer.Option(help="For the trust report's simulated evidence: dtc, saas, b2b..."),
    ] = None,
    calibrate: Annotated[
        str,
        typer.Option(
            help="auto (default): calibrate on the folder's experiments table if it has one, "
            "each test taken as the channel's return over the whole history (D640); window, "
            "test (each test dated to its own days) or off."
        ),
    ] = "auto",
    seed: Annotated[int, typer.Option(help="Sampler seed of the default spec.")] = 1,
    intake: Annotated[
        Path | None,
        typer.Option(
            help="The brand's intake (context/intake.yaml, skill setup): its goals set the "
            "targets each channel is compared with and the budget shift's limits (D646)."
        ),
    ] = None,
    previous: Annotated[
        Path | None,
        typer.Option(
            help="An earlier report.json to compare with and track suggestions from "
            "(default: the report.json already in --out, if there is one) (D647)."
        ),
    ] = None,
    compare: Annotated[
        bool,
        typer.Option(
            "--compare/--no-compare",
            help="Compare with the earlier report (--previous, or the one in --out).",
        ),
    ] = True,
    actions: Annotated[
        Path | None,
        typer.Option(
            help="The actions log (context/actions.yaml): what was done about earlier "
            "suggestions, by id; the report says whether each was resolved (D647)."
        ),
    ] = None,
    twin: Annotated[
        Path | None,
        typer.Option(
            help="A brand twin's twin_leans.json (`caliper-sim twin <folder> --n 4 --fit report "
            "--out <dir>`): the report shows which channels the model tended to over- or "
            "under-rate on look-alike brands, and cautions on budget moves against them (D685)."
        ),
    ] = None,
    check_earlier: Annotated[
        bool,
        typer.Option(
            "--check/--no-check",
            help="First check the predictions earlier reports left in --out against this "
            "data, under the spend that ran (`caliper check --as-run`), and show the result "
            "(D696). Costs one refit of each covered set's fit on every run (about a minute "
            "each on the demo).",
        ),
    ] = True,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """From a data folder to a plain-English report, in one command.

    Validates and loads the folder, checks readiness, fits the model, grades how far to
    trust each channel, and works out a budget shift and what to test next, each as its own
    recorded run; then writes report.md (for people) and report.json (for tools) and
    records the report as a replayable run. Needs a token that may fit in the workspace.

    When --out holds predictions an earlier report wrote, this data checks them first
    (`caliper check --as-run`, kept in checks.json) and the report says how they did."""
    from datetime import UTC, datetime

    from caliper import analyses
    from caliper.brand_report import pipeline
    from caliper.brand_report.render import build

    if calibrate not in ("auto", "window", "test", "off"):
        emit(
            Envelope.failure(
                "E_BAD_OPTION",
                f"--calibrate must be auto, window, test or off, not {calibrate!r}",
            ),
            json_,
        )
    if not token:
        emit(
            Envelope.failure(
                "E_UNAUTHENTICATED",
                "caliper report fits a model, which needs a token that may fit in the workspace.",
                hint="Pass --token or set CALIPER_TOKEN (the admin token `caliper workspace "
                "create` printed, or an agent token from `caliper auth token`).",
            ),
            json_,
        )
    if not (source / "dataset.yaml").is_file():
        emit(
            Envelope.failure(
                "E_SOURCE",
                f"{source} isn't a data folder: it has no dataset.yaml",
                hint="Point at the folder holding dataset.yaml and the tables (skill "
                "prepare-data).",
            ),
            json_,
        )

    if spec_file is not None:
        raw = _read_file(spec_file, json_)
        try:
            ModelSpec.model_validate_json(raw)
        except ValueError as exc:
            emit(_invalid("E_BAD_SPEC", "spec", exc, "model_spec", raw), json_)
    out_dir = out or Path("caliper-report") / workspace
    from caliper.trust.service import BUSINESS_MODELS

    if business_model is not None and business_model not in BUSINESS_MODELS:
        emit(
            Envelope.failure(
                "E_BAD_OPTION",
                f"--business-model must be one of {', '.join(BUSINESS_MODELS)}, "
                f"not {business_model!r}",
            ),
            json_,
        )

    def check(s):
        from caliper.workspaces import require_access, require_role

        _require_workspace(s, workspace)
        actor = _who(s, token)
        # the same check `caliper fit` makes, before anything is loaded
        if actor.kind == "user":
            require_role(s, workspace, actor, FIT_ROLES)
        else:
            require_access(s, workspace, actor)

    goals, intake_warnings = None, []
    if intake is not None:
        answers, intake_warnings = _read_intake(intake, json_)
        goals = pipeline.goals_from_intake(answers, intake)
    prev_entry, prev_warnings = None, []
    if previous is not None and not compare:
        emit(
            Envelope.failure("E_BAD_OPTION", "--previous and --no-compare contradict each other"),
            json_,
        )
    if compare:
        given = previous is not None
        prev_path = previous if given else out_dir / "report.json"
        if given or prev_path.is_file():
            prev_entry, why = _read_previous(prev_path)
            if why is not None and given:
                emit(
                    Envelope.failure(
                        "E_PREVIOUS_INVALID",
                        f"{prev_path} can't be compared with: {why}",
                        hint="Pass a report.json that `caliper report` wrote, or --no-compare.",
                    ),
                    json_,
                )
            if why is not None:
                prev_warnings.append(
                    Problem(
                        code="W_PREVIOUS_SKIPPED",
                        message=f"{prev_path} is in the output folder but can't be compared "
                        f"with ({why}), so this report isn't compared with an earlier one.",
                        hint="Pass --previous <report.json>, or --no-compare.",
                    )
                )
    action_list = None
    if actions is not None:
        action_list = _read_actions(actions, json_)
    twin_entry = None
    if twin is not None:
        twin_entry = _read_twin(twin, json_)

    _txn(check, json_)
    if spec_file is not None:  # kept beside the report (and `--spec -` read once, here)
        out_dir.mkdir(parents=True, exist_ok=True)
        spec_file = out_dir / "spec.json"
        spec_file.write_text(raw)
    st = pipeline.Settings(
        source=source,
        workspace=workspace,
        token=token,
        spec_file=spec_file,
        trust=trust,
        business_model=business_model,
        calibrate=calibrate,
        seed=seed,
        out=out_dir,
        goals=goals,
        check=check_earlier,
    )
    got = pipeline.run(st)
    from caliper.clock import today

    bundle = got.bundle(st, today().isoformat())
    if prev_entry is not None:
        bundle["previous"] = prev_entry
    if action_list is not None:
        bundle["actions"] = action_list
    if twin_entry is not None:
        bundle["twin"] = twin_entry
    rep, md = build(bundle)
    snap = (got.get("load") or {}).get("data", {}) or {}
    rid = None
    if snap.get("snapshot_id"):

        def rec(s):
            actor = _actor_or_operator(s, token, workspace)
            r, _ = analyses.record(
                s,
                "brand_report",
                snap["snapshot_id"],
                actor,
                workspace_id=workspace,
                params={"bundle": bundle},
                reason="caliper report",
            )
            return r

        rid = _txn(rec, json_)
    out_dir = st.out
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {**rep, "report_run_id": rid}
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2, default=str) + "\n")
    pred_file = _write_predictions(out_dir, got.get("forecast"), rep)
    (out_dir / "report.md").write_text(md + "\n")
    from caliper.brand_report.render import chart_files

    charts = chart_files(rep)
    for stale in ("roi.svg", "contribution.svg", "budget.svg"):  # from an earlier report
        if stale not in charts:
            (out_dir / "charts" / stale).unlink(missing_ok=True)
    if charts:
        (out_dir / "charts").mkdir(exist_ok=True)
        for name, svg in charts.items():
            (out_dir / "charts" / name).write_text(svg)
    data = {
        "report_run_id": rid,
        "complete": rep["complete"],
        "markdown": str(out_dir / "report.md"),
        "json": str(out_dir / "report.json"),
        "charts": [str(out_dir / "charts" / n) for n in sorted(charts)],
        "predictions": None if pred_file is None else str(pred_file),
        "written_at": datetime.now(UTC).isoformat(),
    }
    steps = [f"Read {out_dir / 'report.md'}"] + ([f"caliper replay {rid}"] if rid else [])
    if not rep["complete"]:
        f = got.failed or {}
        errs = [
            Problem(
                code=e.get("code") or "E_STEP",
                message=f"{f.get('step')}: {e.get('message')}",
                hint=e.get("hint"),
            )
            for e in f.get("errors") or []
        ] or [Problem(code="E_STEP", message=f"{f.get('step')} failed")]
        emit(
            Envelope(
                ok=False,
                data=data,
                errors=errs,
                warnings=[
                    *intake_warnings,
                    *prev_warnings,
                    *_tracking_warnings(rep),
                    *_twin_warnings(rep),
                ],
                next_steps=steps,
            ),
            json_,
        )
    warnings = [
        *intake_warnings,
        *prev_warnings,
        *_tracking_warnings(rep),
        *_twin_warnings(rep),
        *(Problem(**w) for w in pipeline.step_warnings(got)),
    ]
    lim = (got.goals or {}).get("limits") or {}
    if lim.get("fixed_not_in_model"):
        warnings.append(
            Problem(
                code="W_INTAKE_CHANNEL_UNKNOWN",
                message=f"{intake}: fixed_budget is set on "
                f"{', '.join(lim['fixed_not_in_model'])}, which the model has no channel "
                "called, so it was not applied.",
                hint="An intake channel's name must be the data's channel_id.",
            )
        )
    if pred_file is not None:
        steps = [
            *steps,
            f"Once the data runs past the forecasts' windows: caliper check {out_dir} "
            f"<later data folder> --as-run -w {workspace} --token <token> --json (or rerun "
            "this report on the later data with the same --out: it checks them first)",
        ]
    emit(Envelope.success(data, warnings=warnings, next_steps=steps), json_)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8700) -> None:
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("caliper.api:app", host=host, port=port)


@app.command("mcp")
def mcp_cmd(transport: str = "stdio") -> None:
    """Run the MCP server (stdio by default). Acts as CALIPER_ACTOR (default agent:mcp)."""
    from caliper.mcp import server

    server.run(transport)  # type: ignore[arg-type]


# ---------------------------------------------------------------- data contract (D110)
# A company's agent prepares the tables (prepare-data skill); Caliper validates
# them and freezes them into a snapshot. Caliper has no pipeline of its own.
ManifestOpt = Annotated[
    Path | None,
    typer.Option("--manifest", "-m", help="dataset.yaml (default: <dir>/dataset.yaml)."),
]
SchemaOpt = Annotated[
    str | None,
    typer.Option("--schema", help="Postgres schema holding the tables (or ?schema= in the URL)."),
]
SourceArg = Annotated[
    str, typer.Argument(help="Directory of Parquet/CSV tables, or a postgresql:// URL.")
]


def _internal(exc: Exception) -> Envelope:
    return Envelope.failure(
        "E_DATA_INTERNAL",
        f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}",
        hint="Not a problem with the data's contents: check the storage URL and database, "
        "then report it if it persists.",
    )


def _report_envelope(report, data: dict | None = None, next_steps=None) -> Envelope:
    return Envelope(
        ok=report.ok,
        data=data if data is not None else report.as_dict(),
        warnings=[f.problem() for f in report.warnings],
        errors=[f.problem() for f in report.errors],
        next_steps=next_steps or [],
    )


@data_app.command("validate")
def data_validate(
    source: SourceArg,
    manifest: ManifestOpt = None,
    schema: SchemaOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Check a dataset against the input contract. Lists every problem, with a code and a hint."""
    from caliper.data import validate

    try:
        report, _ = validate(source, manifest, schema)
    except Exception as exc:  # noqa: BLE001 - one envelope, always
        emit(_internal(exc), json_)
    extra = (f" --manifest {manifest}" if manifest else "") + (
        f" --schema {schema}" if schema else ""
    )
    steps = (
        # a load belongs to one workspace (D100): without -w it lands in `default`
        [f"caliper data load {source}{extra} -w <workspace-id> --json"]
        if report.ok
        else ["Fix the errors (each has a hint), then validate again."]
    )
    emit(_report_envelope(report, next_steps=steps), json_)


@data_app.command("import-sommmelier")
def data_import_sommmelier(
    csv_path: Annotated[Path, typer.Argument(help="Sommmelier's data CSV (weekly or daily).")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Folder to write the dataset to.")],
    calibration: Annotated[
        Path | None,
        typer.Option(
            "--calibration",
            help="Sommmelier's calibration.json: its experiments come back as drafts to date.",
        ),
    ] = None,
    kpi: Annotated[
        str | None,
        typer.Option("--kpi", help="KPI column (default: conversions, else revenue)."),
    ] = None,
    brand: Annotated[str | None, typer.Option("--brand", help="Brand name.")] = None,
    currency: Annotated[
        str | None, typer.Option("--currency", help="ISO 4217 currency of spend (USD...).")
    ] = None,
    timezone: Annotated[
        str | None, typer.Option("--timezone", help="IANA zone the dates are in.")
    ] = None,
    geo_unit: Annotated[
        str | None,
        typer.Option("--geo-unit", help="What a geo is: country, region, market or postcode."),
    ] = None,
    week_label: Annotated[
        str,
        typer.Option(
            "--week-label",
            help="Is each weekly row's date the week's first day (start) or last day (end)?",
        ),
    ] = "start",
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite", help="Replace the dataset files in --out (experiments are kept)."
        ),
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """Turn a Sommmelier CSV into a contract dataset folder, then validate it (D648).

    Weekly rows are spread evenly over their seven days, which the model sums back into
    the same weeks (geo-test design and readouts need real daily data). Every assumption
    comes back as a warning."""
    from caliper.data import validate
    from caliper.data.sommmelier import SommmelierImportError, import_sommmelier

    try:
        result = import_sommmelier(
            csv_path,
            out,
            brand=brand,
            currency=currency,
            timezone=timezone,
            geo_unit=geo_unit,
            kpi=kpi,
            calibration=calibration,
            overwrite=overwrite,
            week_label=week_label,
        )
    except SommmelierImportError as exc:
        emit(Envelope.failure(exc.code, exc.message, hint=exc.hint), json_)
    except Exception as exc:  # noqa: BLE001 - one envelope, always
        emit(_internal(exc), json_)
    try:
        report, _ = validate(str(out), None, None)
    except Exception as exc:  # noqa: BLE001
        emit(_internal(exc), json_)
    data = result.as_dict()
    data["validation"] = report.as_dict()
    steps = (
        [f"caliper data load {out} -w <workspace-id> --json"]
        if report.ok
        else [f"Fix the errors (each has a hint), then: caliper data validate {out} --json"]
    )
    if result.experiment_drafts:
        steps.insert(
            0,
            f"Date the experiment drafts and save them as {out}/experiments.csv "
            "(skill prepare-data), then validate again.",
        )
    emit(
        Envelope(
            ok=report.ok,
            data=data,
            warnings=[Problem(**w) for w in result.warnings]
            + [f.problem() for f in report.warnings],
            errors=[f.problem() for f in report.errors],
            next_steps=steps,
        ),
        json_,
    )


@data_app.command("load")
def data_load(
    source: SourceArg,
    workspace: Annotated[
        str,
        typer.Option(
            "--workspace",
            "-w",
            envvar="CALIPER_WORKSPACE",
            help="Workspace the data belongs to (required). Only it sees the data.",
        ),
    ],
    manifest: ManifestOpt = None,
    schema: SchemaOpt = None,
    token: Annotated[
        str | None,
        typer.Option(
            "--token",
            envvar="CALIPER_TOKEN",
            help="Optional: the load is recorded and audited as this token's actor, which must "
            "be able to use the workspace. Without one, as the local operator (D171).",
        ),
    ] = None,
    promote: Annotated[
        bool,
        typer.Option(
            "--promote/--no-promote",
            help="--no-promote: a reference-only load. Its snapshot can be fitted with "
            "--snapshot (e.g. a gap-free --clean copy for a Meridian reference fit), but it "
            "doesn't become the workspace's current data (readiness, data health and fits "
            "without --snapshot keep the newest promoted load).",
        ),
    ] = True,
    json_: JsonOpt = False,
) -> None:
    """Validate, then freeze the data into a snapshot and record the load as a run (audited).

    The load becomes the workspace's current data unless --no-promote."""
    from caliper import audit
    from caliper.data import load

    result = None

    def go(s):
        nonlocal result
        _require_workspace(s, workspace)
        actor = _actor_or_operator(s, token, workspace)
        report, result = load(
            s,
            source,
            manifest=manifest,
            schema=schema,
            workspace_id=workspace,
            actor=actor,
            promote=promote,
        )
        if result is not None:
            audit.record(
                s,
                actor,
                "data.load",
                target=result["snapshot_id"],
                reason=f"data load from {report.origin}",
                run_ids=[result["run_id"]],
                payload={
                    "origin": report.origin,
                    "first_day": result.get("first_day"),
                    "last_day": result.get("last_day"),
                    "geos": result.get("geos"),
                    "warnings": sorted({f.code for f in report.warnings}),
                    "promoted": promote,
                    "via": "cli",
                    **({"os_user": _os_user()} if actor.kind == "system" else {}),
                },
                workspace_id=workspace,
            )
        return report

    try:
        report = _txn(go, json_)
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - e.g. object storage unreachable
        emit(_internal(exc), json_)
    if result is None:
        emit(
            _report_envelope(report, next_steps=["Run `caliper data validate` and fix the errors."]),
            json_,
        )
    snap = result["snapshot_id"]
    steps = (
        [
            f"caliper readiness -w {workspace} --snapshot {snap}",
            f"caliper replay {result['run_id']}",
        ]
        if promote
        else [
            f"Reference-only: fit it by id, e.g. caliper fit --engine meridian --spec spec.json "
            f"--snapshot {snap} -w {workspace}. The workspace's current data is unchanged.",
            f"caliper replay {result['run_id']}",
        ]
    )
    emit(
        _report_envelope(report, data={**result, "validation": report.as_dict()}, next_steps=steps),
        json_,
    )


GEO_COVERAGE_WARN = 0.9


def _geo_coverage(warnings: list[Problem], errors: list[Problem], workspace: str) -> dict:
    """Per-channel share of spend placed in a geo (not UNKNOWN), from the workspace's
    newest data load."""
    from caliper.data import latest_snapshot
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope

    try:
        with session_scope() as s:
            snap = latest_snapshot(s, workspace)
            if snap is None:
                return {"ok": True, "workspace_id": workspace, "loaded": False, "channels": {}}
            ds = load_snapshot(s, snap)
    except Exception as exc:  # noqa: BLE001
        errors.append(
            Problem(
                code="E_DATA_UNREADABLE",
                message=f"The newest data load in {workspace} can't be read "
                f"({type(exc).__name__}).",
                hint="Check CALIPER_STORAGE_URL points at the storage it was loaded into, or load "
                "the data again with `caliper data load`.",
            )
        )
        return {"ok": False, "workspace_id": workspace}
    cov = {c: round(ds.geo_coverage.get(c, 1.0), 4) for c in ds.channels}
    for ch, share in cov.items():
        if share < GEO_COVERAGE_WARN:
            warnings.append(
                Problem(
                    code="W_GEO_COVERAGE_LOW",
                    message=f"{ch}: only {share:.0%} of spend maps to a brand geo.",
                    hint="Extend the geo crosswalk (prepare-data skill), then load again.",
                )
            )
    return {
        "ok": True,
        "workspace_id": workspace,
        "loaded": True,
        "snapshot_id": snap,
        "channels": cov,
    }


# --- Fits: the Caliper engine (Rust, local, the default) or a reference engine on Modal ---

FIT_ROLES = {"analyst", "approver", "admin"}


@app.command()
def fit(
    spec_file: Annotated[Path, typer.Option("--spec", help="ModelSpec JSON file, or - for stdin.")],
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            help="caliper (the default: Rust, on this machine, no Modal), or a reference engine "
            "on Modal behind the compute gate: meridian or pymc-marketing.",
        ),
    ] = "caliper",
    snapshot: Annotated[
        str | None,
        typer.Option(
            "--snapshot", help="Snapshot id to fit (from `caliper data load` or `caliper readiness`)."
        ),
    ] = None,
    dataset: Annotated[
        str | None,
        typer.Option(
            "--dataset",
            help="Instead of --snapshot: a dataset .npz, 'meridian-sample' or "
            "'meridian-sample:GEOSxWEEKS' (frozen as a snapshot first).",
        ),
    ] = None,
    gpu: Annotated[
        bool, typer.Option("--gpu", help="Fit on a T4 GPU (--engine meridian only).")
    ] = False,
    async_: Annotated[bool, typer.Option("--async", help="Queue a job; return its id.")] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Refit even if cached.")] = False,
    calibrate: Annotated[
        bool,
        typer.Option(
            "--calibrate",
            help="Turn the snapshot's experiments (those on its KPI) into ROI priors over the "
            "tests' dates, as Meridian calibrates; --engine caliper only.",
        ),
    ] = False,
    readout: Annotated[
        list[str] | None,
        typer.Option(
            "--readout",
            help="With --calibrate: also calibrate on this readout run's test "
            "(`caliper readout`); repeat for more.",
        ),
    ] = None,
    calibrate_scope: Annotated[
        str,
        typer.Option(
            "--calibrate-scope",
            help="With --calibrate: 'test' (default) dates each test's ROI to its own days, "
            "as Meridian does; 'window' takes it as the channel's ROI over the whole fitted "
            "window (a test run after the history counts), the reading whose narrower "
            "intervals were validated (D639, D640).",
        ),
    ] = "test",
    reason: Annotated[str, typer.Option(help="Why this run was started.")] = "model fit",
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    json_: JsonOpt = False,
) -> None:
    """Fit a marketing mix model on a loaded snapshot and record the run.

    The default engine, caliper, is Meridian's model in Rust: it runs here in seconds to
    minutes, needs no Modal, and leaves unobserved KPI cells out of the model. meridian
    and pymc-marketing are reference engines on Modal (paid, behind `[compute]
    modal_enabled`), cached by spec, data, seed and version."""
    from caliper.jobs import execution_options
    from caliper.workspaces import AccessError, require_access, require_role

    raw_spec = _read_file(spec_file, json_)
    try:
        spec = ModelSpec.model_validate_json(raw_spec)
    except ValueError as exc:
        emit(_invalid("E_BAD_SPEC", "spec", exc, "model_spec", raw_spec), json_)
    try:
        from caliper_adapters import runs as ref_runs
        from caliper_adapters.summarize import UnsupportedSpecError
    except ImportError as exc:
        emit(
            Envelope.failure(
                "E_ADAPTERS_MISSING", str(exc), hint="Install caliper-adapters (uv sync)."
            ),
            json_,
        )
    # Execution options (not inputs: they don't change what is fitted, only how). They go in
    # the job payload for --async and are applied around this fit only (D104).
    options = {"no_cache": True} if no_cache else {}
    if readout and not calibrate:
        emit(
            Envelope.failure(
                "E_BAD_OPTION",
                "--readout needs --calibrate",
                hint="Add --calibrate to turn the readout into the channel's ROI prior.",
            ),
            json_,
        )
    if calibrate_scope not in ("test", "window"):
        emit(
            Envelope.failure(
                "E_BAD_OPTION",
                f"--calibrate-scope must be 'test' or 'window', not {calibrate_scope!r}",
                hint="'window' applies each test's ROI to the whole fitted window (D640).",
            ),
            json_,
        )
    if calibrate_scope != "test" and not calibrate:
        emit(
            Envelope.failure(
                "E_BAD_OPTION",
                "--calibrate-scope needs --calibrate",
                hint="Add --calibrate to turn the experiments into ROI priors.",
            ),
            json_,
        )
    if calibrate and engine != "caliper":
        emit(
            Envelope.failure(
                "E_BAD_OPTION",
                f"--calibrate needs --engine caliper; the {engine} adapter doesn't pass "
                "calibration periods",
                hint="Drop --engine to fit the calibrated model with the Caliper engine.",
            ),
            json_,
        )

    def start(s):
        from caliper import jobs
        from caliper.db.models import Workspace

        actor = _who(s, token)
        if s.get(Workspace, workspace) is None:
            raise AccessError("E_WORKSPACE_NOT_FOUND", f"No workspace {workspace}")
        if actor.kind == "user":
            require_role(s, workspace, actor, FIT_ROLES)
        else:  # agents and schedules fit only in the workspace their token was issued for
            require_access(s, workspace, actor)
        try:
            manifest = ref_runs.build_fit_manifest(
                engine,
                spec,
                dataset,
                actor,
                session=s,
                snapshot=snapshot,
                workspace_id=workspace,
                variant="gpu" if gpu else None,
                reason=reason,
                calibrate=calibrate,
                readouts=readout,
                calibrate_scope=calibrate_scope,
            )
        except KeyError as exc:
            raise AccessError("E_ENGINE_UNKNOWN", str(exc).strip("'\"")) from exc
        # unsupported spec, bad dataset, unobserved KPI, calendar: an AdapterError with a code
        except ValueError as exc:
            code = getattr(exc, "code", None) or (
                "E_UNSUPPORTED_SPEC" if isinstance(exc, UnsupportedSpecError) else "E_DATASET"
            )
            raise AccessError(code, str(exc), hint=getattr(exc, "hint", None)) from exc
        if async_:
            # refuse now, not in the worker, if this needs paid compute that's off (D193)
            from caliper_adapters import compute

            compute.authorize(s, actor, workspace, via="fit")
            ref_runs.preflight(s, manifest)
            job_id = jobs.enqueue(
                s,
                "fit",
                {
                    "manifest": manifest.model_dump(mode="json"),
                    "workspace_id": workspace,
                    "options": options,
                },
                run_id=manifest.run_id,
            )
            return manifest, job_id, None
        # authorises paid compute (refuses here if it's needed and switched off)
        grant = ref_runs.begin_fit(s, manifest, workspace)
        return manifest, None, grant

    # 1. a short transaction: check access, freeze the input, record the run as running
    manifest, job_id, grant = _txn(start, json_)
    run_id = manifest.run_id
    if job_id is not None:
        emit(
            Envelope.success(
                {"job_id": job_id, "run_id": run_id, "queued": True},
                next_steps=["caliper jobs work --once", f"caliper jobs status {job_id}"],
            ),
            json_,
        )
    # 2. the fit itself (local, cache or Modal), with no database session open
    from caliper import progress
    from caliper.runs.store import mark_failed
    from caliper_adapters.compute import calls_of

    remote = manifest.engine.implementation != "rust"
    s_ = manifest.spec.sampler if manifest.spec is not None else None
    draws = f"{s_.chains} x ({s_.warmup} warmup + {s_.draws} draws)" if s_ else "the spec's sampler"
    where = "on Modal" if remote else "on this machine"
    note = (
        f"Fitting {draws} {where}. A Meridian reference fit takes minutes (about 15 on CPU "
        "for the demo); `--async` queues it as a job instead"
        if remote
        else f"Fitting {draws} {where}"
    )
    try:
        with (
            execution_options(options),
            progress.ticking(f"fit {run_id} ({manifest.engine.name})", note=note),
        ):
            result, out = ref_runs.run_fit(manifest, grant)
    except AccessError as exc:  # the compute gate (caliper_adapters.compute)
        calls, problems = calls_of(exc), exc.problems
        _txn(lambda s: mark_failed(s, run_id, calls, problems[0].message), json_)
        emit(Envelope(ok=False, errors=problems), json_)
    except Exception as exc:  # noqa: BLE001 - fit failures become the envelope
        why = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        calls = calls_of(exc)  # a failed Modal call is still billed: it stays on the run (D163)
        _txn(lambda s: mark_failed(s, run_id, calls, why), json_)
        cost = sum(c.estimated_usd for c in calls)
        emit(
            Envelope.failure(
                "E_FIT_FAILED",
                why,
                hint=f"Run {run_id} is marked failed"
                + (f"; its Modal calls (about ${cost:.4f}) are recorded on it" if calls else "")
                + ". "
                + (
                    "Check `modal app logs` for the remote traceback."
                    if remote
                    else f"See `caliper runs show {run_id}`."
                ),
            ),
            json_,
        )
    # 3. a second short transaction: save the result. If that fails (even at commit), the
    # run is marked failed with the paid calls the fit made: they were billed (D163).
    from caliper.db import session_scope

    try:
        with session_scope() as s:
            data = ref_runs.finish_fit(s, result, out, workspace)
    except Exception as exc:  # noqa: BLE001 - the run is marked failed; report it
        calls = list(result.manifest.compute_calls)
        first = str(exc).splitlines()[0] if str(exc) else ""
        why = f"saving the result failed: {type(exc).__name__}: {first}"
        _txn(lambda s: mark_failed(s, run_id, calls, why), json_)
        emit(
            Envelope.failure(
                "E_FIT_NOT_SAVED",
                why,
                hint=f"The fit ran but its result wasn't saved; run {run_id} is marked failed"
                + (" and keeps the cost of its Modal calls" if calls else "")
                + ". Fit again (a reference fit's result is in the fit cache).",
            ),
            json_,
        )
    warnings = []
    cal = manifest.params.get("calibration")
    if cal is not None:
        data = {**data, "calibration": cal}  # which experiment shaped which prior (D202)
        warnings += [
            Problem(
                code=k.get("code", "W_EXPERIMENT_NOT_USED"),
                message=f"experiment {k['experiment_id']} not used: {k['reason']}",
            )
            for k in cal["skipped"]
        ]
        from caliper import interval_calibration as ivc

        spec_d = manifest.spec.model_dump(mode="json") if manifest.spec is not None else None
        tested = set(ivc.tested_channels(spec_d, ivc.window_days(spec_d, manifest.params, None)))
        wide = [c["channel"] for c in cal["channels"] if c["channel"] not in tested]
        if wide and cal.get("scope", "test") == "test":
            warnings.append(
                Problem(
                    code="W_CALIBRATION_TEST_SCOPE",
                    message=f"the tests on {', '.join(wide)} are dated to their own days "
                    "(Meridian's calibration period), a case Caliper's interval studies didn't "
                    "measure, so the calibrated intervals keep the widest widening",
                    hint="If a geo test's return holds for the whole history, refit with "
                    "--calibrate-scope window: its channel can then get the validated, "
                    "narrower interval (D639, D640).",
                )
            )
        elif wide:
            warnings.append(
                Problem(
                    code="W_CALIBRATION_NOT_VALIDATED",
                    message=f"{', '.join(wide)}: calibrated, but outside what D639 validated "
                    "(the default ROI prior with the product rule), so the calibrated "
                    "intervals keep the widest widening",
                    hint="Drop a custom roi_prior on the tested channel to get the validated "
                    "interval (D639).",
                )
            )
        if not cal["channels"]:
            outside = any("inside the fitted dates" in k["reason"] for k in cal["skipped"])
            warnings.append(
                Problem(
                    code="W_NOT_CALIBRATED",
                    message="--calibrate: no experiment could calibrate a channel",
                    hint="See data.calibration.skipped for each experiment's reason."
                    + (
                        " A test run after the history counts with --calibrate-scope window."
                        if outside and cal.get("scope", "test") == "test"
                        else ""
                    ),
                )
            )
    emit(
        Envelope.success(
            data,
            warnings=warnings,
            next_steps=[f"caliper runs show {run_id} --estimates", f"caliper replay {run_id}"],
        ),
        json_,
    )


# --- the scenario lab and the expectations atlas (brief 7.6, D210-) -------------------

SetOpt = Annotated[str, typer.Option("--set", help="dev (tuning) or eval (the frozen atlas set).")]
PerCellOpt = Annotated[int | None, typer.Option(help="Dev set: worlds per world cell (default 1).")]
CellsOpt = Annotated[
    str | None,
    typer.Option(
        help="Only these world cells: business_model/profile/variant, * wildcards, "
        "comma separated (e.g. saas/*/sampled)."
    ),
]
LimitOpt = Annotated[int | None, typer.Option(help="Eval set: only worlds with index below this.")]


def _lab(fn, json_: bool, next_steps=None):
    """Run a lab command; LabError becomes the envelope."""
    try:
        from caliper_sim.lab.budget import BudgetError
        from caliper_sim.lab.commands import LabError
    except ImportError:
        emit(
            Envelope.failure(
                "E_LAB_UNAVAILABLE",
                "the scenario lab needs caliper-sim",
                hint="Run from the workspace checkout (`uv sync`).",
            ),
            json_,
        )
    try:
        data = fn()
    except LabError as exc:
        emit(Envelope.failure(exc.code, str(exc), hint=exc.hint), json_)
    except BudgetError as exc:  # the shared ledger couldn't be located, locked or read
        emit(
            Envelope.failure("E_LAB_LEDGER", str(exc), hint="Fix or unlock the spend ledger."),
            json_,
        )
    emit(Envelope.success(data, next_steps=next_steps or []), json_)


def _dev_overrides(warmup: int | None, draws: int | None) -> dict | None:
    if warmup is None and draws is None:
        return None
    return {"warmup": warmup, "draws": draws}


@lab_app.command("plan")
def lab_plan(
    set_: SetOpt = "dev",
    per_cell: PerCellOpt = None,
    cells: CellsOpt = None,
    limit: LimitOpt = None,
    warmup: Annotated[int | None, typer.Option(help="Dev only: sampler warmup.")] = None,
    draws: Annotated[int | None, typer.Option(help="Dev only: sampler draws.")] = None,
    json_: JsonOpt = False,
) -> None:
    """The grid, what's already stored, and the projected Modal cost of running the rest."""
    from caliper_sim.lab import commands

    _lab(
        lambda: commands.plan(
            set_, per_cell, cells, limit, overrides=_dev_overrides(warmup, draws)
        ),
        json_,
    )


@lab_app.command("freeze")
def lab_freeze(
    per_cell: Annotated[
        int | None, typer.Option(help="Eval worlds per world cell (not with --extend).")
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Replace a frozen set (needs a DECISIONS entry).")
    ] = False,
    extend: Annotated[
        bool,
        typer.Option(
            help="Add new world cells and scenarios to the frozen set, changing nothing frozen."
        ),
    ] = False,
    fresh: Annotated[
        bool,
        typer.Option(
            help="With --force: a new evaluation set from a new salt, its seeds disjoint "
            "from every earlier set's and from dev's."
        ),
    ] = False,
    reason: Annotated[
        str, typer.Option(help="Why (the DECISIONS entry), for --force and --extend.")
    ] = "",
    json_: JsonOpt = False,
) -> None:
    """Freeze the evaluation set: seeds, world config hashes and the settings hash."""
    from caliper_sim.lab import commands

    def go():
        if extend:
            if force or fresh or per_cell is not None:
                raise commands.LabError(
                    "E_LAB_FREEZE_OPTIONS",
                    "--extend keeps the frozen per-cell count and settings",
                    "Leave out --per-cell and --force.",
                )
            return commands.extend(reason=reason)
        if per_cell is None:
            raise commands.LabError("E_LAB_FREEZE_OPTIONS", "--per-cell is required")
        return commands.freeze(per_cell, force=force, reason=reason, fresh=fresh)

    _lab(
        go,
        json_,
        next_steps=["caliper lab plan --set eval", "caliper lab run --set eval --target modal"],
    )


def _lab_cap() -> float:
    from caliper_sim.lab import budget

    return budget.CAP_USD


@lab_app.command("run")
def lab_run(
    set_: SetOpt = "dev",
    per_cell: PerCellOpt = None,
    cells: CellsOpt = None,
    limit: LimitOpt = None,
    target: Annotated[str, typer.Option(help="local (a few worlds) or modal.")] = "local",
    cap: Annotated[
        float, typer.Option(help="Refuse if total lab Modal spend would pass this.")
    ] = 100.0,
    note: Annotated[str, typer.Option(help="Recorded in the spend ledger.")] = "",
    warmup: Annotated[int | None, typer.Option(help="Dev only: sampler warmup.")] = None,
    draws: Annotated[int | None, typer.Option(help="Dev only: sampler draws.")] = None,
    json_: JsonOpt = False,
) -> None:
    """Run world units (stored content-addressed; reruns resume). Modal runs are refused if
    spent plus projected cost would pass the cap, and stop early if a batch runs dear."""
    from caliper_sim.lab import commands

    if not math.isfinite(cap) or cap < 0:
        emit(
            Envelope.failure(
                "E_LAB_CAP_INVALID",
                f"the cap must be a finite amount of dollars, not {cap!r}",
                hint=f"Pass --cap with a number between 0 and {_lab_cap():.0f}.",
            ),
            json_,
        )
    if cap > _lab_cap():
        emit(
            Envelope.failure(
                "H_LAB_CAP",
                f"the owner approved ${_lab_cap():.0f} of Modal for the lab",
                hint="A higher cap needs the owner's approval.",
            ),
            json_,
        )
    _lab(
        lambda: commands.run(
            set_, per_cell, cells, limit, target, cap, note, overrides=_dev_overrides(warmup, draws)
        ),
        json_,
        next_steps=["caliper lab atlas", "caliper lab spend"],
    )


def _unsettled(led: dict, settle_s: float = 2 * 3600) -> list[str]:
    """Batches billed less than `settle_s` after they ended: Modal's billing for them may
    still change (its usage report lags)."""
    from datetime import datetime

    out = []
    for b in led.get("batches", []):
        end, billed = b.get("ended"), b.get("billed_at")
        if not end or not billed:  # not billed by the lab (e.g. an entry added by hand)
            continue
        lag = (datetime.fromisoformat(billed) - datetime.fromisoformat(end)).total_seconds()
        if lag < settle_s:
            out.append(f"`{b['batch_id']}`" + (f" ({b['note'][:40]}...)" if b.get("note") else ""))
    return out


def _not_run_by_profile(m: dict, recs: list[dict]) -> dict[str, int]:
    """Frozen eval worlds without a stored record, counted by data profile."""
    have = {(r["task"]["business_model"], r["task"]["profile"], r["task"]["variant"],
             r["task"]["index"]) for r in recs}  # fmt: skip
    out: dict[str, int] = {}
    for w in m["worlds"]:
        if (w["business_model"], w["profile"], w["variant"], w["index"]) not in have:
            out[w["profile"]] = out.get(w["profile"], 0) + 1
    return out


@lab_app.command("atlas")
def lab_atlas(
    set_: SetOpt = "eval",
    out: Annotated[
        Path | None,
        typer.Option(help="Output directory (default bench/atlas; dev: bench/atlas/dev)."),
    ] = None,
    target: Annotated[str, typer.Option(help="Whose records: modal or local.")] = "modal",
    json_: JsonOpt = False,
) -> None:
    """Build the expectations atlas from the stored records of a set (default: the frozen
    eval set) into bench/atlas/: atlas.json, parquet tables, charts and README.md."""
    from caliper_sim.lab import commands, report
    from caliper_sim.lab.budget import load_ledger, spent
    from caliper_sim.lab.settings import DEFAULT

    def go():
        # only the frozen eval set writes bench/atlas (what `caliper expect` reads)
        default = commands.ATLAS_DIR if set_ == "eval" else commands.ATLAS_DIR / set_
        if set_ != "eval" and out is not None and out.resolve() == commands.ATLAS_DIR.resolve():
            raise commands.LabError(
                "E_LAB_ATLAS_OUT",
                f"--out {out} is the eval atlas; a {set_} atlas can't overwrite it",
                f"Leave out --out (it writes {default}) or pick another directory.",
            )
        recs = commands.upgrade_records(commands.records_for(set_, target))
        if not recs:
            raise commands.LabError(
                "E_LAB_NO_RECORDS", f"no stored {set_} records", "Run `caliper lab run` first."
            )
        m = commands.load_manifest() if set_ == "eval" else None
        meta = {
            "eval_manifest_hash": m["manifest_hash"] if m else f"{set_}-set",
            "settings_hash": recs[0]["settings_hash"],
            "settings": m["settings"] if m else json.loads(DEFAULT.canonical_json()),
            "spend_usd": spent(load_ledger()),
            "set": set_,
            "n_manifest_worlds": len(m["worlds"]) if m else None,
            "not_run_by_profile": _not_run_by_profile(m, recs) if m else {},
            "unsettled": _unsettled(load_ledger()),
        }
        return report.write(recs, out or default, meta)

    _lab(go, json_, next_steps=["caliper expect --json"])


@lab_app.command("spend")
def lab_spend(
    reconcile: Annotated[bool, typer.Option(help="Fill in billed costs from Modal.")] = True,
    export: Annotated[
        bool,
        typer.Option(
            help="Also write the shared ledger to bench/atlas/spend.json, the committed snapshot."
        ),
    ] = False,
    json_: JsonOpt = False,
) -> None:
    """The lab's Modal spend: every batch, measured and billed, against the lab's cap. The
    ledger is shared by every worktree of the clone (in the git common dir, D320)."""
    from caliper_sim.lab import commands

    _lab(lambda: commands.spend(reconcile, export), json_)


scenario_app = typer.Typer(
    no_args_is_help=True,
    help="Decision scenarios on simulated brands: what happens, and how well each "
    "approach predicts it.",
)
lab_app.add_typer(scenario_app, name="scenario")


@scenario_app.command("scale-up")
def lab_scenario_scale_up(
    world: Annotated[str, typer.Option(help="Business model.")] = "plg",
    profile: Annotated[str, typer.Option(help="Data profile.")] = "typical",
    seeds: Annotated[str, typer.Option(help="Dev seeds, e.g. 0-7 or 0,3,5.")] = "0-5",
    target: Annotated[
        float, typer.Option(help="Total paid spend a month, in the world's currency.")
    ] = 800_000.0,
    out: Annotated[Path | None, typer.Option(help="Also write the full result here.")] = None,
    json_: JsonOpt = False,
) -> None:
    """If paid media rises to TARGET a month, what happens, and how well do the MMM, the
    MMM with short geo tests, the MMM with a scale test and a staged ramp predict it?
    Local dev worlds only (no Modal); about a minute a world."""
    from caliper_sim.lab import commands

    _lab(lambda: commands.scale_up(world, profile, seeds, target, out), json_)


@app.command("expect")
def expect_cmd(
    snapshot: SnapshotOpt = None,
    workspace: WsOpt = "default",
    intake: Annotated[
        Path | None, typer.Option(help="Intake answers (business model, past experiments).")
    ] = None,
    history_days: Annotated[
        float | None, typer.Option(help="Days of history (instead of a snapshot).")
    ] = None,
    geos: Annotated[float | None, typer.Option(help="Regions.")] = None,
    channels: Annotated[float | None, typer.Option(help="Paid channels.")] = None,
    kpi_type: Annotated[str | None, typer.Option(help="revenue or count.")] = None,
    business_model: Annotated[
        str | None, typer.Option(help="e.g. saas, dtc, 'mobile app'.")
    ] = None,
    experiments: Annotated[int | None, typer.Option(help="Experiments run so far.")] = None,
    json_: JsonOpt = False,
) -> None:
    """What the expectations atlas says to expect for a brand like this one: how wrong the
    ROI estimates were for similar simulated brands, how often the budget move was right,
    and what tests added. From a loaded snapshot (-w/--snapshot) or a profile you give."""
    import yaml

    from caliper import expect as ex

    atlas = ex.load_atlas()
    if atlas is None:
        emit(
            Envelope.failure(
                "E_NO_ATLAS",
                "no expectations atlas found",
                hint="Build it with `caliper lab atlas`, or set CALIPER_ATLAS.",
            ),
            json_,
        )
    try:
        ex.check_provenance(atlas)
    except ex.AtlasProvenanceError as exc:
        emit(
            Envelope.failure(
                "E_ATLAS_NOT_EVAL",
                str(exc),
                hint="Only an atlas built by `caliper lab atlas --set eval` is quoted.",
            ),
            json_,
        )
    answers = None
    if intake is not None:
        from caliper.contracts.intake import Intake

        try:
            answers = Intake.model_validate(yaml.safe_load(intake.read_text()))
        except (OSError, ValueError, yaml.YAMLError) as exc:
            emit(Envelope.failure("E_INTAKE_INVALID", f"{intake}: {exc}".splitlines()[0]), json_)
    explicit = any(v is not None for v in (history_days, geos, channels, kpi_type))
    if explicit:
        out = ex.expect(
            history_days=history_days,
            n_geos=geos,
            n_channels=channels,
            kpi_type=kpi_type,
            business_model=business_model or (answers.business_model if answers else None),
            n_experiments=experiments
            if experiments is not None
            else (len(answers.past_experiments) if answers else 0),
            atlas=atlas,
        )
    else:
        from caliper.datasets import load_snapshot
        from caliper.screen import experiments_for

        def go(s):
            snap = _snapshot(s, snapshot, workspace, json_)
            return load_snapshot(s, snap), len(experiments_for(s, snap, workspace)), snap

        data, n_exp, snap = _txn(go, json_)
        if business_model and answers is None:
            from types import SimpleNamespace

            answers = SimpleNamespace(business_model=business_model, past_experiments=[])
        out = ex.for_dataset(
            data,
            answers,
            atlas=atlas,
            n_experiments=experiments if experiments is not None else n_exp,
        )
        out["data_snapshot_id"] = snap
    warnings = [Problem(code="W_EXPECT", message=w) for w in out.get("warnings", [])]
    emit(
        Envelope.success(
            out, warnings=warnings, next_steps=["Read bench/atlas/README.md for the whole atlas."]
        ),
        json_,
    )


# --- sbc ---------------------------------------------------------------------------

TargetOpt = Annotated[
    str,
    typer.Option(
        help="local (one worker, at most 100 fits) or modal (behind the lab's budget guard)."
    ),
]
ShareOpt = Annotated[
    float | None,
    typer.Option(help="Modal: refuse if SBC's spend would pass this (at most its $8 share)."),
]


def _sbc(fn, json_: bool, next_steps=None):
    """Run an SBC command; SbcError becomes the envelope, warnings become W_SBC."""
    try:
        from caliper_sim.sbc.commands import SbcError
    except ImportError:
        emit(
            Envelope.failure(
                "E_SBC_UNAVAILABLE",
                "SBC needs caliper-sim and the Rust extension",
                hint="Run from the workspace checkout (`uv sync`, `make engine`).",
            ),
            json_,
        )
    try:
        data, warns = fn()
    except SbcError as exc:
        emit(Envelope.failure(exc.code, str(exc), hint=exc.hint), json_)
    emit(
        Envelope.success(
            data,
            warnings=[Problem(code="W_SBC", message=w) for w in warns],
            next_steps=next_steps or [],
        ),
        json_,
    )


def _sbc_log(msg: str) -> None:
    sys.stderr.write(msg + "\n")


@sbc_app.command("exact")
def sbc_exact(
    design: Annotated[
        str,
        typer.Option(
            help="synthetic, synthetic:GxTxM (geos x weeks x channels) or "
            "lab:<business model>/<profile>/<seed>, optionally /<variant> (a lab world's media and shape)."
        ),
    ] = "synthetic",
    priors: Annotated[
        str,
        typer.Option(help="product (caliper fit's priors, Meridian's defaults) or informative."),
    ] = "product",
    reps: Annotated[int, typer.Option(help="Replicates (prior draws, each one fit).")] = 50,
    seed: Annotated[int, typer.Option(help="Run seed (replicate i is a pure function of it).")] = 1,
    target: TargetOpt = "local",
    chains: int = 4,
    warmup: int = 500,
    draws: int = 500,
    n_post: Annotated[
        int, typer.Option(help="Posterior draws each truth is ranked among (thinned).")
    ] = 99,
    share: ShareOpt = None,
    note: Annotated[str, typer.Option(help="Recorded in the spend ledger.")] = "",
    json_: JsonOpt = False,
) -> None:
    """Exact SBC: draw parameters from the prior, simulate a KPI from the model, fit it,
    and test whether the true values' ranks among the posterior draws are uniform.

    Says, per quantity (ROI, adstock, Hill, baseline, noise, log-likelihood), whether
    the posterior is calibrated, biased, or too narrow or too wide. Runs resume."""
    from caliper_sim.sbc import commands

    _sbc(
        lambda: commands.run_exact(
            design,
            priors,
            reps,
            seed,
            target=target,
            chains=chains,
            warmup=warmup,
            draws=draws,
            n_post=n_post,
            share=share,
            note=note,
            log=_sbc_log,
        ),
        json_,
        next_steps=["caliper sbc report  # rebuild bench/sbc from stored runs"],
    )


@sbc_app.command("brand")
def sbc_brand(
    cells: Annotated[
        str,
        typer.Option(
            help="Lab world cells, comma separated: <business model>/<profile>, optionally /<variant>."
        ),
    ] = "dtc/typical",
    per_cell: Annotated[int, typer.Option(help="Worlds per cell (dev seeds from 500).")] = 2,
    target: TargetOpt = "local",
    share: ShareOpt = None,
    note: Annotated[str, typer.Option(help="Recorded in the spend ledger.")] = "",
    json_: JsonOpt = False,
) -> None:
    """The brand-shaped calibration check (not exact SBC): fit the lab's worlds as the lab
    does and rank each channel's true ROI and mROI within the posterior."""
    from caliper_sim.sbc import commands

    _sbc(
        lambda: commands.run_brand(
            cells, per_cell, target=target, share=share, note=note, log=_sbc_log
        ),
        json_,
        next_steps=["caliper sbc report"],
    )


@sbc_app.command("check")
def sbc_check(
    reps: Annotated[int, typer.Option(help="Replicates per case.")] = 500,
    json_: JsonOpt = False,
) -> None:
    """Check SBC itself on a model with a known posterior: exact draws must pass and
    deliberately broken posteriors must be flagged with the right shape."""
    from caliper_sim.sbc import commands

    _sbc(lambda: commands.selfcheck(reps=reps), json_)


@sbc_app.command("report")
def sbc_report(
    out: Annotated[Path | None, typer.Option(help="Output directory (default bench/sbc).")] = None,
    json_: JsonOpt = False,
) -> None:
    """Rebuild the SBC bench report (summaries, charts, README tables) from stored runs."""
    from caliper_sim.sbc import report

    _sbc(lambda: (report.build(out), []), json_)


# geo tests: design, readout, experiments (caliper.cli.experiments, D400-)
from caliper.cli import experiments as _experiments  # noqa: E402

_experiments.register(app)

from caliper.cli import guard as _guard  # noqa: E402

_guard.register(app)

from caliper.cli import v2 as _v2  # noqa: E402

_v2.register(app)


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
