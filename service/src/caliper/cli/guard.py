"""`caliper guard`: the experiment guard (package 7, D410-D415).

Reads the ad accounts a test runs in, read-only and only on simulators: checks the
connection, audits a test's setup before launch, monitors it daily, and imports
platform lift studies. It never writes to an ad account: fixes are change lists in
proposals a person approves.
"""

from __future__ import annotations

from typing import Annotated

import typer

from caliper.cli.main import (
    DryRunOpt,
    JsonOpt,
    TokenOpt,
    WsOpt,
    _actor_or_operator,
    _require_workspace,
    _snapshot,
    _txn,
)
from caliper.cli.output import emit
from caliper.contracts import Envelope, Problem

guard_app = typer.Typer(
    no_args_is_help=True,
    help="The experiment guard: read-only checks of the ad accounts a geo test runs in.",
)


def _guarded(fn, json_: bool):
    """`_txn`, with guard and design errors as the envelope (after the rollback)."""
    from caliper.experiments.design import DesignError
    from caliper.guard.errors import GuardError

    try:
        return _txn(fn, json_)
    except (GuardError, DesignError) as exc:
        emit(Envelope.failure(exc.code, exc.message, hint=exc.hint), json_)


@guard_app.command("check")
def check_cmd(
    workspace: WsOpt = "default",
    json_: JsonOpt = False,
) -> None:
    """Check each configured platform connection: the token is read-only and the
    account is reachable. Shows the account's currency and timezone."""
    from caliper.config import load_config
    from caliper.data import latest_snapshot
    from caliper.data.load import load_params
    from caliper.guard.context import connect

    cfg = load_config()

    def go(s):
        _require_workspace(s, workspace)
        sid = latest_snapshot(s, workspace)
        return load_params(s, workspace, sid) if sid else {}

    params = _guarded(go, json_)
    if not cfg.guard.platforms:
        emit(
            Envelope.failure(
                "H_GUARD_NOT_CONNECTED",
                "No platform connection is configured.",
                hint="Add [guard.platforms.<platform>] to caliper.toml with `base_url` and "
                "`token_env`.",
            ),
            json_,
        )
    from caliper.guard.errors import GuardError

    out, errors = {}, []
    for name in sorted(cfg.guard.platforms):
        try:
            client = connect(name, cfg.guard, params)
            scopes = client.check_credentials()
            acct = client.account()
            out[name] = {
                "ok": True,
                "scopes": scopes,
                "account_id": acct.id,
                "currency": acct.currency,
                "timezone": acct.timezone,
                "channels": client.channels,
            }
        except GuardError as exc:
            out[name] = {"ok": False, "code": exc.code}
            errors.append(Problem(code=exc.code, message=f"{name}: {exc.message}", hint=exc.hint))
    if errors:
        emit(Envelope(ok=False, data=out, errors=errors), json_)
    emit(Envelope.success(out), json_)


@guard_app.command("audit")
def audit_cmd(
    experiment_id: Annotated[str, typer.Argument(help="The designed test to audit.")],
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    dry_run: DryRunOpt = False,
    json_: JsonOpt = False,
) -> None:
    """Audit a test's setup before launch: a pass/warn/fail checklist and the change list
    that fixes the failures. A failed audit blocks the launch."""
    from caliper.guard.audit import audit_experiment

    def go(s):
        _require_workspace(s, workspace)
        actor = _actor_or_operator(s, token, workspace)
        return audit_experiment(s, workspace, actor, experiment_id, dry_run=dry_run)

    out = _guarded(go, json_)
    warnings = [
        Problem(code=f"W_AUDIT_{c['check'].upper()}", message=c["message"])
        for c in out["checks"]
        if c["status"] == "warn"
    ]
    errors = [
        Problem(code=f"E_AUDIT_{c['check'].upper()}", message=c["message"])
        for c in out["checks"]
        if c["status"] == "fail"
    ]
    if errors and out.get("proposal_id"):
        steps = [
            f"A person reviews fix proposal {out['proposal_id']} (`caliper proposals list -w "
            f"{workspace}`); once approved, the company's agent applies its change list, "
            "then audit again."
        ]
    elif errors:
        steps = [
            "Audit with an agent token (--token) to propose the fixes in data.change_list "
            "for a person to approve; then the company's agent applies them and audits again."
        ]
    else:
        steps = [
            f"Propose the launch: `caliper proposals create launch.json -w {workspace} "
            "--token <agent token>` (launch.json is the design's data.launch_proposal).",
        ]
    # a failed check is the audit's answer, not a failure of the command
    emit(Envelope.success(out, warnings=warnings + errors, next_steps=steps), json_)


@guard_app.command("monitor")
def monitor_cmd(
    experiment_id: Annotated[str, typer.Argument(help="The running test to monitor.")],
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    dry_run: DryRunOpt = False,
    json_: JsonOpt = False,
) -> None:
    """Check each reported day of a running test not checked yet: leaks into the holdout
    regions, campaigns without the exclusions, edits during the test, delivery drops.
    With an agent or schedule token, each new problem becomes a fix proposal."""
    from caliper.guard.monitor import monitor_experiment

    def go(s):
        _require_workspace(s, workspace)
        actor = _actor_or_operator(s, token, workspace)
        return monitor_experiment(s, workspace, actor, experiment_id, dry_run=dry_run)

    out = _guarded(go, json_)
    warnings = [Problem(code="W_GUARD", message=w) for w in out.pop("warnings")]
    warnings += [
        Problem(code=f"W_ALERT_{a['kind'].upper()}", message=a["message"])
        for a in out["new_alerts"]
    ]
    steps = [
        f"A person reviews fix proposal {p}: `caliper proposals list -w {workspace}`"
        for p in out["proposals"]
    ]
    emit(Envelope.success(out, warnings=warnings, next_steps=steps), json_)


@guard_app.command("import-lift")
def import_lift_cmd(
    platform: Annotated[
        str, typer.Option(help="The platform whose lift studies to read.")
    ] = "meta",
    snapshot: Annotated[str | None, typer.Option(help="Snapshot the studies calibrate.")] = None,
    objective: Annotated[
        str | None,
        typer.Option(
            help="The study outcome that is the data's KPI, when its name isn't the KPI's "
            "(a person confirms they count the same thing)."
        ),
    ] = None,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    dry_run: DryRunOpt = False,
    json_: JsonOpt = False,
) -> None:
    """Import the platform's finished lift studies as a run that can calibrate the model
    (`caliper fit --calibrate --readout <run>`)."""
    from caliper.guard.lift import import_lift

    def go(s):
        sid = _snapshot(s, snapshot, workspace, json_)
        actor = _actor_or_operator(s, token, workspace)
        return import_lift(s, workspace, actor, platform, sid, objective=objective, dry_run=dry_run)

    out = _guarded(go, json_)
    steps = (
        [f"caliper fit --spec <spec.json> --calibrate --readout {out['run_id']} -w {workspace}"]
        if out["run_id"]
        else []
    )
    emit(Envelope.success(out, next_steps=steps), json_)


def register(app: typer.Typer) -> None:
    app.add_typer(guard_app, name="guard")
