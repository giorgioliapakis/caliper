"""`caliper design`, `caliper readout` and `caliper experiments` (brief 6.4, D400-D407).

Registered on the main app by `register(app)`. Each command returns the standard
envelope. Writes (`design`, `readout`, `experiments end`) take --dry-run: computed and
shown, nothing recorded.
"""

from __future__ import annotations

from datetime import date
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

experiments_app = typer.Typer(
    no_args_is_help=True, help="Geo tests: list, show, and end once they have run."
)


def _design_error(fn, json_: bool):
    """`_txn`, with a test that can't be designed or moved on as the envelope. The error
    leaves the transaction first, so it is rolled back."""
    from caliper.experiments.design import DesignError

    try:
        return _txn(fn, json_)
    except DesignError as exc:
        emit(Envelope.failure(exc.code, exc.message, hint=exc.hint), json_)


def _geos(x: str | None) -> tuple[str, ...]:
    return tuple(sorted({g.strip() for g in (x or "").split(",") if g.strip()}))


def design_cmd(
    channel: Annotated[str, typer.Option(help="The channel to test, as the data names it.")],
    start: Annotated[str, typer.Option(help="First day of the test, YYYY-MM-DD.")],
    end: Annotated[str, typer.Option(help="Last day of the test (inclusive), YYYY-MM-DD.")],
    treatment: Annotated[
        str,
        typer.Option(
            "--treatment",
            help="geo_holdout (spend off in the test regions), geo_scale_down or geo_scale_up.",
        ),
    ] = "geo_holdout",
    scale: Annotated[
        float | None,
        typer.Option(help="Scale tests: spend in the test regions x this (default 0.5 / 1.5)."),
    ] = None,
    max_share: Annotated[
        float, typer.Option(help="Most of the KPI the test regions may hold (0-0.5).")
    ] = 0.3,
    post_days: Annotated[
        int, typer.Option(help="Days after the test the readout waits for carryover.")
    ] = 14,
    alpha: Annotated[float, typer.Option(help="1 - the interval's level.")] = 0.1,
    power: Annotated[float, typer.Option(help="The power the MDE is computed at.")] = 0.8,
    one_sided: Annotated[
        bool, typer.Option("--one-sided", help="Test only for the expected direction.")
    ] = False,
    exclude_geos: Annotated[
        str | None, typer.Option(help="Regions to leave out of the test, comma-separated.")
    ] = None,
    control_geos: Annotated[
        str | None, typer.Option(help="Regions that must stay in control, comma-separated.")
    ] = None,
    candidates: Annotated[int, typer.Option(help="Candidate region sets to score.")] = 100_000,
    min_r2: Annotated[
        float, typer.Option(help="Least out-of-sample R² of the pre-test fit a design needs.")
    ] = 0.8,
    roi_bound: Annotated[
        float | None,
        typer.Option(
            help="Revenue per unit of spend the risk is computed at. Default: the latest "
            "fit's interval bound, else 3. It can only raise the risk."
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Seed of the candidate search.")] = 42,
    experiment_id: Annotated[
        str | None, typer.Option(help="Experiment id (default: from channel, dates, treatment).")
    ] = None,
    snapshot: Annotated[
        str | None, typer.Option(help="Snapshot to design on (default: the newest load).")
    ] = None,
    reason: Annotated[str | None, typer.Option(help="Why this design was made.")] = None,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    dry_run: DryRunOpt = False,
    json_: JsonOpt = False,
) -> None:
    """Design a geo test on the loaded data: which regions, its power and the revenue it
    puts at risk, and the launch change list. Recorded as a replayable design run.

    Caliper changes no ad account: the company's agent proposes the launch
    (data.launch_proposal) and, once a person approves it, applies the change list."""
    from caliper.experiments.design import DesignOptions
    from caliper.experiments.store import (
        design_summary,
        launch_proposal,
        preview_design,
        record_design,
    )

    try:
        opt = DesignOptions(
            channel=channel,
            start_date=date.fromisoformat(start),
            end_date=date.fromisoformat(end),
            treatment_type=treatment,  # type: ignore[arg-type]
            scale=scale,
            max_share=max_share,
            post_period_days=post_days,
            alpha=alpha,
            power=power,
            test_type="one_sided" if one_sided else "two_sided",
            n_candidates=candidates,
            min_r2=min_r2,
            roi_bound=roi_bound,
            excluded_geos=_geos(exclude_geos),
            included_control_geos=_geos(control_geos),
            seed=seed,
            experiment_id=experiment_id,
        )
    except ValueError as exc:
        emit(Envelope.failure("E_DESIGN_OPTION", f"Invalid option: {exc}."), json_)

    def go(s):
        sid = _snapshot(s, snapshot, workspace, json_)
        actor = _actor_or_operator(s, token, workspace)
        if dry_run:
            td, _ = preview_design(s, workspace, sid, opt)
            return None, td
        return record_design(s, workspace, actor, sid, opt, reason=reason)

    run_id, td = _design_error(go, json_)
    data = {"run_id": run_id, "dry_run": dry_run, **design_summary(td)}
    steps = []
    if run_id is not None:
        data["launch_proposal"] = launch_proposal(td, run_id)
        steps = [
            f"caliper experiments show {td.experiment_id} -w {workspace}",
            f"Before launch: `caliper guard audit {td.experiment_id} -w {workspace}` checks the "
            "ad account's setup (read-only) and gives the fixes.",
            "To launch: save data.launch_proposal as launch.json, then "
            f"`caliper proposals create launch.json -w {workspace} --token <agent token>`; "
            "a person approves it and `caliper proposals apply` issues the change list.",
            f"caliper replay {run_id}",
        ]
    else:
        steps = ["Run again without --dry-run to record the design."]
    warnings = [Problem(code=f"W_DESIGN_{f.code.upper()}", message=f.message) for f in td.flags] + [
        Problem(code="W_DESIGN", message=w) for w in td.warnings
    ]
    emit(Envelope.success(data, warnings=warnings, next_steps=steps), json_)


def readout_cmd(
    experiment_id: Annotated[str, typer.Argument(help="The experiment to read out.")],
    snapshot: Annotated[
        str | None,
        typer.Option(help="Snapshot that covers the test (default: the newest load)."),
    ] = None,
    no_post: Annotated[
        bool,
        typer.Option("--no-post", help="Read the test days only, without the post-period."),
    ] = False,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    dry_run: DryRunOpt = False,
    json_: JsonOpt = False,
) -> None:
    """Measure a finished test with every geo method (ratio, TBR, classic TBR, trimmed
    match) and their own intervals. The answer is the first with an interval of ratio,
    TBR, classic TBR, trimmed match (D277). Recorded as a replayable readout run; its ROI
    can calibrate the model (`caliper fit --calibrate --readout <run>`)."""
    from caliper.experiments.store import preview_readout, readout_summary, record_readout

    def go(s):
        sid = _snapshot(s, snapshot, workspace, json_)
        actor = _actor_or_operator(s, token, workspace)
        if dry_run:
            tr, _ = preview_readout(s, workspace, experiment_id, sid, not no_post)
            return None, tr
        return record_readout(s, workspace, actor, experiment_id, sid, not no_post)

    run_id, tr = _design_error(go, json_)
    data = {"run_id": run_id, "dry_run": dry_run, **readout_summary(tr)}
    warnings = [Problem(code="W_READOUT", message=w) for w in tr.warnings]
    steps = []
    if run_id is not None:
        if tr.experiment_row is not None:
            # the scope is the brand's call (skill analyse-test): window is the validated
            # reading (D639, D640), test Meridian's
            steps += [
                f"caliper fit --spec <spec.json> --calibrate --calibrate-scope {sc} "
                f"--readout {run_id} -w {workspace}"
                for sc in ("window", "test")
            ]
        steps.append(f"caliper replay {run_id}")
    scale = any(w.startswith("A scale test's ROI") for w in tr.warnings)
    if tr.experiment_row is None and not scale:
        warnings.append(
            Problem(
                code="W_READOUT_NO_INTERVAL",
                message="This readout has no two-sided ROI interval, so it can't calibrate "
                "the model.",
            )
        )
    emit(Envelope.success(data, warnings=warnings, next_steps=steps), json_)


@experiments_app.command("list")
def experiments_list(workspace: WsOpt = "default", json_: JsonOpt = False) -> None:
    """The workspace's geo tests, newest first."""
    from caliper.experiments.store import list_experiments

    def go(s):
        _require_workspace(s, workspace)
        return list_experiments(s, workspace)

    emit(Envelope.success(_txn(go, json_)), json_)


@experiments_app.command("show")
def experiments_show(
    experiment_id: str, workspace: WsOpt = "default", json_: JsonOpt = False
) -> None:
    """One test: its design and change list, status, setup audit, daily monitoring,
    alerts, and readout."""
    from caliper.experiments.store import experiment_status

    def go(s):
        _require_workspace(s, workspace)
        return experiment_status(s, workspace, experiment_id)

    emit(Envelope.success(_design_error(go, json_)), json_)


@experiments_app.command("end")
def experiments_end(
    experiment_id: str,
    workspace: WsOpt = "default",
    token: TokenOpt = None,
    dry_run: DryRunOpt = False,
    json_: JsonOpt = False,
) -> None:
    """End a test that has reached its last day: the reversal change list, the
    post-period, and when the readout is due. (Stopping early is a stop_test proposal.)"""
    from caliper.experiments.lifecycle import end_experiment

    def go(s):
        _require_workspace(s, workspace)
        actor = _actor_or_operator(s, token, workspace)
        return end_experiment(s, workspace, actor, experiment_id, dry_run=dry_run)

    out = _design_error(go, json_)
    emit(
        Envelope.success(
            {"dry_run": dry_run, **out},
            next_steps=[
                "The company's agent applies data.change_list (the reversal).",
                f"On or after {out['readout_due']}: load data that covers the post-period, "
                f"then `caliper readout {experiment_id} -w {workspace}`.",
            ],
        ),
        json_,
    )


def register(app: typer.Typer) -> None:
    app.command("design")(design_cmd)
    app.command("readout")(readout_cmd)
    app.add_typer(experiments_app, name="experiments")
