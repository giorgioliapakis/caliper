"""Demo workspace for developing and testing the web app.

    uv run caliper db migrate
    uv run python -m caliper.demo_seed            # idempotent: creates what's missing
    uv run python -m caliper.demo_seed --reset    # wipe the demo workspace and start over
    uv run python -m caliper.demo_seed --data data/demo/us_dtc   # and load data (`make demo`)

Writes, into workspace `demo` (override with --workspace):
- the workspace with its safety policy (default caps), an admin
  (`admin@example.com`) and an approver, `owner@example.com`, who signs in to the app;
- two tokens for that workspace, written to `data/demo/<workspace>-tokens.env`
  (git-ignored, mode 600; `--token-file` to write elsewhere) and printed:
  OWNER_TOKEN, the approver's personal token, which they paste on the app's
  sign-in page, and AGENT_TOKEN, the demo agent's, which the app refuses (use it
  for MCP). Tokens that still work are kept;
- `CALIPER_WORKSPACE` in `app/.env.local`, so the app reads this workspace (the app
  holds no token of its own; D100);
- a budget ledger (each channel's daily budget) so proposals are checked
  against recorded budgets, and a `design` run with the revenue at risk of the
  TikTok holdout;
- two succeeded `fit` runs from a fake engine called "demo", with ROI per
  channel and 90% intervals. Every run's `reason` says it is demo data;
- a readiness report computed by `caliper.readiness.assess` on a synthetic
  brand-shaped dataset (Meta and TikTok deliberately move together), saved in
  the workspace settings, used until the workspace has loaded enough data;
- proposals created through `caliper.decisions.create`, so caps apply: one
  approved and one rejected (decided by the approver), then three pending;
- with `--data <dir>`, a `caliper data load` of that contract dataset into the
  workspace, so Data health and readiness read real loaded data (D100, D113).

Nothing here is a real measurement. The numbers are invented to look like a
mid-sized DTC brand so the pages have something believable to show.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from caliper import auth
from caliper.config import SafetyCaps
from caliper.contracts import (
    Actor,
    Diagnostics,
    EngineInfo,
    Estimate,
    RunKind,
    RunResult,
    RunStatus,
)
from caliper.contracts.proposal import DesignInputs, LaunchTest, ProposalIn
from caliper.db import session_scope
from caliper.db.models import (
    ApiToken,
    AuditLog,
    ChannelBudget,
    DataSnapshot,
    Membership,
    Proposal,
    Run,
    RunOutput,
    Workspace,
)
from caliper.engines import MMMDataset
from caliper.manifest import build_manifest, result_hash
from caliper.readiness import assess
from caliper.runs.store import save_result
from caliper.workspaces import create_workspace, grant, set_budget

WORKSPACE = "demo"
WORKSPACE_NAME = "Larder & Co (demo)"
APPROVER = "owner@example.com"
ADMIN = "admin@example.com"
# Daily budgets in the ledger before the seeded proposals.
BUDGETS = {
    "google_search": 1760.0,
    "meta": 2400.0,
    "tiktok": 1400.0,
    "youtube": 900.0,
    "tv": 3000.0,
}
AGENT = Actor(kind="agent", id="budget-scout")
SEED_ACTOR = Actor(kind="system", id="demo-seed")
DEMO_REASON = "Demo data: invented numbers from caliper.demo_seed, not a real model fit."

# channel: (roi, ci_low, ci_high) for the latest fit, then the previous one. Decision-ready
# follows from them by the one rule (caliper.claims, D191): Search and Meta clear break-even.
LATEST = {
    "google_search": (3.1, 2.4, 3.9),
    "meta": (1.9, 1.2, 2.7),
    "tiktok": (1.4, 0.3, 2.8),
    "youtube": (1.1, 0.7, 1.6),
    "tv": (0.8, 0.2, 1.9),
}
PREVIOUS = {
    "google_search": (2.8, 2.0, 3.7),
    "meta": (2.1, 1.3, 3.0),
    "tiktok": (1.3, 0.2, 2.9),
    "youtube": (1.2, 0.7, 1.8),
    "tv": (0.9, 0.2, 2.1),
}


def _run(
    session: Session,
    ws: str,
    kind: RunKind,
    estimates: list[Estimate],
    *,
    params: dict,
    created_at: datetime,
    reason: str,
) -> str:
    manifest = build_manifest(
        kind,
        EngineInfo(name="demo", version="0", implementation="python"),
        SEED_ACTOR,
        params={**params, "demo_seed": True},
        seeds={"demo": 1},
        reason=f"{DEMO_REASON} {reason}",
    )
    manifest.status = RunStatus.SUCCEEDED
    manifest.created_at = created_at
    manifest.finished_at = created_at + timedelta(minutes=3)
    result = RunResult(
        manifest=manifest,
        diagnostics=Diagnostics(
            rhat_max=1.004, ess_bulk_min=1840, ess_tail_min=1530, divergences=0, converged=True
        )
        if kind == RunKind.FIT
        else None,
        estimates=estimates,
        result_hash=result_hash(estimates),
    )
    save_result(session, result, workspace_id=ws)
    session.flush()
    return manifest.run_id


def _fit(
    session: Session,
    ws: str,
    outputs: dict[str, tuple[float, float, float]],
    *,
    data_through: date,
    created_at: datetime,
    reason: str,
    ci_level: float = 0.9,
    kpi: str = "revenue",
    history_days: int = 730,
) -> str:
    estimates = [
        Estimate(channel=ch, metric="roi", estimate=e, ci_low=lo, ci_high=hi, ci_level=ci_level)
        for ch, (e, lo, hi) in outputs.items()
    ]
    run_id = _run(
        session,
        ws,
        RunKind.FIT,
        estimates,
        params={
            "data_from": (data_through - timedelta(days=history_days - 1)).isoformat(),
            "data_through": data_through.isoformat(),
            "kpi": kpi,
        },
        created_at=created_at,
        reason=reason,
    )
    return run_id


def demo_dataset(seed: int = 7) -> MMMDataset:
    """Two years of daily data, 10 regions, five channels. Meta and TikTok share a plan."""
    rng = np.random.default_rng(seed)
    days, n_geos = 730, 10
    channels = ["google_search", "meta", "tiktok", "youtube", "tv"]
    t = np.arange(days)
    season = 1 + 0.25 * np.sin(2 * np.pi * (t - 300) / 365)
    sigma = np.array([0.8, 0.35, 0.35, 0.8, 0.35])  # Search and YouTube budgets move the most
    weekly = rng.lognormal(0, sigma, size=(days // 7 + 1, len(channels))).repeat(7, axis=0)[:days]
    base = weekly * np.array([1900.0, 2400.0, 1400.0, 900.0, 3000.0])
    base[:, 2] = base[:, 1] * 0.58 * rng.lognormal(0, 0.03, size=days)  # TikTok follows Meta
    base[:, 4] = 3000.0 * (
        1 + 0.04 * rng.standard_normal(days)
    )  # TV bought as a flat national plan
    base[:540, 3] = 0.0  # YouTube started six months ago
    geo_noise = rng.lognormal(0, 0.25, size=(n_geos, days, len(channels)))
    geo_noise[:, :, 2] = geo_noise[:, :, 1]
    geo_noise[:, :, 4] = 1.0
    pop = rng.integers(800_000, 6_000_000, size=n_geos).astype(float)
    share = pop / pop.sum()
    spend = share[:, None, None] * base[None, :, :] * geo_noise
    roi = np.array([3.1, 1.9, 1.4, 1.1, 0.8])
    kpi = share[:, None] * 42_000 * season[None, :] * rng.lognormal(0, 0.015, size=(n_geos, days))
    kpi = kpi + (spend * roi).sum(axis=2)
    start = date.today() - timedelta(days=days + 3)
    return MMMDataset(
        dates=[start + timedelta(days=int(i)) for i in t],
        geos=[f"R{i + 1:02d}" for i in range(n_geos)],
        channels=channels,
        kpi=kpi,
        spend=spend,
        population=pop,
    )


def _tiktok_test(effective: date, design: str) -> dict:
    """The TikTok holdout the demo designs and then proposes: one source for both, so the
    design run records exactly the inputs the proposal cites (D101)."""
    return {
        "type": "launch_test",
        "experiment_id": "exp_tiktok_holdout_nov",
        "channel": "tiktok",
        "treatment_geos": ["R03", "R06", "R08", "R10"],
        "start_date": (effective + timedelta(days=7)).isoformat(),
        "end_date": (effective + timedelta(days=49)).isoformat(),
        "treatment_type": "geo_holdout",
        "design_run_id": design,
    }


def _next_monday(today: date) -> date:
    return today + timedelta(days=(7 - today.weekday()) % 7 or 7)


def _proposals(latest: str, previous: str, design: str, effective: date) -> list[dict]:
    """Decided ones first (the approved Search raise is the baseline the pending ones build on).

    Every budget change cites the latest fit: a budget change must cite a converged fit of
    the current model when it's created (D190), and the seed creates them all now, after
    both fits, then backdates them."""
    last_week = effective - timedelta(days=7)
    return [
        {
            "body": {
                "payload": {
                    "type": "budget_change",
                    "effective_from": last_week.isoformat(),
                    "changes": [
                        {"channel": "google_search", "current_daily": 1760, "proposed_daily": 1850},
                    ],
                },
                "expected_impact": {
                    "kpi_delta": 2650,
                    "ci_low": 380,
                    "ci_high": 4900,
                    "ci_level": 0.9,
                    "prob_improvement": 0.93,
                    "downside": 380,
                    "horizon_days": 28,
                },
                "evidence_run_ids": [latest],
                "reason": "Search has headroom: its return holds up at higher spend in every region.",
            },
            "decision": ("approve", "Evidence and caps check out. Revisit after the next fit."),
            "age_days": 6,
        },
        {
            "body": {
                "payload": {
                    "type": "budget_change",
                    "effective_from": last_week.isoformat(),
                    "changes": [{"channel": "tv", "current_daily": 3000, "proposed_daily": 2700}],
                },
                "expected_impact": {
                    "kpi_delta": 900,
                    "ci_low": -2100,
                    "ci_high": 3800,
                    "ci_level": 0.9,
                    "prob_improvement": 0.62,
                    "downside": -2100,
                    "horizon_days": 28,
                },
                "evidence_run_ids": [latest],
                "reason": "TV's return looks low, so cutting 10% should cost little.",
            },
            "decision": (
                "reject",
                "TV's range is too wide to act on. Wait for the brand-lift read.",
            ),
            "age_days": 7,
        },
        {
            "body": {
                "payload": {
                    "type": "budget_change",
                    "effective_from": effective.isoformat(),
                    "changes": [
                        {"channel": "youtube", "current_daily": 900, "proposed_daily": 860},
                    ],
                },
                "expected_impact": {
                    "kpi_delta": 310,
                    "ci_low": -420,
                    "ci_high": 1050,
                    "ci_level": 0.9,
                    "prob_improvement": 0.71,
                    "downside": -420,
                    "horizon_days": 28,
                },
                "evidence_run_ids": [latest],
                "reason": (
                    "YouTube returns about 1.1× with a tight range, under the 1.5× target. "
                    "Trimming $40 a day frees budget with little expected loss."
                ),
            },
            "decision": None,
            "age_days": 0.9,
        },
        {
            "body": {
                "payload": _tiktok_test(effective, design),
                "evidence_run_ids": [design, latest],
                "reason": (
                    "Meta and TikTok always move together, so the model can't split credit between them. "
                    "Pausing TikTok in four regions for six weeks answers it for about 1.8% of revenue at risk."
                ),
            },
            "decision": None,
            "age_days": 0.6,
        },
        {
            "body": {
                "payload": {
                    "type": "budget_change",
                    "effective_from": effective.isoformat(),
                    "changes": [
                        {"channel": "google_search", "current_daily": 1850, "proposed_daily": 1998},
                        {"channel": "meta", "current_daily": 2400, "proposed_daily": 2256},
                    ],
                },
                "expected_impact": {
                    "kpi_delta": 4180,
                    "ci_low": -1250,
                    "ci_high": 9600,
                    "ci_level": 0.9,
                    "prob_improvement": 0.86,
                    "downside": -1250,
                    "horizon_days": 28,
                },
                "evidence_run_ids": [latest],
                "reason": (
                    "Google Search returns about 3.1× (2.4× to 3.9×), and Meta's range sits lower. "
                    "Moving $144 a day from Meta to Search should add revenue over the next four weeks."
                ),
            },
            "decision": None,
            "age_days": 0.2,
        },
    ]


def reset(session: Session, ws: str) -> None:
    run_ids = list(session.scalars(select(Run.id).where(Run.workspace_id == ws)))
    session.execute(delete(Proposal).where(Proposal.workspace_id == ws))
    session.execute(delete(AuditLog).where(AuditLog.workspace_id == ws))
    session.execute(delete(ChannelBudget).where(ChannelBudget.workspace_id == ws))
    if run_ids:
        session.execute(delete(RunOutput).where(RunOutput.run_id.in_(run_ids)))
        session.execute(delete(Run).where(Run.id.in_(run_ids)))
    session.execute(delete(Membership).where(Membership.workspace_id == ws))
    session.execute(delete(ApiToken).where(ApiToken.workspace_id == ws))
    # Snapshots are immutable and content-addressed, so another workspace may have loaded
    # the same one; keep them and forget who froze them first. Which workspace may use a
    # snapshot is decided by its load runs (D100), and this workspace's are gone.
    session.execute(
        update(DataSnapshot).where(DataSnapshot.workspace_id == ws).values(workspace_id=None)
    )
    session.execute(delete(Workspace).where(Workspace.id == ws))
    session.flush()


def _runs(session: Session, ws: str, kind: str) -> list[str]:
    return list(
        session.scalars(
            select(Run.id)
            .where(Run.workspace_id == ws, Run.kind == kind)
            .order_by(Run.created_at.desc())
        )
    )


def seed(session: Session, ws: str = WORKSPACE) -> dict:
    """Create whatever part of the demo workspace is missing. Safe to run repeatedly."""
    from caliper import decisions

    now = datetime.now(UTC)
    today = now.date()
    effective = _next_monday(today)
    workspace, _ = create_workspace(session, ws, ADMIN, SafetyCaps(), name=WORKSPACE_NAME)
    grant(session, ws, APPROVER, "approver")

    fits = _runs(session, ws, "fit")
    if len(fits) < 2:
        previous = _fit(
            session,
            ws,
            PREVIOUS,
            data_through=today - timedelta(days=11),
            created_at=now - timedelta(days=8),
            reason="Weekly refresh.",
        )
        latest = _fit(
            session,
            ws,
            LATEST,
            data_through=today - timedelta(days=4),
            created_at=now - timedelta(days=1),
            reason="Weekly refresh with seven more days of data.",
        )
    else:
        latest, previous = fits[0], fits[1]

    designs = _runs(session, ws, "design")
    design = (
        designs[0]
        if designs
        else _run(
            session,
            ws,
            RunKind.DESIGN,
            [
                Estimate(
                    channel="tiktok",
                    metric="revenue_at_risk_pct",
                    estimate=1.8,
                    ci_low=1.3,
                    ci_high=2.4,
                ),
                Estimate(
                    channel="tiktok", metric="power", estimate=0.82, ci_low=0.74, ci_high=0.88
                ),
            ],
            params={
                "experiment_id": "exp_tiktok_holdout_nov",
                "weeks": 6,
                # What was designed, hashed; the holdout cap trusts only a matching test.
                **DesignInputs.from_launch(
                    LaunchTest.model_validate(_tiktok_test(effective, "self"))
                ).as_params(),
            },
            created_at=now - timedelta(hours=16),
            reason="Geo holdout design for TikTok: four regions, six weeks.",
        )
    )

    if not session.scalar(select(ChannelBudget.id).where(ChannelBudget.workspace_id == ws)):
        for channel, daily in BUDGETS.items():
            set_budget(session, ws, channel, daily, today - timedelta(days=90), source="seed")

    if "readiness" not in (workspace.settings or {}):
        report = assess(demo_dataset())
        workspace.settings = {
            **(workspace.settings or {}),
            "readiness": {
                "computed_at": now.isoformat(),
                "source": "demo",
                "note": "Computed by caliper.readiness on a synthetic dataset, not on loaded data.",
                "report": json.loads(report.model_dump_json()),
            },
        }

    created = 0
    seeded = session.scalar(
        select(Proposal.id).where(
            Proposal.workspace_id == ws, Proposal.created_by == f"{AGENT.kind}:{AGENT.id}"
        )
    )
    if seeded is None:
        approver = Actor(kind="user", id=APPROVER)
        agent = auth.scoped(AGENT, ws)  # as if through a token issued for this workspace
        for spec in _proposals(latest, previous, design, effective):
            out = decisions.create(session, ws, agent, ProposalIn.model_validate(spec["body"]))
            assert out is not None
            created += 1
            created_at = now - timedelta(days=spec["age_days"])
            decided_at = None
            if spec["decision"]:
                verb, note = spec["decision"]
                if verb == "approve":
                    decisions.approve(session, out.id, approver, note)
                else:
                    decisions.reject(session, out.id, approver, note)
                decided_at = created_at + timedelta(hours=5)
            session.flush()
            # Backdate so the queue and activity feed read like a real week.
            session.execute(
                update(Proposal)
                .where(Proposal.id == out.id)
                .values(
                    created_at=created_at,
                    expires_at=created_at + decisions.DEFAULT_TTL,
                    **({"decided_at": decided_at} if decided_at else {}),
                )
            )
            session.execute(
                update(AuditLog)
                .where(AuditLog.target == out.id, AuditLog.action == "proposal.create")
                .values(ts=created_at)
            )
            if decided_at:
                session.execute(
                    update(AuditLog)
                    .where(AuditLog.target == out.id, AuditLog.action != "proposal.create")
                    .values(ts=decided_at)
                )
    return {
        "workspace": ws,
        "latest_fit": latest,
        "previous_fit": previous,
        "design_run": design,
        "proposals_created": created,
    }


TOKEN_KEYS = {"OWNER_TOKEN": Actor(kind="user", id=APPROVER), "AGENT_TOKEN": AGENT}


def _read_env(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep:
            out[key.strip()] = value.strip()
    return out


def ensure_tokens(session: Session, token_file: Path, ws: str) -> dict[str, str]:
    """Keep working tokens for the approver and the demo agent in `token_file`, issuing
    any that are missing, revoked or for another workspace. Returns {key: token}."""
    have = _read_env(token_file)
    tokens = {}
    for key, actor in TOKEN_KEYS.items():
        token = have.get(key)
        who = auth.resolve(session, token) if token else None
        if (
            who is None
            or (who.kind, who.id) != (actor.kind, actor.id)
            or auth.token_workspace(who) != ws
        ):
            token = auth.issue(session, actor, created_by="system:demo-seed", workspace_id=ws)
        tokens[key] = token
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text("".join(f"{k}={v}\n" for k, v in tokens.items()))
    os.chmod(token_file, 0o600)
    return tokens


def write_app_env(env_file: Path, ws: str) -> None:
    """Point the app at the workspace. The app holds no token: people sign in with their
    own, so a token left here by an older seed is removed."""
    stale = {"CALIPER_API_TOKEN", "CALIPER_DEV_USER", "CALIPER_WORKSPACE"}
    text = env_file.read_text() if env_file.is_file() else ""
    lines = [ln for ln in text.splitlines() if ln.split("=", 1)[0] not in stale]
    lines.append(f"CALIPER_WORKSPACE={ws}")
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text("\n".join(lines) + "\n")
    os.chmod(env_file, 0o600)


def load_data(session: Session, ws: str, source: Path) -> dict:
    """Load a contract dataset into the workspace, as `caliper data load -w <ws>` does."""
    from caliper.data import load

    report, result = load(
        session, source, workspace_id=ws, actor=Actor(kind="system", id="demo_seed")
    )
    if result is None:
        raise SystemExit(
            f"{source} doesn't pass `caliper data validate`: "
            + "; ".join(f"{f.code}: {f.message}" for f in report.errors)
        )
    return {
        "snapshot_id": result["snapshot_id"],
        "run_id": result["run_id"],
        "warnings": sorted({f.code for f in report.warnings}),
    }


def main(argv: list[str] | None = None) -> None:
    from caliper.manifest import repo_root

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", default=WORKSPACE)
    parser.add_argument("--reset", action="store_true", help="Delete the workspace first.")
    parser.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help="Where to keep the owner's and the agent's tokens "
        "(default: data/demo/<workspace>-tokens.env).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="The app's env file to point at this workspace (default: app/.env.local).",
    )
    parser.add_argument("--no-token", action="store_true", help="Don't issue or write tokens.")
    parser.add_argument(
        "--empty",
        action="store_true",
        help="Only the workspace, its policy and people: no runs or proposals (empty states).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="A data-contract dataset to load into the workspace (`make demo` writes one).",
    )
    args = parser.parse_args(argv)
    root = repo_root() or Path.cwd()
    env_file = args.env_file or root / "app" / ".env.local"
    token_file = args.token_file or root / "data" / "demo" / f"{args.workspace}-tokens.env"
    with session_scope() as s:
        if args.reset:
            reset(s, args.workspace)
        if args.empty:
            name = "Empty workspace" if args.data is None else "Loaded data only"
            create_workspace(s, args.workspace, ADMIN, SafetyCaps(), name=name)
            grant(s, args.workspace, APPROVER, "approver")
            out = {"workspace": args.workspace, "empty": True}
        else:
            out = seed(s, args.workspace)
        if args.data is not None:
            out["data_load"] = load_data(s, args.workspace, args.data)
        if not args.no_token:
            tokens = ensure_tokens(s, token_file, args.workspace)
            write_app_env(env_file, args.workspace)
            out |= {
                "env_file": str(env_file),
                "token_file": str(token_file),
                "sign_in": {
                    "email": APPROVER,
                    "token": tokens["OWNER_TOKEN"],
                    "how": "Open the app and paste this token on the sign-in page. "
                    "It is also in the token file.",
                },
            }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
