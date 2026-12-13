"""HTTP API. Same envelope as the CLI.

Identity comes only from `Authorization: Bearer <token>` (caliper.auth). OIDC
replaces this in M6. Every route except `/api/health` (liveness) needs a valid
token. The schema routes FastAPI adds (`/openapi.json`, `/docs`, `/redoc`) are open
too: they describe the routes, never data. Every workspace's data needs access to
that workspace: a person with a role there, or an agent whose token was issued for
it. A workspace, run or proposal the token can't use answers 404, the same as one
that doesn't exist (D100; D59's open reads are superseded). Writes go through the
decisions module, which also enforces roles and caps.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from typing import Annotated

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from caliper import __version__, decisions, queries
from caliper.auth import resolve, whoami
from caliper.contracts import Actor, Envelope, Problem
from caliper.contracts.envelope import validation_problems
from caliper.contracts.proposal import ProposalIn
from caliper.db import get_engine
from caliper.decisions import DecisionError
from caliper.workspaces import AccessError, can_access, require_access

app = FastAPI(title="Caliper", version=__version__)
_engine = None


def session() -> Iterator[Session]:
    global _engine
    _engine = _engine or get_engine()
    with Session(_engine) as s:
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise


def actor(
    s: Annotated[Session, Depends(session)], authorization: Annotated[str | None, Header()] = None
) -> Actor:
    token = authorization.removeprefix("Bearer ").strip() if authorization else None
    who = resolve(s, token)
    if who is None:
        raise AccessError("E_UNAUTHENTICATED", "A valid bearer token is required.")
    return who


SessionDep = Annotated[Session, Depends(session)]
ActorDep = Annotated[Actor, Depends(actor)]


def member(ws: str, s: SessionDep, who: ActorDep) -> str:
    """The `{ws}` path parameter, once the caller is known to have access to it."""
    require_access(s, ws, who)
    return ws


WsDep = Annotated[str, Depends(member)]
STATUS = {0: 200, 1: 400, 2: 403}
ERROR_STATUS = {
    "E_UNAUTHENTICATED": 401,
    "E_FORBIDDEN": 403,
    "E_SELF_APPROVAL": 403,
    "E_PROPOSAL_NOT_FOUND": 404,
    "E_WORKSPACE_NOT_FOUND": 404,
    "E_RUN_NOT_FOUND": 404,
    "E_EXPERIMENT_NOT_FOUND": 404,
    "E_PROPOSAL_STATE": 409,
}


def respond(env: Envelope) -> JSONResponse:
    status = STATUS[int(env.exit_code)]
    if env.errors and env.errors[0].code in ERROR_STATUS:
        status = ERROR_STATUS[env.errors[0].code]
    return JSONResponse(env.model_dump(mode="json"), status_code=status)


@app.exception_handler(DecisionError)
@app.exception_handler(AccessError)
async def _domain_error(_, exc: DecisionError | AccessError) -> JSONResponse:
    return respond(Envelope(ok=False, errors=exc.problems))


#: The JSON Schema each request body follows, for validation hints (D166).
BODY_SCHEMAS = {"proposals": ("E_BAD_PROPOSAL", "proposal", "proposal_in")}


@app.exception_handler(RequestValidationError)
async def _invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Every validation error in the envelope, each with its field path and a hint, instead
    of FastAPI's bare 422 detail list (D166)."""
    code, what, schema = BODY_SCHEMAS.get(
        request.url.path.rstrip("/").rsplit("/", 1)[-1], ("E_BAD_REQUEST", "request", None)
    )
    env = Envelope(ok=False, errors=validation_problems(exc, code, what, schema))
    return JSONResponse(env.model_dump(mode="json"), status_code=422)


@app.get("/api/health")
def health() -> JSONResponse:
    return respond(Envelope.success({"version": __version__}))


@app.get("/api/workspaces/{ws}/channels/roi")
def channel_roi(ws: WsDep, s: SessionDep, channel: str | None = None) -> JSONResponse:
    answers = queries.channel_roi(s, ws, channel)
    if not answers:
        return respond(
            Envelope.success(
                [],
                warnings=[Problem(code="W_NO_FIT", message="No model has been fitted yet.")],
                next_steps=["caliper fit --engine meridian ..."],
            )
        )
    return respond(Envelope.success([a.model_dump(mode="json") for a in answers]))


@app.get("/api/workspaces/{ws}/channels/roi/changes")
def roi_changes(ws: WsDep, s: SessionDep) -> JSONResponse:
    """Each channel's ROI answer in the latest fit and the newest comparable earlier fit."""
    out = queries.roi_changes(s, ws)
    warnings, next_steps = queries.roi_changes_guidance(out)
    return respond(
        Envelope.success(out.model_dump(mode="json"), warnings=warnings, next_steps=next_steps)
    )


@app.get("/api/workspaces/{ws}/trust")
def trust_report(ws: WsDep, s: SessionDep, run_id: str | None = None) -> JSONResponse:
    """The newest stored trust report (D510) on `run_id` (a fit, or a report), else on the
    latest fit. Reads only."""
    from caliper.trust.service import TrustError, get_report

    rid = run_id
    if rid is None:
        fit = queries.latest_fit(s, ws)
        if fit is None:
            return respond(
                Envelope.success(
                    None,
                    warnings=[Problem(code="W_NO_FIT", message="No model has been fitted yet.")],
                )
            )
        rid = fit.id
    try:
        rep = get_report(s, ws, rid)
    except TrustError as exc:
        if exc.code == "E_TRUST_NO_REPORT":
            return respond(
                Envelope.success(
                    None,
                    warnings=[Problem(code="W_TRUST_NO_REPORT", message=str(exc), hint=exc.hint)],
                    next_steps=[f"caliper trust run {rid}"],
                )
            )
        return respond(Envelope.failure(exc.code, str(exc), hint=exc.hint))
    return respond(Envelope.success(rep))


@app.get("/api/workspaces/{ws}/data-health")
def data_health(ws: WsDep, s: SessionDep) -> JSONResponse:
    return respond(Envelope.success(queries.data_health(s, ws)))


@app.get("/api/workspaces/{ws}/experiments")
def experiments(ws: WsDep, s: SessionDep) -> JSONResponse:
    """The workspace's geo tests, newest first, with their status."""
    from caliper.experiments.store import list_experiments

    return respond(Envelope.success(list_experiments(s, ws)))


@app.get("/api/workspaces/{ws}/experiments/{experiment_id}")
def experiment(ws: WsDep, s: SessionDep, experiment_id: str) -> JSONResponse:
    """One geo test: design and change list, audit, monitoring, alerts, readout."""
    from caliper.experiments.design import DesignError
    from caliper.experiments.store import experiment_status

    try:
        return respond(Envelope.success(experiment_status(s, ws, experiment_id)))
    except DesignError as exc:
        return respond(Envelope.failure(exc.code, exc.message, hint=exc.hint))


@app.get("/api/whoami")
@app.get("/v1/whoami")
def whoami_route(s: SessionDep, who: ActorDep) -> JSONResponse:
    """The token's actor and its role in each workspace. 401 without a valid token."""
    return respond(Envelope.success(whoami(s, who).model_dump(mode="json")))


@app.get("/api/workspaces/{ws}/readiness")
def readiness(ws: WsDep, s: SessionDep, kpi: str = "revenue") -> JSONResponse:
    report = queries.readiness(s, ws, kpi)
    if report is None:
        return respond(
            Envelope.success(
                None,
                warnings=[Problem(code="W_NO_DATA", message="No data is loaded yet.")],
                next_steps=["Load data (see the first-load skill), then run `caliper readiness`."],
            )
        )
    warnings = []
    if report.get("source") != "live":
        warnings.append(
            Problem(
                code="W_READINESS_SAVED",
                message="Showing a saved readiness report, not one computed from loaded data.",
            )
        )
    return respond(Envelope.success(report, warnings=warnings))


@app.get("/api/workspaces/{ws}/runs")
def list_runs(ws: WsDep, s: SessionDep, kind: str | None = None, limit: int = 10) -> JSONResponse:
    return respond(Envelope.success(queries.runs(s, ws, kind, min(limit, 100))))


@app.get("/api/workspaces/{ws}/activity")
def activity(ws: WsDep, s: SessionDep, limit: int = 20) -> JSONResponse:
    return respond(Envelope.success(queries.activity(s, ws, min(limit, 100))))


@app.get("/api/workspaces/{ws}/settings")
def settings(ws: WsDep, s: SessionDep) -> JSONResponse:
    """Workspace, members and the safety policy. Read-only: only an admin changes the
    policy (`caliper workspace caps --set`), and every change is audited."""
    from sqlalchemy import select

    from caliper.config import load_config
    from caliper.db.models import Membership, Workspace

    row = s.get(Workspace, ws)
    members = s.execute(
        select(Membership.user_id, Membership.role)
        .where(Membership.workspace_id == ws)
        .order_by(Membership.user_id)
    ).all()
    return respond(
        Envelope.success(
            {
                "workspace": {"id": row.id, "name": row.name},
                # dates people read are in the brand's zone: its data's, else caliper.toml's
                "brand": {
                    **load_config().brand.model_dump(),
                    "reporting_timezone": queries.brand_timezone(s, ws),
                },
                "members": [{"email": m.user_id, "role": m.role} for m in members],
                # None means no policy: every write is blocked until an admin sets one.
                "caps": (row.settings or {}).get("safety"),
            }
        )
    )


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str, s: SessionDep, who: ActorDep) -> JSONResponse:
    from caliper.db.models import Run

    row = s.get(Run, run_id)
    run = (
        queries.run_detail(s, run_id)
        if row is not None and row.workspace_id and can_access(s, row.workspace_id, who)
        else None
    )
    if run is None:
        return respond(Envelope.failure("E_RUN_NOT_FOUND", f"No run {run_id}."))
    return respond(Envelope.success(run))


@app.get("/api/workspaces/{ws}/budgets")
def budgets(ws: WsDep, s: SessionDep, on: date | None = None) -> JSONResponse:
    """Each channel's daily budget on `on` (default: today in the brand's timezone), as the
    caps read it: the ledger plus approved changes not yet applied (`caliper budgets list`)."""
    from caliper import clock
    from caliper.decisions.caps import budgets_on

    day = on or clock.today(queries.brand_timezone(s, ws))
    return respond(Envelope.success(budgets_on(s, ws, day)))


@app.get("/api/workspaces/{ws}/proposals")
def list_proposals(ws: WsDep, s: SessionDep, status: str | None = None) -> JSONResponse:
    return respond(
        Envelope.success(
            [p.model_dump(mode="json") for p in decisions.list_proposals(s, ws, status)]
        )
    )


@app.post("/api/workspaces/{ws}/proposals")
def create_proposal(
    ws: WsDep, body: ProposalIn, s: SessionDep, who: ActorDep, dry_run: bool = False
) -> JSONResponse:
    out = decisions.create(s, ws, who, body, dry_run=dry_run)
    return respond(
        Envelope.success(
            out.model_dump(mode="json") if out else decisions.dry_run_result(s, ws, body)
        )
    )


@app.get("/api/proposals/{pid}")
def get_proposal(pid: str, s: SessionDep, who: ActorDep) -> JSONResponse:
    """One proposal; 404 if it's in a workspace the token can't use."""
    return respond(Envelope.success(decisions.get_proposal(s, pid, who).model_dump(mode="json")))


@app.post("/api/proposals/{pid}/approve")
def approve(pid: str, s: SessionDep, who: ActorDep, note: str | None = None) -> JSONResponse:
    return respond(Envelope.success(decisions.approve(s, pid, who, note).model_dump(mode="json")))


@app.post("/api/proposals/{pid}/reject")
def reject(pid: str, s: SessionDep, who: ActorDep, note: str | None = None) -> JSONResponse:
    return respond(Envelope.success(decisions.reject(s, pid, who, note).model_dump(mode="json")))
