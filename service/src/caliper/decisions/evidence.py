"""The evidence a proposal cites, and the rule budget changes must meet (D190).

A budget change moves money on the strength of a model, so it must cite a fit that
the sampler can vouch for: a succeeded fit in the proposal's workspace whose
diagnostics say `converged: true`, and which is the workspace's current model
(the latest fit, or a refit with the same result). Every cited fit must meet it,
so a converged fit can't carry an unconverged one along. The rule is checked when
a proposal is created (dry runs included) and again before auto-approval; the
approver sees each cited run's status on the approval card.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from caliper.contracts import Problem
from caliper.contracts.proposal import BudgetChange, EvidenceRun, Payload
from caliper.db.models import Run

#: How many failing diagnostics a hint names.
HINT_PROBLEMS = 4


def _failing(diagnostics: dict | None) -> list[str]:
    """Why a fit isn't converged: its recorded problems, or what the summary fields say."""
    d = diagnostics or {}
    if d.get("problems"):
        return list(d["problems"])
    out = []
    if d.get("rhat_max") is None:
        out.append("R-hat wasn't computed")
    elif d["rhat_max"] >= 1.01:
        out.append(f"R-hat {d['rhat_max']:.3f} >= 1.01")
    for key, label in (("ess_bulk_min", "bulk ESS"), ("ess_tail_min", "tail ESS")):
        v = d.get(key)
        if v is None:
            out.append(f"{label} wasn't computed")
        elif v < 400:
            out.append(f"{label} {v:.0f} < 400")
    if d.get("divergences"):
        out.append(f"{d['divergences']} divergent transitions")
    return out or ["no diagnostics were recorded"]


def evidence_status(session: Session, workspace_id: str, run_ids: list[str]) -> list[EvidenceRun]:
    """Each cited run as the approver should see it. A run in another workspace is
    reported as not found, the same as one that doesn't exist (D100)."""
    from caliper.queries import latest_fit

    current = latest_fit(session, workspace_id)
    out = []
    for rid in run_ids or []:
        run = session.get(Run, rid)
        if run is None or run.workspace_id != workspace_id:
            out.append(EvidenceRun(run_id=rid, found=False))
            continue
        if run.kind != "fit":
            out.append(
                EvidenceRun(
                    run_id=rid, found=True, kind=run.kind, status=run.status, engine=run.engine
                )
            )
            continue
        diag = run.diagnostics or {}
        converged = run.status == "succeeded" and diag.get("converged") is True
        same = (run.manifest or {}).get("same_result_as")
        out.append(
            EvidenceRun(
                run_id=rid,
                found=True,
                kind=run.kind,
                status=run.status,
                engine=run.engine,
                converged=converged,
                problems=[]
                if converged
                else (
                    _failing(diag)
                    if run.status == "succeeded"
                    else [f"the fit is {run.status}, not succeeded"]
                ),
                current_model=current is not None and current.id in (run.id, same),
            )
        )
    return out


def evidence_problems(
    session: Session, workspace_id: str, payload: Payload, run_ids: list[str]
) -> list[Problem]:
    """What's wrong with a proposal's evidence. Empty means it may go ahead.

    Only budget changes are gated here; a geo test's evidence is its design run,
    which the caps check (D101)."""
    if not isinstance(payload, BudgetChange):
        return []
    status = evidence_status(session, workspace_id, run_ids)
    fits = [e for e in status if e.kind == "fit"]
    if not fits:
        return [
            Problem(
                code="E_NO_FIT_EVIDENCE",
                message="A budget change must cite the model fit it rests on; this one cites "
                + ("no runs." if not run_ids else "no fit in this workspace."),
                hint="Put the converged fit's run id in evidence_run_ids "
                "(`caliper runs show <run_id> --estimates` says whether it converged).",
            )
        ]
    problems = []
    for e in fits:
        if not e.converged:
            named = "; ".join(e.problems[:HINT_PROBLEMS])
            more = len(e.problems) - HINT_PROBLEMS
            problems.append(
                Problem(
                    code="E_EVIDENCE_NOT_CONVERGED",
                    message=f"Fit {e.run_id} didn't converge, so it can't support a budget change.",
                    hint=f"Failing diagnostics: {named}"
                    + (f" (and {more} more)" if more > 0 else "")
                    + f". See `caliper runs show {e.run_id} --json` (data.diagnostics.problems), "
                    "fit again with more draws (first-fit skill) and cite the converged run.",
                )
            )
        elif not e.current_model:
            problems.append(
                Problem(
                    code="E_EVIDENCE_SUPERSEDED",
                    message=f"Fit {e.run_id} isn't the workspace's current model; a newer fit "
                    "replaced it.",
                    hint="Rebuild the proposal from the latest fit (`caliper runs list`, or the "
                    "Overview's model stamp) and cite that run.",
                )
            )
    return problems


__all__ = ["evidence_problems", "evidence_status"]
