"""Recorded fits for tests that need a model to cite (D190)."""

from __future__ import annotations


def record_fit(  # noqa: ANN201
    session,  # noqa: ANN001
    ws: str,
    run_id: str | None = None,
    converged: bool = True,
    problems: tuple[str, ...] | list[str] = (),
    same_result_as: str | None = None,
    days_ago: float = 0,
):
    """Record a succeeded fit in `ws` with the given convergence; returns its run id."""
    from caliper.contracts import (
        Actor,
        Diagnostics,
        EngineInfo,
        Estimate,
        RunKind,
        RunResult,
        RunStatus,
    )
    from caliper.manifest import build_manifest, result_hash
    from caliper.runs.store import save_result

    m = build_manifest(
        RunKind.FIT, EngineInfo(name="test", version="1"), Actor(kind="system", id="t")
    )
    from datetime import UTC, datetime, timedelta

    update = {
        "status": RunStatus.SUCCEEDED,
        "same_result_as": same_result_as,
        "created_at": datetime.now(UTC) - timedelta(days=days_ago),
    }
    if run_id:
        update["run_id"] = run_id
    m = m.model_copy(update=update)
    est = [Estimate(channel="meta", metric="roi", estimate=1.5, ci_low=1.1, ci_high=2.0)]
    diag = Diagnostics(
        rhat_max=1.002 if converged else 1.04,
        ess_bulk_min=900 if converged else 104,
        ess_tail_min=900 if converged else 220,
        divergences=0,
        converged=converged,
        problems=list(problems),
    )
    save_result(
        session,
        RunResult(manifest=m, diagnostics=diag, estimates=est, result_hash=result_hash(est)),
        workspace_id=ws,
    )
    session.flush()
    return m.run_id
