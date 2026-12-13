"""Append-only audit trail. Every agent and human action lands here."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from caliper.contracts import Actor
from caliper.db.models import AuditLog


def record(
    session: Session,
    actor: Actor,
    action: str,
    *,
    target: str | None = None,
    reason: str | None = None,
    run_ids: list[str] | None = None,
    payload: dict[str, Any] | None = None,
    workspace_id: str | None = None,
) -> None:
    session.add(
        AuditLog(
            workspace_id=workspace_id,
            actor_kind=actor.kind,
            actor_id=actor.id,
            action=action,
            target=target,
            reason=reason,
            run_ids=run_ids or [],
            payload=payload or {},
        )
    )
