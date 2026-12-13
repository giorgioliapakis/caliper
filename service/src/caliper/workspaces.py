"""Workspaces, users, roles, the safety policy and the budget ledger.

The safety policy (caps) lives in the workspace row, set when the workspace is
created and changed only by an admin. A missing policy blocks every write.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from caliper import audit
from caliper.config import SafetyCaps
from caliper.contracts import Actor, Problem
from caliper.db.models import ChannelBudget, Membership, User, Workspace

ROLES = ("viewer", "analyst", "approver", "admin")


class AccessError(Exception):
    def __init__(self, code: str, message: str, hint: str | None = None):
        self.problems = [Problem(code=code, message=message, hint=hint)]
        super().__init__(message)


def _out_of_scope(actor: Actor, workspace_id: str) -> bool:
    """True if the actor's token was issued for another workspace (D100)."""
    scope = actor._token_workspace
    return scope is not None and scope != workspace_id


def role_of(session: Session, workspace_id: str, actor: Actor) -> str | None:
    """A person's role in the workspace; None for agents, non-members, and tokens issued
    for another workspace."""
    if actor.kind != "user" or _out_of_scope(actor, workspace_id):
        return None
    return session.scalar(
        select(Membership.role).where(
            Membership.workspace_id == workspace_id, Membership.user_id == actor.id
        )
    )


def can_access(session: Session, workspace_id: str, actor: Actor) -> bool:
    """May this actor read the workspace (and, for agents, propose in it)?

    People need a role there. Agents and schedules need a token issued for it: that is
    how an admin grants an agent a workspace (`caliper auth token --for agent:<name> -w`).
    A token issued for another workspace reaches nothing here (D100, D59 superseded)."""
    if _out_of_scope(actor, workspace_id):
        return False
    if actor.kind == "user":
        return role_of(session, workspace_id, actor) is not None
    if actor.kind in ("agent", "schedule"):
        return (
            actor._token_workspace == workspace_id
            and session.get(Workspace, workspace_id) is not None
        )
    return False


def require_access(session: Session, workspace_id: str, actor: Actor) -> None:
    """Raise E_WORKSPACE_NOT_FOUND unless the actor can use the workspace. A workspace
    you can't access looks the same as one that doesn't exist, so tokens can't probe."""
    if not can_access(session, workspace_id, actor):
        raise AccessError(
            "E_WORKSPACE_NOT_FOUND",
            f"No workspace {workspace_id} that this token can use.",
            hint="Check the workspace id, and that your token was issued for it "
            "(`caliper auth whoami`). An admin issues one with "
            f"`caliper auth token --for user:<email> -w {workspace_id}`.",
        )


def require_role(session: Session, workspace_id: str, actor: Actor, roles: set[str]) -> None:
    role = role_of(session, workspace_id, actor)
    if role not in roles:
        if actor.kind != "user":
            raise AccessError(
                "H_HUMAN_REQUIRED",
                f"{actor.kind}s can't do this; a person with the "
                f"{' or '.join(sorted(roles))} role must.",
            )
        raise AccessError(
            "E_FORBIDDEN",
            f"{actor.id} needs the {' or '.join(sorted(roles))} role (has {role or 'none'}).",
        )


def ensure_user(session: Session, email: str, name: str | None = None) -> User:
    user = session.get(User, email)
    if user is None:
        user = User(id=email, email=email, name=name, created_at=datetime.now(UTC))
        session.add(user)
        session.flush()
    return user


def create_workspace(
    session: Session,
    workspace_id: str,
    admin_email: str,
    safety: SafetyCaps,
    name: str | None = None,
) -> tuple[Workspace, bool]:
    """Create a workspace with its first admin and safety policy. Idempotent; returns (ws, created)."""
    ws = session.get(Workspace, workspace_id)
    if ws is not None:
        return ws, False
    ws = Workspace(
        id=workspace_id,
        name=name or workspace_id,
        settings={"safety": safety.model_dump()},
        created_at=datetime.now(UTC),
    )
    session.add(ws)
    session.flush()
    ensure_user(session, admin_email)
    session.add(Membership(workspace_id=workspace_id, user_id=admin_email, role="admin"))
    audit.record(
        session,
        Actor(kind="system", id="bootstrap"),
        "workspace.create",
        target=workspace_id,
        payload={"admin": admin_email, "safety": safety.model_dump()},
        workspace_id=workspace_id,
    )
    session.flush()
    return ws, True


def ensure_workspace(
    session: Session, workspace_id: str, name: str | None = None, safety: SafetyCaps | None = None
) -> Workspace:
    """Test and seed helper: a workspace with a policy, no admin."""
    ws = session.get(Workspace, workspace_id)
    if ws is None:
        ws = Workspace(
            id=workspace_id,
            name=name or workspace_id,
            settings={"safety": (safety or SafetyCaps()).model_dump()},
            created_at=datetime.now(UTC),
        )
        session.add(ws)
        session.flush()
    return ws


def safety_policy(session: Session, workspace_id: str) -> SafetyCaps:
    ws = session.get(Workspace, workspace_id)
    if ws is None:
        raise AccessError("E_WORKSPACE_NOT_FOUND", f"No workspace {workspace_id}")
    raw = (ws.settings or {}).get("safety")
    if not raw:
        raise AccessError(
            "E_NO_SAFETY_POLICY",
            f"Workspace {workspace_id} has no safety policy; writes are blocked.",
            hint="An admin sets one with `caliper workspace caps set`.",
        )
    return SafetyCaps.model_validate(raw)


def set_safety_policy(
    session: Session, workspace_id: str, actor: Actor, safety: SafetyCaps, reason: str
) -> None:
    require_role(session, workspace_id, actor, {"admin"})
    ws = session.get(Workspace, workspace_id, with_for_update=True)
    old = (ws.settings or {}).get("safety")
    ws.settings = {**(ws.settings or {}), "safety": safety.model_dump()}
    audit.record(
        session,
        actor,
        "workspace.safety.set",
        target=workspace_id,
        reason=reason,
        payload={"old": old, "new": safety.model_dump()},
        workspace_id=workspace_id,
    )


def grant(
    session: Session, workspace_id: str, email: str, role: str, actor: Actor | None = None
) -> None:
    """Give a role. `actor` must be an admin of the workspace (None only for tests and seeds)."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if actor is not None:
        require_role(session, workspace_id, actor, {"admin"})
    ensure_user(session, email)
    m = session.scalar(
        select(Membership).where(
            Membership.workspace_id == workspace_id, Membership.user_id == email
        )
    )
    if m is None:
        session.add(Membership(workspace_id=workspace_id, user_id=email, role=role))
    else:
        m.role = role
    if actor is not None:
        audit.record(
            session,
            actor,
            "workspace.grant",
            target=email,
            payload={"role": role},
            workspace_id=workspace_id,
        )
    session.flush()


def set_budget(
    session: Session,
    workspace_id: str,
    channel: str,
    daily_budget: float,
    effective_from: date,
    source: str,
) -> None:
    session.add(
        ChannelBudget(
            workspace_id=workspace_id,
            channel=channel,
            daily_budget=daily_budget,
            effective_from=effective_from,
            source=source,
            created_at=datetime.now(UTC),
        )
    )
    session.flush()
