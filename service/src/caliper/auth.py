"""Bearer-token identity (until OIDC in M6).

Tokens are random, shown once, and stored as SHA-256 hashes. The token alone
decides the actor. Approver tokens belong to people and must never be given to
agents; agents get agent tokens, which can read and propose but never approve.

A token works in the one workspace it was issued for (D100): `resolve` marks the
actor with it, and every access check (`caliper.workspaces.can_access`, `role_of`)
reads that mark. So an admin of workspace A who issues a token for a person who
is also in workspace B gets a token that does nothing in B, and an agent reads
only the workspace an admin issued its token for. Issuing is audited; the
secret never is.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from caliper import audit
from caliper.contracts import Actor
from caliper.db.models import ApiToken, Membership, Workspace

PREFIX = "crf_"
AGENT_ROLE = "agent"


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def scoped(actor: Actor, workspace_id: str | None) -> Actor:
    """`actor` acting through a token issued for `workspace_id` (None: unscoped)."""
    out = actor.model_copy()
    out._token_workspace = workspace_id
    return out


def token_workspace(actor: Actor) -> str | None:
    """The workspace the actor's token was issued for; None if unscoped (legacy, in-process)."""
    return actor._token_workspace


def _issuer(created_by: str) -> Actor:
    kind, _, ident = created_by.partition(":")
    if kind in ("user", "agent", "schedule", "system") and ident:
        return Actor(kind=kind, id=ident)  # type: ignore[arg-type]
    return Actor(kind="system", id=created_by)


def issue(session: Session, actor: Actor, created_by: str, workspace_id: str | None = None) -> str:
    """Create a token for `actor` that works in `workspace_id`. Returns the plaintext once.

    `workspace_id=None` makes an unscoped token, kept for tests and older callers: a
    person's works wherever they have a role, an agent's nowhere."""
    if actor.kind not in ("user", "agent", "schedule"):
        raise ValueError("tokens are for users, agents and schedules")
    token = PREFIX + secrets.token_urlsafe(32)
    row = ApiToken(
        id=f"tok_{uuid.uuid4().hex[:10]}",
        token_hash=_hash(token),
        actor_kind=actor.kind,
        actor_id=actor.id,
        workspace_id=workspace_id,
        created_by=created_by,
        created_at=datetime.now(UTC),
    )
    session.add(row)
    audit.record(
        session,
        _issuer(created_by),
        "auth.token.issue",
        target=f"{actor.kind}:{actor.id}",
        payload={"token_id": row.id, "workspace_id": workspace_id},
        workspace_id=workspace_id,
    )
    session.flush()
    return token


def resolve(session: Session, token: str | None) -> Actor | None:
    """The actor behind a token, marked with the workspace the token was issued for."""
    if not token:
        return None
    row = session.scalar(
        select(ApiToken).where(
            ApiToken.token_hash == _hash(token.strip()), ApiToken.revoked_at.is_(None)
        )
    )
    if row is None:
        return None
    return scoped(Actor(kind=row.actor_kind, id=row.actor_id), row.workspace_id)  # type: ignore[arg-type]


def revoke(session: Session, token_id: str) -> bool:
    row = session.get(ApiToken, token_id)
    if row is None or row.revoked_at is not None:
        return False
    row.revoked_at = datetime.now(UTC)
    return True


class WorkspaceRole(BaseModel):
    workspace_id: str
    name: str
    role: str = Field(
        description="viewer, analyst, approver or admin for people; agent for an agent or "
        "schedule, which can read and propose there but never approve"
    )


class WhoAmI(BaseModel):
    """Who a token belongs to and what it can do in each workspace it reaches."""

    actor: Actor
    workspaces: list[WorkspaceRole] = Field(
        description="Workspaces this token can use. For a person, their role in the workspace "
        "the token was issued for (every workspace with a role, for an older unscoped token). "
        "For an agent or schedule, the one workspace its token was issued for, with role "
        "agent; empty for an older unscoped agent token, which reads nothing"
    )


def whoami(session: Session, actor: Actor) -> WhoAmI:
    scope = token_workspace(actor)
    if actor.kind == "user":
        q = (
            select(Membership.workspace_id, Workspace.name, Membership.role)
            .join(Workspace, Workspace.id == Membership.workspace_id)
            .where(Membership.user_id == actor.id)
            .order_by(Membership.workspace_id)
        )
        if scope is not None:
            q = q.where(Membership.workspace_id == scope)
        rows = session.execute(q).all()
    elif scope is not None and (ws := session.get(Workspace, scope)) is not None:
        rows = [(ws.id, ws.name, AGENT_ROLE)]
    else:
        rows = []
    return WhoAmI(
        actor=actor,
        workspaces=[WorkspaceRole(workspace_id=w, name=n, role=r) for w, n, r in rows],
    )
