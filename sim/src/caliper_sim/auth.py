"""Fake OAuth for the simulated platforms.

Every credential here is a random string made at runtime with a `SIM-`
prefix, so nothing can be mistaken for (or work as) a real credential.
Expiry runs on a controllable clock: tests call `advance(seconds)`,
`expire(token)` or `revoke(token)`.
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from enum import StrEnum


class TokenProblem(StrEnum):
    MISSING = "missing"
    INVALID = "invalid"
    EXPIRED = "expired"
    REVOKED = "revoked"


@dataclass
class Token:
    access_token: str
    refresh_token: str
    scopes: set[str]
    expires_at: float
    revoked: bool = False


@dataclass
class TokenStore:
    platform: str
    default_scopes: set[str]
    ttl_seconds: int = 3600
    client_id: str = field(default_factory=lambda: f"SIM-client-{secrets.token_hex(6)}")
    client_secret: str = field(default_factory=lambda: f"SIM-secret-{secrets.token_hex(12)}")
    _offset: float = 0.0
    _tokens: dict[str, Token] = field(default_factory=dict)
    _refresh: dict[str, Token] = field(default_factory=dict)
    _codes: dict[str, set[str]] = field(default_factory=dict)

    # clock -----------------------------------------------------------------
    def now(self) -> float:
        return time.time() + self._offset

    def advance(self, seconds: float) -> None:
        self._offset += seconds

    # issuing ---------------------------------------------------------------
    def issue(self, scopes: set[str] | None = None, ttl_seconds: int | None = None) -> Token:
        tok = Token(
            access_token=f"SIM-{self.platform}-at-{secrets.token_urlsafe(24)}",
            refresh_token=f"SIM-{self.platform}-rt-{secrets.token_urlsafe(24)}",
            scopes=set(self.default_scopes if scopes is None else scopes),
            expires_at=self.now() + (ttl_seconds or self.ttl_seconds),
        )
        self._tokens[tok.access_token] = tok
        self._refresh[tok.refresh_token] = tok
        return tok

    def authorization_code(self, scopes: set[str] | None = None) -> str:
        code = f"SIM-{self.platform}-code-{secrets.token_urlsafe(12)}"
        self._codes[code] = set(self.default_scopes if scopes is None else scopes)
        return code

    def exchange_code(self, code: str) -> Token | None:
        scopes = self._codes.pop(code, None)
        return None if scopes is None else self.issue(scopes)

    def refresh(self, refresh_token: str) -> Token | None:
        old = self._refresh.get(refresh_token)
        if old is None or old.revoked:
            return None
        new = self.issue(old.scopes)
        # Refresh tokens are reusable on Google; keep the old one pointing at the new grant.
        new.refresh_token = refresh_token
        self._refresh[refresh_token] = new
        return new

    def check_client(self, client_id: str | None, client_secret: str | None) -> bool:
        return client_id == self.client_id and client_secret == self.client_secret

    # control ---------------------------------------------------------------
    def expire(self, access_token: str | None = None) -> None:
        for tok in self._targets(access_token):
            tok.expires_at = self.now() - 1

    def revoke(self, access_token: str | None = None) -> None:
        for tok in self._targets(access_token):
            tok.revoked = True

    def remove_scope(self, scope: str, access_token: str | None = None) -> None:
        for tok in self._targets(access_token):
            tok.scopes.discard(scope)

    def _targets(self, access_token: str | None) -> list[Token]:
        if access_token is None:
            return list(self._tokens.values())
        return [self._tokens[access_token]] if access_token in self._tokens else []

    # checking --------------------------------------------------------------
    def lookup(self, access_token: str | None) -> tuple[Token | None, TokenProblem | None]:
        if not access_token:
            return None, TokenProblem.MISSING
        tok = self._tokens.get(access_token)
        if tok is None:
            return None, TokenProblem.INVALID
        if tok.revoked:
            return tok, TokenProblem.REVOKED
        if tok.expires_at <= self.now():
            return tok, TokenProblem.EXPIRED
        return tok, None
