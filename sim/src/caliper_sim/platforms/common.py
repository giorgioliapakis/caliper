"""Helpers shared by the platform apps: opaque cursors and bearer parsing."""

from __future__ import annotations

import base64
import hashlib
import json

from fastapi import Request


def fingerprint(*parts: object) -> str:
    return hashlib.blake2b(json.dumps(parts, default=str).encode(), digest_size=6).hexdigest()


def encode_cursor(offset: int, fp: str) -> str:
    raw = json.dumps({"o": offset, "q": fp}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(cursor: str, fp: str) -> int | None:
    """Offset for a cursor issued for the same query, else None."""
    try:
        pad = "=" * (-len(cursor) % 4)
        data = json.loads(base64.urlsafe_b64decode(cursor + pad))
        if data.get("q") != fp:
            return None
        o = int(data["o"])
        return o if o >= 0 else None
    except (ValueError, KeyError, TypeError):
        return None


def bearer(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    scheme, _, value = auth.partition(" ")
    if scheme.lower() in ("bearer", "oauth") and value:
        return value.strip()
    return None


async def form_or_json(request: Request) -> dict:
    """Request body as a dict, whether sent as JSON or form fields."""
    ctype = request.headers.get("content-type", "")
    if "json" in ctype:
        try:
            body = await request.json()
            return body if isinstance(body, dict) else {}
        except ValueError:
            return {}
    form = await request.form()
    return {k: v for k, v in form.items()}
