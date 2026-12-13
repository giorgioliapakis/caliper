"""The response envelope every CLI command, API route and MCP tool returns.

Agents rely on this shape, so it is versioned and exported as JSON Schema.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any

from pydantic import BaseModel, Field


class ExitCode(IntEnum):
    """Process exit codes. Agents branch on these."""

    OK = 0
    ERROR = 1
    NEEDS_HUMAN = 2


class Problem(BaseModel):
    """An error or warning. `code` is stable; `message` and `hint` are for people and agents."""

    code: str = Field(description="Stable machine-readable code, e.g. E_DB_UNREACHABLE")
    message: str
    hint: str | None = Field(default=None, description="What to do about it")


class Envelope(BaseModel):
    """Standard response: `ok`, a payload, problems, and suggested next steps."""

    envelope_version: str = "1"
    ok: bool
    data: Any = None
    warnings: list[Problem] = Field(default_factory=list)
    errors: list[Problem] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)

    @property
    def exit_code(self) -> ExitCode:
        if self.ok:
            return ExitCode.OK
        if any(e.code.startswith("H_") for e in self.errors):
            return ExitCode.NEEDS_HUMAN
        return ExitCode.ERROR

    @classmethod
    def success(cls, data: Any = None, **kwargs: Any) -> Envelope:
        return cls(ok=True, data=data, **kwargs)

    @classmethod
    def failure(cls, code: str, message: str, hint: str | None = None, **kwargs: Any) -> Envelope:
        return cls(ok=False, errors=[Problem(code=code, message=message, hint=hint)], **kwargs)


#: Where the JSON Schemas live, for hints (contracts/schemas/<name>.schema.json).
SCHEMA_DIR = "contracts/schemas"


def _document_loc(loc: tuple, data: Any) -> tuple:
    """`loc` as it reads in the document: Pydantic adds the tag of a tagged union (e.g.
    `payload.budget_change.changes`) and validator names, which aren't keys in it. A
    string step that isn't a key of the object at that point, and isn't the last step (a
    missing field is), is dropped."""
    if data is None:
        return loc
    out: list = []
    node = data
    for i, part in enumerate(loc):
        last = i == len(loc) - 1
        if isinstance(node, dict) and isinstance(part, str) and part not in node and not last:
            continue
        out.append(part)
        if isinstance(node, dict) and isinstance(part, str):
            node = node.get(part)
        elif isinstance(node, list) and isinstance(part, int) and 0 <= part < len(node):
            node = node[part]
        else:
            node = None
    return tuple(out)


def _as_data(data: Any) -> Any:
    if isinstance(data, str | bytes):
        import json

        try:
            return json.loads(data)
        except ValueError:
            return None
    return data


def _path(loc: tuple) -> str:
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or "(the whole document)"


_TYPE_NAMES = {
    str: "text",
    bool: "true/false",
    int: "a whole number",
    float: "a number",
    dict: "an object",
    list: "a list",
    type(None): "null",
}


def _type_name(value: Any) -> str:
    return _TYPE_NAMES.get(type(value), type(value).__name__)


def _safe_msg(err: dict[str, Any]) -> str:
    """Pydantic's message without the input's value, which some messages (and custom
    validators) embed. Values never reach the output: they may be secrets (D166)."""
    msg = str(err.get("msg", "invalid"))
    got = err.get("input")
    if isinstance(got, str | int | float) and not isinstance(got, bool):
        for shown in {repr(got), str(got)}:
            if len(shown) >= 3:
                msg = msg.replace(shown, "<the value given>")
    return msg


def _hint(err: dict[str, Any], path: str) -> str:
    kind = err.get("type", "")
    ctx = err.get("ctx") or {}
    if kind == "missing":
        return f"Add `{path}`: it's required."
    if kind == "extra_forbidden":
        return f"Remove `{path}`, or check its spelling: it isn't a known field here."
    if kind in ("literal_error", "enum"):
        return f"Set `{path}` to one of {ctx.get('expected', 'the allowed values')}."
    if kind.startswith("json_"):
        return "The document isn't valid JSON; fix the syntax at the position given."
    if kind.endswith(("_type", "_parsing")):
        # the type received, never the value: a secret pasted into the wrong field must
        # not come back in the output or the logs
        return f"`{path}` has the wrong type (got {_type_name(err.get('input'))}); {_safe_msg(err).lower()}."
    if kind in ("greater_than", "greater_than_equal", "less_than", "less_than_equal"):
        return f"Change `{path}`: it {_safe_msg(err).lower().removeprefix('input ')}."
    return f"Fix `{path}`: {_safe_msg(err)}."


def validation_problems(
    exc: Exception, code: str, what: str, schema: str | None = None, data: Any = None
) -> list[Problem]:
    """One Problem per validation error, each naming the field path, what is wrong and what
    to do, instead of Pydantic's "N validation errors" summary (D166).

    `what` names the document ("spec", "proposal", "intake"); `schema` is the exported
    JSON Schema's name, which every hint points to. `data` (the document as parsed, or its
    JSON text) lets paths read as the document does, without union tags. Errors that aren't a Pydantic
    `ValidationError` become one Problem with the message."""
    from pydantic import ValidationError

    where = f" Schema: {SCHEMA_DIR}/{schema}.schema.json." if schema else ""
    # FastAPI's RequestValidationError carries the same error dicts (loc starts with
    # "body" or "query")
    has_errors = isinstance(exc, ValidationError) or callable(getattr(exc, "errors", None))
    if not has_errors:
        text = str(exc).strip().splitlines()
        return [
            Problem(
                code=code,
                message=f"The {what} is invalid: {text[0] if text else type(exc).__name__}",
                hint=f"Fix the {what} and try again.{where}",
            )
        ]
    problems = []
    errors = exc.errors(include_url=False) if isinstance(exc, ValidationError) else exc.errors()
    doc = _as_data(data if data is not None else getattr(exc, "body", None))
    for err in errors:
        loc = tuple(err.get("loc", ()))
        if loc[:1] == ("body",):
            loc = loc[1:]
        path = _path(_document_loc(loc, doc))
        msg = _safe_msg(err)
        problems.append(
            Problem(
                code=code,
                message=f"The {what} is invalid at `{path}`: {msg}",
                hint=_hint(err, path) + where,
            )
        )
    return problems or [Problem(code=code, message=f"The {what} is invalid.", hint=where.strip())]
