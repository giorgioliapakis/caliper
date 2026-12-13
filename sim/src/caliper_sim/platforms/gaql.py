"""A small Google Ads Query Language parser: enough of the grammar for the
reports and reads a connector makes (SELECT / FROM / WHERE / ORDER BY / LIMIT,
with =, !=, <, <=, >, >=, IN, NOT IN, LIKE, BETWEEN, DURING, IS [NOT] NULL)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any


class GaqlError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class Condition:
    field: str
    op: str
    value: Any


@dataclass
class Query:
    select: list[str]
    resource: str
    where: list[Condition] = field(default_factory=list)
    order_by: list[tuple[str, bool]] = field(default_factory=list)  # (field, descending)
    limit: int | None = None


TOKEN = re.compile(
    r"\s*(?:(?P<str>'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")|(?P<op>!=|>=|<=|=|>|<|\(|\)|,)"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_.]*)|(?P<num>-?\d+(?:\.\d+)?))"
)
KEYWORDS = {
    "SELECT",
    "FROM",
    "WHERE",
    "AND",
    "ORDER",
    "BY",
    "LIMIT",
    "ASC",
    "DESC",
    "IN",
    "NOT",
    "LIKE",
    "BETWEEN",
    "DURING",
    "IS",
    "NULL",
    "PARAMETERS",
}


def tokenize(q: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    q = q.strip()
    while pos < len(q):
        m = TOKEN.match(q, pos)
        if not m or m.end() == pos:
            raise GaqlError(
                "QUERY_ERROR", f"Error in query: unexpected input {q[pos : pos + 20]!r}."
            )
        kind = m.lastgroup or ""
        text = m.group(kind)
        if kind == "word" and text.upper() in KEYWORDS:
            out.append(("kw", text.upper()))
        elif kind == "str":
            out.append(("str", text[1:-1]))
        else:
            out.append((kind, text))
        pos = m.end()
    return out


def parse(q: str) -> Query:
    toks = tokenize(q)
    i = 0

    def peek(k: int = 0) -> tuple[str, str] | None:
        return toks[i + k] if i + k < len(toks) else None

    def take(kind: str | None = None, text: str | None = None) -> tuple[str, str]:
        nonlocal i
        t = peek()
        if t is None:
            raise GaqlError("UNEXPECTED_END_OF_QUERY", "Error in query: unexpected end of query.")
        if (kind and t[0] != kind) or (text and t[1] != text):
            raise GaqlError("QUERY_ERROR", f"Error in query: unexpected {t[1]!r}.")
        i += 1
        return t

    def value() -> Any:
        t = take()
        if t[0] == "str":
            return t[1]
        if t[0] == "num":
            return float(t[1]) if "." in t[1] else int(t[1])
        if t[0] == "word":
            return t[1]  # enum constant or TRUE/FALSE
        raise GaqlError("QUERY_ERROR", f"Error in query: unexpected {t[1]!r}.")

    take("kw", "SELECT")
    select = [take("word")[1]]
    while peek() == ("op", ","):
        take()
        select.append(take("word")[1])
    if peek() != ("kw", "FROM"):
        raise GaqlError("MISSING_FROM_CLAUSE", "Error in query: missing FROM clause.")
    take()
    resource = take("word")[1]
    query = Query(select, resource)
    if peek() == ("kw", "WHERE"):
        take()
        while True:
            f = take("word")[1]
            t = take()
            if t == ("kw", "BETWEEN"):
                lo = value()
                take("kw", "AND")
                query.where.append(Condition(f, "BETWEEN", (lo, value())))
            elif t == ("kw", "DURING"):
                query.where.append(Condition(f, "DURING", take("word")[1]))
            elif t == ("kw", "IS"):
                neg = peek() == ("kw", "NOT")
                if neg:
                    take()
                take("kw", "NULL")
                query.where.append(Condition(f, "IS NOT NULL" if neg else "IS NULL", None))
            elif t in (("kw", "IN"), ("kw", "NOT")):
                op = "IN"
                if t == ("kw", "NOT"):
                    take("kw", "IN")
                    op = "NOT IN"
                take("op", "(")
                vals = [value()]
                while peek() == ("op", ","):
                    take()
                    vals.append(value())
                take("op", ")")
                query.where.append(Condition(f, op, vals))
            elif t == ("kw", "LIKE"):
                query.where.append(Condition(f, "LIKE", value()))
            elif t[0] == "op" and t[1] in ("=", "!=", ">", ">=", "<", "<="):
                query.where.append(Condition(f, t[1], value()))
            else:
                raise GaqlError("BAD_OPERATOR", f"Error in query: bad operator {t[1]!r}.")
            if peek() == ("kw", "AND"):
                take()
                continue
            break
    if peek() == ("kw", "ORDER"):
        take()
        take("kw", "BY")
        while True:
            f = take("word")[1]
            desc = False
            if peek() in (("kw", "ASC"), ("kw", "DESC")):
                desc = take()[1] == "DESC"
            query.order_by.append((f, desc))
            if peek() == ("op", ","):
                take()
                continue
            break
    if peek() == ("kw", "LIMIT"):
        take()
        n = take("num")[1]
        if not n.isdigit() or int(n) < 1:
            raise GaqlError("BAD_LIMIT_VALUE", "Error in query: bad LIMIT value.")
        query.limit = int(n)
    if peek() == ("kw", "PARAMETERS"):
        i = len(toks)
    if peek() is not None:
        raise GaqlError("QUERY_ERROR", f"Error in query: unexpected {peek()[1]!r}.")  # type: ignore[index]
    return query


def during(literal: str, today: date) -> tuple[date, date]:
    y = today - timedelta(days=1)
    lit = literal.upper()
    if lit == "TODAY":
        return today, today
    if lit == "YESTERDAY":
        return y, y
    m = re.fullmatch(r"LAST_(7|14|30)_DAYS", lit)
    if m:
        return today - timedelta(days=int(m.group(1))), y
    if lit == "THIS_MONTH":
        return today.replace(day=1), today
    if lit == "LAST_MONTH":
        end = today.replace(day=1) - timedelta(days=1)
        return end.replace(day=1), end
    raise GaqlError("INVALID_DATE_RANGE_LITERAL", f"Error in query: bad date literal {literal}.")


def matches(value: Any, cond: Condition) -> bool:
    op, v = cond.op, cond.value
    if op == "IS NULL":
        return value is None
    if op == "IS NOT NULL":
        return value is not None
    if value is None:
        return False

    def norm(x: Any) -> Any:
        if isinstance(value, bool):
            return str(x).upper() == "TRUE"
        if isinstance(value, int) and not isinstance(value, bool):
            try:
                return int(x)
            except (TypeError, ValueError):
                return x
        return str(x)

    if op == "=":
        return value == norm(v)
    if op == "!=":
        return value != norm(v)
    if op == "IN":
        return value in [norm(x) for x in v]
    if op == "NOT IN":
        return value not in [norm(x) for x in v]
    if op == "BETWEEN":
        return norm(v[0]) <= value <= norm(v[1])
    if op == "LIKE":
        pat = "^" + re.escape(str(v)).replace("%", ".*").replace("_", ".") + "$"
        return re.match(pat, str(value)) is not None
    a = norm(v)
    return {">": value > a, ">=": value >= a, "<": value < a, "<=": value <= a}[op]


def camel(path: str) -> str:
    """`metrics.cost_micros` → `metrics.costMicros` (REST field mask casing)."""
    return ".".join(
        p.split("_")[0] + "".join(w.title() for w in p.split("_")[1:]) for p in path.split(".")
    )
