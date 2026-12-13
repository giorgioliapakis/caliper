"""Read a contract dataset into DuckDB: a directory of Parquet/CSV files with a
`dataset.yaml`, or tables in a Postgres schema (D110).

Every table becomes a typed view named after it (`media_daily`, `kpi_daily`,
...): each contract column cast to its type with `TRY_CAST`, so a value that
doesn't parse is null in the view and counted as `E_DATA_TYPE` by the
validator. Optional tables that aren't there become empty views, so checks
can always query them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import yaml
from pydantic import ValidationError

from caliper.contracts.data import TABLES, DataManifest

MANIFEST_FILE = "dataset.yaml"

#: DuckDB type for each contract column (by name; the same name means the same type).
SQL_TYPES = {
    "date": "DATE",
    "start_date": "DATE",
    "end_date": "DATE",
    "active_from": "DATE",
    "active_to": "DATE",
    "spend": "DOUBLE",
    "impressions": "DOUBLE",
    "clicks": "DOUBLE",
    "reach": "DOUBLE",
    "value": "DOUBLE",
    "population": "DOUBLE",  # checked for > 0 and whole by the validator
    "estimate": "DOUBLE",
    "ci_low": "DOUBLE",
    "ci_high": "DOUBLE",
    "ci_level": "DOUBLE",
    "observed": "BOOLEAN",
    "has_geo": "BOOLEAN",
}


@dataclass
class ReadIssue:
    code: str
    table: str | None
    message: str
    hint: str
    severity: str = "error"
    count: int = 1
    examples: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Source:
    """A dataset opened in DuckDB, with what went wrong reading it."""

    origin: str
    con: duckdb.DuckDBPyConnection
    manifest: DataManifest | None
    present: set[str]
    columns: dict[str, list[str]]  # table -> columns as provided
    issues: list[ReadIssue]


def is_postgres(source: str) -> bool:
    return source.startswith(("postgresql://", "postgresql+", "postgres://"))


def open_source(source: str, manifest: Path | None = None, schema: str | None = None) -> Source:
    con = duckdb.connect()
    issues: list[ReadIssue] = []
    raw: dict[str, pa.Table] = {}
    if is_postgres(source):
        origin = _redact(source)
        raw, schema_issues = _read_postgres(source, schema)
        issues += schema_issues
        man_path = manifest
        if man_path is None:
            issues.append(
                ReadIssue(
                    "E_DATA_MANIFEST_MISSING",
                    None,
                    "A Postgres source needs its dataset.yaml.",
                    "Pass --manifest path/to/dataset.yaml.",
                )
            )
    else:
        root = Path(source)
        origin = str(root)
        if not root.is_dir():
            issues.append(
                ReadIssue(
                    "E_DATA_SOURCE_MISSING",
                    None,
                    f"{root} isn't a directory.",
                    "Point at the directory holding dataset.yaml and the table files, or a "
                    "postgresql:// URL.",
                )
            )
        else:
            raw, file_issues = _read_dir(root)
            issues += file_issues
        man_path = manifest or root / MANIFEST_FILE
    man = _read_manifest(man_path, issues) if man_path is not None else None

    present: set[str] = set()
    columns: dict[str, list[str]] = {}
    for name, spec in TABLES.items():
        if name in raw:
            present.add(name)
            columns[name] = list(raw[name].column_names)
            con.register(f"_raw_{name}", raw[name])
        elif spec.required and not any(i.table == name for i in issues):
            issues.append(
                ReadIssue(
                    "E_DATA_TABLE_MISSING",
                    name,
                    f"Required table {name} isn't there.",
                    f"Write {name}.parquet or {name}.csv (or a {name} table); see the "
                    "prepare-data skill for its columns.",
                )
            )
        _typed_view(con, name, columns.get(name))
    return Source(origin, con, man, present, columns, issues)


def _typed_view(con: duckdb.DuckDBPyConnection, name: str, have: list[str] | None) -> None:
    spec = TABLES[name]
    cols = []
    for col in spec.columns:
        t = SQL_TYPES.get(col, "VARCHAR")
        if have is not None and col in have:
            cols.append(f'TRY_CAST("{col}" AS {t}) AS "{col}", "{col}" IS NOT NULL AS "_has_{col}"')
        else:
            cols.append(f'CAST(NULL AS {t}) AS "{col}", false AS "_has_{col}"')
    src = f"_raw_{name}" if have is not None else "(SELECT 1) AS _empty WHERE false"
    con.execute(f"CREATE VIEW {name} AS SELECT {', '.join(cols)} FROM {src}")


def _read_manifest(path: Path, issues: list[ReadIssue]) -> DataManifest | None:
    if not path.is_file():
        issues.append(
            ReadIssue(
                "E_DATA_MANIFEST_MISSING",
                None,
                f"{path} doesn't exist.",
                "Write dataset.yaml: brand, reporting_currency, timezone, kpi, geo_unit and "
                "the complete date range (see the prepare-data skill).",
            )
        )
        return None
    try:
        return DataManifest.model_validate(yaml.safe_load(path.read_text()) or {})
    except yaml.YAMLError as exc:
        issues.append(
            ReadIssue(
                "E_DATA_MANIFEST_INVALID", None, f"{path} isn't valid YAML: {exc}", "Fix the YAML."
            )
        )
    except ValidationError as exc:
        for err in exc.errors():
            where = ".".join(str(x) for x in err["loc"]) or "(root)"
            issues.append(
                ReadIssue(
                    "E_DATA_MANIFEST_INVALID",
                    None,
                    f"dataset.yaml {where}: {err['msg']}",
                    "See the data_manifest JSON Schema (contracts/schemas/data_manifest.schema.json).",
                )
            )
    return None


def _read_dir(root: Path) -> tuple[dict[str, pa.Table], list[ReadIssue]]:
    out: dict[str, pa.Table] = {}
    issues: list[ReadIssue] = []
    for name in TABLES:
        files = [p for p in (root / f"{name}.parquet", root / f"{name}.csv") if p.is_file()]
        if len(files) > 1:
            issues.append(
                ReadIssue(
                    "E_DATA_TABLE_AMBIGUOUS",
                    name,
                    f"Both {name}.parquet and {name}.csv exist.",
                    "Keep one of them.",
                )
            )
            continue
        if not files:
            continue
        path = files[0]
        try:
            if path.suffix == ".parquet":
                import pyarrow.parquet as pq

                out[name] = pq.read_table(path)
            else:
                # every CSV column as text: the typed view does the parsing, so a bad
                # value is reported rather than changing the column's inferred type
                rel = duckdb.read_csv(str(path), all_varchar=True, header=True)
                out[name] = rel.to_arrow_table()
        except Exception as exc:  # noqa: BLE001
            issues.append(
                ReadIssue(
                    "E_DATA_TABLE_UNREADABLE",
                    name,
                    f"Can't read {path.name}: {str(exc).splitlines()[0]}",
                    "Write it as Parquet, or CSV with a header row.",
                )
            )
    return out, issues


def _read_postgres(url: str, schema: str | None) -> tuple[dict[str, pa.Table], list[ReadIssue]]:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    u = make_url(url)
    schema = schema or u.query.get("schema") or "public"
    if isinstance(schema, tuple):
        schema = schema[0]
    u = u.difference_update_query(["schema"])
    if u.drivername in ("postgresql", "postgres"):
        u = u.set(drivername="postgresql+psycopg")
    out: dict[str, pa.Table] = {}
    issues: list[ReadIssue] = []
    try:
        eng = create_engine(u)
        with eng.connect() as c:
            have = {
                r[0]
                for r in c.execute(
                    text(
                        "select table_name from information_schema.tables where table_schema = :s"
                    ),
                    {"s": schema},
                )
            }
            for name in TABLES:
                if name not in have:
                    continue
                res = c.execute(text(f'select * from "{schema}"."{name}"'))
                cols = list(res.keys())
                rows = [dict(zip(cols, r, strict=True)) for r in res]
                out[name] = (
                    pa.Table.from_pylist(rows)
                    if rows
                    else pa.table({k: pa.array([], pa.string()) for k in cols})
                )
        eng.dispose()
    except Exception as exc:  # noqa: BLE001
        issues.append(
            ReadIssue(
                "E_DATA_SOURCE_UNREADABLE",
                None,
                f"Can't read Postgres schema {schema}: {str(exc).splitlines()[0]}",
                "Check the URL, that the schema exists and that this user can select from it.",
            )
        )
    return out, issues


def _redact(url: str) -> str:
    from sqlalchemy.engine import make_url

    return make_url(url).render_as_string(hide_password=True)
