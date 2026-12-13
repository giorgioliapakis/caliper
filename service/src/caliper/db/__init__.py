"""Database access: engine/session helpers and migrations."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from caliper.config import CaliperConfig, load_config

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def get_engine(cfg: CaliperConfig | None = None) -> Engine:
    cfg = cfg or load_config()
    return create_engine(cfg.database.url, pool_pre_ping=True, future=True)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    engine = engine or get_engine()
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def alembic_config(url: str):
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def migrate(cfg: CaliperConfig | None = None) -> str:
    """Create schemas and upgrade to head. Safe to run repeatedly. Returns the head revision."""
    from alembic import command
    from alembic.script import ScriptDirectory

    cfg = cfg or load_config()
    engine = get_engine(cfg)
    with engine.begin() as conn:
        for schema in ("app",):
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
    acfg = alembic_config(cfg.database.url)
    command.upgrade(acfg, "head")
    return ScriptDirectory.from_config(acfg).get_current_head() or ""


def head_revision(cfg: CaliperConfig | None = None) -> str:
    """The newest migration this checkout has (what `caliper db migrate` upgrades to)."""
    from alembic.script import ScriptDirectory

    cfg = cfg or load_config()
    return ScriptDirectory.from_config(alembic_config(cfg.database.url)).get_current_head() or ""


def current_revision(engine: Engine) -> str | None:
    with engine.connect() as conn:
        exists = conn.execute(
            text("SELECT to_regclass('app.alembic_version') IS NOT NULL")
        ).scalar()
        if not exists:
            return None
        return conn.execute(text("SELECT version_num FROM app.alembic_version")).scalar()
