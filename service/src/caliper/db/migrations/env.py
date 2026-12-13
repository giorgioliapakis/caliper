"""Alembic environment. Version table lives in schema `app`."""

from alembic import context
from sqlalchemy import engine_from_config, pool

from caliper.db.models import SCHEMA, Base

config = context.config


def include_name(name, type_, parent_names):
    """Only manage schema `app`. Measurement data arrives as contract datasets (D110), not tables."""
    if type_ == "schema":
        return name == SCHEMA
    return True


target_metadata = Base.metadata


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            version_table_schema=SCHEMA,
            include_schemas=True,
            include_name=include_name,
        )
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()
