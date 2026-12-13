import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext

from caliper.db.models import Base


@pytest.mark.db
def test_models_match_migrations(db_engine):
    """Fails if someone changes models.py without writing a migration."""
    with db_engine.connect() as conn:
        ctx = MigrationContext.configure(
            conn,
            opts={
                "include_schemas": True,
                "version_table_schema": "app",
                "include_name": lambda name, type_, _: type_ != "schema" or name == "app",
            },
        )
        assert compare_metadata(ctx, Base.metadata) == []
