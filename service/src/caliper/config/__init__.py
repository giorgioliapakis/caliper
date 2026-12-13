"""Configuration from `caliper.toml`, with environment overrides.

Safety caps live here and are read-only to agents (enforced in CI and code).
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field

CONFIG_FILENAME = "caliper.toml"


def default_database_url() -> str:
    """The docker compose stack's database, on the port compose publishes it on
    (`CALIPER_PG_PORT`, 5433 unless set). A second stack started with its own
    `CALIPER_PG_PORT` gets its own database by default, never the first stack's."""
    port = os.environ.get("CALIPER_PG_PORT") or "5433"
    return f"postgresql+psycopg://caliper:caliper@localhost:{port}/caliper"


class DatabaseConfig(BaseModel):
    url: str = Field(default_factory=default_database_url)


class StorageConfig(BaseModel):
    """Where posterior draws and large artefacts go: a local path or an s3:// URL."""

    url: str = "file://./data/objects"


class BrandConfig(BaseModel):
    name: str = "Unnamed brand"
    geo_unit: str = "region"
    reporting_currency: str = "USD"
    reporting_timezone: str = "UTC"


class SafetyCaps(BaseModel):
    max_daily_change_pct_per_channel: float = Field(default=10.0, ge=0)
    max_weekly_change_pct_total: float = Field(default=15.0, ge=0)
    max_holdout_revenue_pct: float = Field(default=5.0, ge=0)
    protected_channels: list[str] = Field(default_factory=list)
    auto_approve: bool = False
    auto_approve_min_probability: float = Field(default=0.9, ge=0, le=1)


class ComputeConfig(BaseModel):
    modal_enabled: bool = False


class PlatformConnection(BaseModel):
    """One read-only ad-platform connection for the experiment guard (D410).

    The access token is a secret: the file names the environment variable that holds it,
    never the token itself, and Caliper never logs it."""

    base_url: str = Field(description="The API's base URL; only simulators are allowed")
    token_env: str = Field(description="Environment variable holding a read-only access token")
    developer_token_env: str | None = Field(
        default=None, description="Google Ads: environment variable holding the developer token"
    )
    account_id: str | None = Field(
        default=None, description="Ad account / customer / advertiser id (default: the only one)"
    )
    channels: list[str] = Field(
        default_factory=list, description="The data's channel ids this platform serves"
    )
    channel_patterns: dict[str, str] = Field(
        default_factory=dict,
        description="With several channels: channel id -> regex on campaign names",
    )


class GuardConfig(BaseModel):
    """`[guard]`: where the experiment guard reads the ad accounts (read-only)."""

    platforms: dict[str, PlatformConnection] = Field(default_factory=dict)
    leak_share: float = Field(
        default=0.02, ge=0, le=1, description="Holdout delivery above this share of usual is a leak"
    )
    drop_share: float = Field(
        default=0.5, gt=0, le=1, description="Control delivery below this share of usual is a drop"
    )
    baseline_days: int = Field(default=28, ge=7, description="Days of usual delivery to compare")
    recheck_days: int = Field(
        default=3,
        ge=0,
        description="Reported days read again each morning: platforms fill in late delivery",
    )
    scale_share: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="A scale test whose regions get less than this share of the designed "
        "change in spend isn't delivering it",
    )


class CaliperConfig(BaseModel):
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    brand: BrandConfig = Field(default_factory=BrandConfig)
    safety: SafetyCaps = Field(default_factory=SafetyCaps)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    guard: GuardConfig = Field(default_factory=GuardConfig)
    source_path: str | None = None
    #: where `database.url` came from: CALIPER_DATABASE_URL, the config file, or the default
    database_url_source: str | None = None


def find_config(start: Path | None = None) -> Path | None:
    """Walk up from `start` (or cwd) looking for caliper.toml."""
    here = (start or Path.cwd()).resolve()
    for d in [here, *here.parents]:
        candidate = d / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


def load_config(path: Path | None = None) -> CaliperConfig:
    """Load config. Defaults suit the local docker compose stack."""
    path = path or (Path(p) if (p := os.environ.get("CALIPER_CONFIG")) else find_config())
    raw: dict = {}
    if path is not None and path.is_file():
        raw = tomllib.loads(path.read_text())
    cfg = CaliperConfig.model_validate(raw)
    cfg.source_path = str(path) if path else None
    port = os.environ.get("CALIPER_PG_PORT") or "5433"
    cfg.database_url_source = (
        str(path) if "url" in (raw.get("database") or {}) else f"default (CALIPER_PG_PORT={port})"
    )
    if url := os.environ.get("CALIPER_DATABASE_URL"):
        cfg.database.url = url
        cfg.database_url_source = "CALIPER_DATABASE_URL"
    if storage_url := os.environ.get("CALIPER_STORAGE_URL"):
        cfg.storage.url = storage_url
    return cfg
