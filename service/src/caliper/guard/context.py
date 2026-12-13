"""What every guard step needs: the experiment, its design, and a read-only client for
the platform its channel runs on (D412).

The platform comes from the data: the channels table's `platform`, recorded by the load
(`channel_platforms`). Regions are matched to the platform's by the geos table's names
and countries (`geo_names`). The connection is `[guard.platforms.<platform>]` in
caliper.toml: a simulator URL and the name of the environment variable holding a
read-only token.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from sqlalchemy.orm import Session

from caliper.config import CaliperConfig, GuardConfig, load_config
from caliper.contracts.experiment import TestDesign
from caliper.db.models import Experiment, Run
from caliper.guard.clients import PLATFORMS, CampaignInfo, PlatformClient, client_for
from caliper.guard.errors import GuardError


@dataclass
class GuardContext:
    row: Experiment
    td: TestDesign
    platform: str
    client: PlatformClient
    guard: GuardConfig
    manifest: dict[str, Any]  # the load's data manifest (currency, timezone, kpi)
    scopes: list[str] = field(default_factory=list)

    @property
    def channel(self) -> str:
        return self.td.inputs.channel

    @property
    def treatment(self) -> set[str]:
        return set(self.td.inputs.treatment_geos)

    @property
    def control(self) -> set[str]:
        return set(self.td.design.control_geos)

    def test_campaigns(self, campaigns: list[CampaignInfo]) -> list[CampaignInfo]:
        return [c for c in campaigns if c.channel == self.channel]

    def baseline_window(self, today: date) -> tuple[date, date]:
        """The usual delivery: `baseline_days` before the test, up to yesterday."""
        end = min(self.td.inputs.start_date, today) - timedelta(days=1)
        return end - timedelta(days=self.guard.baseline_days - 1), end


def load_params_for(session: Session, workspace_id: str, row: Experiment) -> dict[str, Any]:
    from caliper.data.load import load_params

    run = session.get(Run, row.design_run_id) if row.design_run_id else None
    if run is None or not run.data_snapshot_id:
        return {}
    return load_params(session, workspace_id, run.data_snapshot_id)


def channel_platform(params: dict[str, Any], guard: GuardConfig, channel: str) -> str | None:
    conn = next((p for p, c in guard.platforms.items() if channel in c.channels), None)
    return conn or (params.get("channel_platforms") or {}).get(channel)


def connect(
    platform: str,
    guard: GuardConfig,
    params: dict[str, Any],
) -> PlatformClient:
    if platform not in PLATFORMS:
        raise GuardError(
            "H_GUARD_UNSUPPORTED",
            f"The guard has no client for {platform}, so it can't check this test's setup.",
            hint="Check exclusions, budgets and delivery by hand, or test a channel on "
            f"{', '.join(PLATFORMS)}.",
        )
    conn = guard.platforms.get(platform)
    if conn is None:
        raise GuardError(
            "H_GUARD_NOT_CONNECTED",
            f"No read-only {platform} connection is configured.",
            hint=f"Add [guard.platforms.{platform}] to caliper.toml with `base_url` and "
            "`token_env` (the environment variable holding a read-only token).",
        )
    channels = list(conn.channels) or sorted(
        ch for ch, p in (params.get("channel_platforms") or {}).items() if p == platform
    )
    geo_names = params.get("geo_names") or {}
    if not geo_names:
        raise GuardError(
            "E_GUARD_NO_GEO_NAMES",
            "The loaded data's geos have no names, so the guard can't match them to the "
            "platform's regions.",
            hint="Add `name` (and `country`) to the geos table and load the data again.",
        )
    return client_for(platform, conn.model_copy(update={"channels": channels}), geo_names)


def guard_context(
    session: Session,
    workspace_id: str,
    experiment_id: str,
    cfg: CaliperConfig | None = None,
) -> GuardContext:
    from caliper.experiments.store import get_experiment, test_design_of

    cfg = cfg or load_config()
    row = get_experiment(session, workspace_id, experiment_id)
    td = test_design_of(row)
    params = load_params_for(session, workspace_id, row)
    platform = channel_platform(params, cfg.guard, td.inputs.channel)
    if platform is None:
        raise GuardError(
            "H_GUARD_UNSUPPORTED",
            f"The data doesn't say which ad platform {td.inputs.channel} runs on.",
            hint="Add `platform` to the channels table, or list the channel under "
            "[guard.platforms.<platform>].channels in caliper.toml.",
        )
    client = connect(platform, cfg.guard, params)
    ctx = GuardContext(row, td, platform, client, cfg.guard, params.get("manifest") or {})
    ctx.scopes = client.check_credentials()
    return ctx
