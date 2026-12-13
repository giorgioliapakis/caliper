"""The edge-case catalogue (brief 7.4): named scenarios with expected outcomes.

Each case in `catalogue.yaml` names a brand preset (plus world overrides),
per-platform chaos, a simulated "today", the simulator behaviour that must
occur (checked now, in M1, by `caliper_sim.cases.checks`), and the downstream
expectations later milestones check (connectors M2, experiment ops M3, trust
layer M4, decisions M5), each in machine-checkable form.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from caliper.contracts import WorldConfig
from caliper_sim.backend import SimulatedWorldBackend, WorldBackend
from caliper_sim.brands.presets import Brand, preset
from caliper_sim.chaos import Chaos
from caliper_sim.env import KPI_SOURCES, PLATFORMS, SimEnv

CATALOGUE = Path(__file__).with_name("catalogue.yaml")

#: Downstream expectation kinds and the params each must carry. Later milestones
#: implement a checker per kind; adding a kind here is a contract change.
EXPECTATION_KINDS: dict[str, set[str]] = {
    "trust_flag": {"flag"},  # trust report raises this flag
    "recommends_test": {"channels"},  # decision layer recommends testing one of these
    "no_confident_split": {"channels"},  # answer refuses to split credit confidently
    "leak_alert": {"platform", "geo_ids", "within_days"},  # monitor alerts within N days
    "design_flag": {"flag"},  # experiment design flags this
    "connector_sync": {"platform", "completes"},  # sync finishes despite the chaos
    "staging_latest_wins": {"platform", "start", "days"},  # restated rows supersede old loads
    "monitor_alert": {"platform", "alert"},  # experiment monitor raises this alert
    "proposal": {"kind"},  # an approval-gated proposal is created
    "method_disagreement": {"channel"},  # lift vs MMM disagreement reported
    "validation_flag": {"kind"},  # data validation raises this
    "fx_converted": {"platform", "currency"},  # spend_reporting converted at daily rates
    "timezone_recorded": {"platform", "timezone"},  # account_timezone kept on every row
    "geo_crosswalk": {"platform", "systems"},  # map_geo_platform covers these key systems
    "plan_warning": {"platform", "campaign_type"},  # plan warns about automated campaigns
    "provisional_days": {"platform", "days"},  # last N days flagged is_provisional
    "needs_human": {"code"},  # CLI exits 2 with this H_ error code
    "geo_coverage": {"platform", "min", "max"},  # doctor reports coverage in [min, max]
}

Milestone = Literal["M2", "M3", "M4", "M5"]


class BrandSpec(BaseModel):
    preset: str
    n_days: int = 120
    world_overrides: dict[str, Any] = Field(default_factory=dict)
    channel_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class SimCheck(BaseModel):
    check: str
    params: dict[str, Any] = Field(default_factory=dict)


class Expectation(BaseModel):
    milestone: Milestone
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known(self) -> Expectation:
        need = EXPECTATION_KINDS.get(self.kind)
        if need is None:
            raise ValueError(f"unknown expectation kind {self.kind!r}")
        if missing := need - set(self.params):
            raise ValueError(f"expectation {self.kind} missing params {sorted(missing)}")
        return self


class Case(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    version: int = 1
    title: str
    category: Literal["data", "platform", "statistics", "agent"]
    description: str
    brand: BrandSpec
    chaos: dict[str, Chaos] = Field(default_factory=dict)
    today: date | None = None
    simulator: list[SimCheck] = Field(min_length=1, description="Checked in M1")
    expected: list[Expectation] = Field(min_length=1, description="Checked downstream")

    @model_validator(mode="after")
    def _platforms(self) -> Case:
        if bad := set(self.chaos) - set(PLATFORMS) - set(KPI_SOURCES):
            raise ValueError(f"chaos for unknown platforms {sorted(bad)}")
        return self


class Catalogue(BaseModel):
    catalogue_version: int
    cases: list[Case]

    @model_validator(mode="after")
    def _unique(self) -> Catalogue:
        ids = [c.id for c in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("case ids must be unique")
        return self

    def get(self, case_id: str) -> Case:
        for c in self.cases:
            if c.id == case_id:
                return c
        raise KeyError(f"no edge case {case_id!r}")


def load_catalogue(path: Path = CATALOGUE) -> Catalogue:
    return Catalogue.model_validate(yaml.safe_load(path.read_text()))


def _merge(base: Any, over: Any) -> Any:
    if isinstance(base, dict) and isinstance(over, dict):
        return {k: _merge(base.get(k), v) if k in base else v for k, v in over.items()} | {
            k: v for k, v in base.items() if k not in over
        }
    return over


def case_brand(case: Case) -> Brand:
    brand = preset(case.brand.preset, n_days=case.brand.n_days)
    cfg = _merge(brand.world.model_dump(mode="json"), case.brand.world_overrides)
    for ch in cfg["channels"]:
        if ch["channel_id"] in case.brand.channel_overrides:
            ch.update(_merge(ch, case.brand.channel_overrides[ch["channel_id"]]))
    unknown = set(case.brand.channel_overrides) - {c["channel_id"] for c in cfg["channels"]}
    if unknown:
        raise ValueError(f"{case.id}: channel_overrides for unknown channels {sorted(unknown)}")
    return brand.model_copy(update={"world": WorldConfig.model_validate(cfg)})


def build_case_env(
    case: Case,
    backend_factory: Callable[[WorldConfig], WorldBackend] | None = None,
    today: date | None = None,
) -> SimEnv:
    brand = case_brand(case)
    backend = (backend_factory or SimulatedWorldBackend)(brand.world)
    return SimEnv(brand, backend, chaos=case.chaos, today=today or case.today)
