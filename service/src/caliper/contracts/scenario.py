"""Budget scenarios: what `caliper scenario` returns and the report's scenario section reads
(queue item 9, D700). What-ifs on today's plan, each with the KPI change, the profit change,
their ranges and the chance of a gain, from the fit's posterior.

The profit change is stated twice: raw (the posterior as it is) and recalibrated through
its direction's frozen map (cuts and pauses; raises; shifts), which held on a pre-registered
holdout of 74 simulated brands (D698, D699). `holdout` says what that test measured for the
scenario's kind. A brand only ever sees one plan, so later data can't check a scenario.

Every number is computed by code from the fit; nothing in this file comes from an LLM.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from caliper.contracts.forecast import Window

SCENARIOS_VERSION = "1"


class Statement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    median: float | None = Field(
        None,
        description="raw: the draws' median; recalibrated: the draws' quantile at the map's "
        "0.5, the centre the recalibrated ranges sit around (not judged on its own; the "
        "ranges were)",
    )
    ranges: dict[str, list[float] | None] = Field(
        description="Central ranges by level ('0.5', '0.8', '0.9'): [low, high] in currency. "
        "None where the recalibrated range reaches past the posterior's draws"
    )
    chance_gain: float = Field(description="Chance the scenario gains profit")


class ProfitChange(BaseModel):
    """KPI value gained less spend added, over the plan's weeks and their carryover."""

    model_config = ConfigDict(extra="forbid")

    mean: float
    median: float
    raw: Statement = Field(description="The posterior's own numbers")
    recalibrated: Statement = Field(
        description="Through the direction's frozen map (D697-D699): the numbers to read"
    )


class KpiChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    median: float = Field(description="KPI units over the plan's weeks and carryover")
    ranges: dict[str, list[float]] = Field(
        description="Raw posterior ranges by level ('0.8', '0.9'), not recalibrated"
    )


class HoldoutMeasure(BaseModel):
    """How often such statements held the truth on D699's holdout (simulated brands)."""

    model_config = ConfigDict(extra="forbid")

    measured_on: Literal["kind", "direction"] = Field(
        description="kind: this kind and size's own rows; direction: all the holdout's rows "
        "in the scenario's direction (a size the holdout didn't test)"
    )
    rows: int
    recalibrated_cover: dict[str, float] = Field(description="Share held, by level")
    raw_cover: dict[str, float]
    kpi_raw_cover90: float = Field(description="The KPI change's raw 90% range, share held")


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Stable id, e.g. total.x0.8, pause.meta, shift.meta.tiktok.0.2")
    name: str = Field(description="In plain words")
    kind: Literal["total", "pause", "shift"]
    request: dict[str, str | float] = Field(
        description="As asked: factor; channel; from, to, share"
    )
    direction: Literal["down", "up", "flat"] = Field(
        description="The holdout's group: down (cuts, pauses), up (raises), flat (shifts)"
    )
    size: Literal["tested", "between_tested", "untested"] = Field(
        description="tested: a kind and size the holdout scored (totals x0.8, 0.9, 1.1, "
        "1.25; pauses; 20% shifts); between_tested: a cut between x0.8 and x0.9 or a raise "
        "between x1.1 and x1.25; untested: other"
    )
    multipliers: dict[str, float] = Field(
        description="Channels the scenario changes, x their planned spend; others unchanged"
    )
    spend_change: float = Field(description="Spend added over the plan's weeks (currency)")
    spend_change_pct: float = Field(description="As % of planned spend")
    kpi_change: KpiChange
    profit_change: ProfitChange | None = Field(
        description="None when the KPI has no value per unit"
    )
    holdout: HoldoutMeasure
    notes: list[str]


class ScenarioSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenarios_version: str = SCENARIOS_VERSION
    scenario_run_id: str | None = Field(None, description="The recorded `scenario` run")
    data_end: str
    kpi: str
    kpi_is_revenue: bool
    valued: bool = Field(description="Whether the KPI has a value, so profit can be stated")
    currency: str | None = None
    fit_run_id: str
    advice_run_id: str
    fit_converged: bool | None
    window: Window = Field(description="The plan's weeks plus the carryover weeks counted")
    plan_weeks: int
    carryover_weeks: int
    planned_spend: dict[str, float] = Field(
        description="Today's plan over the plan's weeks, by channel (currency)"
    )
    scenarios: list[Scenario]
    method: dict[str, str]
    caveats: list[str]
