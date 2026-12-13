"""Predictions: what `caliper forecast` and `caliper report` write to `predictions.json`
(queue item 8, D693). Dated, falsifiable statements a later dataset can check.

Two kinds, both from the fit's posterior and frozen rules that passed a pre-registered
holdout on simulated brands (D691, D692):

- **KPI forecasts**: the brand's national KPI summed over the 26 weeks a plan covers, under
  today's plan and under the suggested shift, with 80% and 90% ranges. Later data checks
  these directly, for the plan that was actually run.
- **The suggested shift**: its expected change in profit over the plan's weeks and their
  carryover, its range and its chance of a gain. A brand only ever sees one of the two
  worlds (shifted or not), so later data can't check this one on its own: `checkable` is
  false, and its reliability is the simulator's (stated about 94%, came true 84%).

Every number is computed by code from the fit; nothing in this file comes from an LLM.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PREDICTIONS_VERSION = "1"


class Window(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first_day: str = Field(description="First day covered (YYYY-MM-DD)")
    last_day: str = Field(description="Last day covered, inclusive (YYYY-MM-DD)")
    weeks: int


class KpiForecast(BaseModel):
    """The national KPI summed over `window` if the brand runs `plan`."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Stable id, e.g. kpi.today or kpi.suggested")
    plan: Literal["today", "suggested", "as_run"] = Field(
        description="today: today's spend held flat; suggested: the suggested shift; as_run: "
        "the spend that actually ran (made by `caliper check --as-run` from the same fit and "
        "rules, after the fact; never written to predictions.json; D695)"
    )
    window: Window
    kpi: str
    median: float = Field(description="The forecast's centre (posterior median, KPI units)")
    ranges: dict[str, list[float]] = Field(
        description="Central ranges by level ('0.8', '0.9'): [low, high] in KPI units"
    )
    band: Literal["naive_shrunk", "pooled"] = Field(
        description="naive_shrunk: width from the brand's own forecast error (D690); pooled: "
        "one width for every brand, when the history is too short for its own"
    )
    centre: Literal["seasonal", "last4"] = Field(
        description="seasonal: last year's weeks, level-adjusted; last4: the last 4 weeks' "
        "level held flat (under 56 fitted weeks)"
    )
    brand_scale: float | None = Field(
        description="The brand's 4-week-mean forecaster's log error on its own history "
        "(None: too short)"
    )
    spend: dict[str, float] = Field(
        description="Spend by channel over the window that the forecast assumes, to compare with "
        "the spend actually run"
    )
    media_share: float = Field(
        description="Share of the forecast's centre the model puts down to paid media"
    )


class ShiftPrediction(BaseModel):
    """The suggested budget shift's expected profit change, as the re-plan stated it."""

    model_config = ConfigDict(extra="forbid")

    id: str = "shift.suggested"
    window: Window = Field(description="The plan's weeks plus the carryover weeks counted")
    plan_weeks: int
    carryover_weeks: int
    multipliers: dict[str, float] = Field(description="Each channel's spend, x today's plan")
    spend_change: float = Field(description="Spend change over the plan's weeks (currency)")
    currency: str | None
    gain_mean: float = Field(description="Expected profit change (revenue less spend added)")
    gain_median: float
    ranges: dict[str, list[float]] = Field(
        description="Central ranges of the profit change by level ('0.8', '0.9')"
    )
    chance_gain: float = Field(description="The posterior's chance the shift gains profit")
    recalibrated: bool = Field(
        False,
        description="False: the raw posterior numbers (D692: the suggested shift is not "
        "recalibrated; see `reliability`)",
    )
    reliability: dict[str, float | int] | None = Field(
        description="How the shipped re-plan's stated numbers held on simulated brands "
        "(D692): plans, stated_chance_gain, came_true, raw_cover80, raw_cover90. None when "
        "the advice ran with other settings than the measured ones"
    )
    checkable: bool = Field(
        False,
        description="Whether later data alone can check it: no, a brand sees only one of "
        "the two worlds; the KPI forecasts are what later data checks",
    )


class Predictions(BaseModel):
    """predictions.json: what the fit says will happen, written down before it does."""

    model_config = ConfigDict(extra="forbid")

    predictions_version: str = PREDICTIONS_VERSION
    issued_on: str = Field(description="When the predictions were made (YYYY-MM-DD)")
    data_end: str = Field(description="Last day of the data the fit saw (YYYY-MM-DD)")
    brand: str | None = None
    kpi: str
    kpi_is_revenue: bool
    currency: str | None = None
    fit_run_id: str
    advice_run_id: str
    forecast_run_id: str | None = Field(
        None, description="The recorded `forecast` run (replayable); set when written"
    )
    fit_converged: bool | None
    kpi_forecasts: list[KpiForecast]
    shift: ShiftPrediction | None = Field(description="None when the re-plan keeps today's plan")
    method: dict[str, str] = Field(description="Where each rule comes from (D-entries)")
    caveats: list[str]

    @field_validator("kpi_forecasts")
    @classmethod
    def _issued_plans_only(cls, v: list[KpiForecast]) -> list[KpiForecast]:
        if any(k.plan == "as_run" for k in v):
            raise ValueError(
                "an as_run forecast is made by `caliper check --as-run`, never issued in "
                "predictions.json"
            )
        return v


# --- caliper check (D694): later data against predictions.json -----------------------------

LEDGER_VERSION = "1"


class SpendMatch(BaseModel):
    """How the spend actually run over a forecast's window compares with the spend the
    forecast assumed."""

    model_config = ConfigDict(extra="forbid")

    actual: dict[str, float] = Field(description="Spend run by channel over the window")
    assumed: dict[str, float] = Field(description="Spend the forecast assumed by channel")
    unassumed: list[str] = Field(
        description="Channels that spent in the window but the forecast assumed nothing for "
        "(e.g. a channel the fit left out)"
    )
    total_change: float | None = Field(
        description="Total spend run / total assumed - 1 (None when nothing was assumed)"
    )
    mix_distance: float | None = Field(
        description="Half the sum over channels of |share run - share assumed| (0: the same "
        "mix, 1: no channel in common)"
    )
    close: bool = Field(
        description="Total within the stated tolerance and the mix within its tolerance: the "
        "forecast's spend is the spend that ran"
    )


class CheckEntry(BaseModel):
    """One KPI forecast checked against later data."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(description="<forecast run or advice run>/<prediction id>")
    prediction_id: str
    plan: Literal["today", "suggested", "as_run"] = Field(
        description="as_run: the fit's forecast re-made under the spend that ran (D695); its "
        "issued_on is the predictions' (the fit and the rules were fixed then)"
    )
    forecast_run_id: str | None
    advice_run_id: str
    issued_on: str
    window: Window
    kpi: str
    status: Literal["scored", "pending", "incomplete", "not_covered"] = Field(
        description="scored: every region's KPI known on every day of the window; pending: "
        "the data doesn't reach the window's end yet; incomplete: some region-days' KPI "
        "unobserved (never read as zero, D111); not_covered: the data starts after the "
        "window does"
    )
    data_end: str = Field(description="Last complete day of the data checked against")
    observed_share: float | None = Field(
        description="Share of the window's region-days with an observed KPI in the data"
    )
    actual: float | None = Field(description="The national KPI over the window (scored only)")
    median: float
    ranges: dict[str, list[float]]
    held: dict[str, bool] | None = Field(
        description="Whether each stated range ('0.8', '0.9') held the actual (scored only)"
    )
    side: Literal["below", "inside", "above"] | None = Field(
        description="Where the actual fell against the 90% range (scored only)"
    )
    log_error: float | None = Field(description="log(actual / median) (scored only)")
    spend: SpendMatch | None = Field(description="Spend run against spend assumed (when known)")
    plan_ran: bool | None = Field(
        description="True for the one forecast per prediction set whose plan is closest to "
        "the spend run, when that spend is close to it; False for the others; None until "
        "the window's spend is known. The as_run re-forecast is judged on its own: true "
        "unless spend the fit doesn't see (other channels, new regions) moves the total or "
        "mix past the tolerances"
    )
    fit_converged: bool | None
    checked_on: str


class CheckSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scored: int = Field(description="Forecasts scored, whatever the spend")
    plan_ran: int = Field(
        description="Of those, the forecasts that count, at most one per prediction set: the "
        "re-forecast under the spend that ran (as_run) where there is one, else the plan "
        "that ran"
    )
    separate_windows: int = Field(
        description="The most of those forecasts whose windows don't overlap: about how many "
        "separate outcomes the score rests on"
    )
    held: dict[str, int] = Field(description="Of the plan_ran ones, how many each range held")
    pending: int
    incomplete: int
    not_covered: int
    sentence: str


class CheckLedger(BaseModel):
    """checks.json: every forecast checked so far, the latest check of each."""

    model_config = ConfigDict(extra="forbid")

    ledger_version: str = LEDGER_VERSION
    tolerances: dict[str, float] = Field(
        description="When spend counts as the forecast's plan (total_change, mix_distance)"
    )
    entries: list[CheckEntry]
    summary: CheckSummary
