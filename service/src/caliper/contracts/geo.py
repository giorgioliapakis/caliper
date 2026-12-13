"""Geo experiments: design requests, designs and readouts (brief section 6.6).

A geo experiment changes advertising in some regions (the *treatment* geos)
and not in others (the *control* geos), then compares what happened. Caliper
designs them with time-based regression (TBR), as meridian-geox 1.0.1 does,
and reads them out with TBR, classic TBR (matched_markets), trimmed match and,
on request, Caliper's ratio readout.

Plain English:

- **Holdback**: a channel's planned spend is not run in the treatment geos.
  **Go-dark**: a channel that is running is switched off there.
  **Heavy-up**: its spend is increased there.
- **TBR (time-based regression)**: before the test, the treatment geos'
  daily average is predicted from the control geos' daily average by a
  straight line. During the test the line gives the *counterfactual* (what
  the treatment geos would have done anyway); observed minus counterfactual
  is the *lift*.
- **Placebo**: a fake test on geos that weren't treated. The spread of
  placebo "effects" shows how big an effect noise alone produces, which gives
  the confidence interval and p-value.
- **MDE (minimum detectable effect)**: the smallest lift, as a fraction of
  the treatment geos' volume, the design would detect with the requested
  power (chance of detecting it) at the requested alpha (false-alarm rate).
- **A/A test**: the design's "effect" in a period with no test. A p-value
  below alpha means the groups already drift apart, so the design is dropped.
- **R²**: how well the pre-test line predicts held-out pre-test days (1 is a
  perfect prediction; 0 is no better than the average).
- **Ratio readout**: the counterfactual is the treatment geos' pre-test share
  of the control geos' total, times the control total during the test. No
  line is fitted, so noisy daily counts can't flatten it, and its interval
  comes from the same readout on earlier windows where nothing changed
  (DECISIONS D276).
- **Synthetic control (GeoLift)**: a weighted mix of the control geos, weights
  non-negative and summing to one, chosen so the mix tracks the treatment geos
  before the test; during the test the mix is the counterfactual. Its p-value
  and interval come from refitting as if the effect were each candidate value
  and asking how unusual the test days' errors are (conformal inference,
  DECISIONS D430-D439).
- **iROAS (incremental return on ad spend)**: the lift divided by the spend
  change: extra KPI (conversions or revenue) per extra unit of spend.
  meridian-geox reports the same ratio under the name "icpd".
- **CPIC**: cost per incremental conversion, the planning input for
  holdback budgets (1 / iROAS).
- **Confidence interval**: the range the true lift is expected to fall in
  with the stated probability (for example 90%). A one-sided test gives only
  a lower bound for positive effects.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class GeoExperimentType(StrEnum):
    HOLDBACK = "holdback"
    GO_DARK = "go_dark"
    HEAVY_UP = "heavy_up"


class GeoTestType(StrEnum):
    TWO_SIDED = "two_sided"
    ONE_SIDED = "one_sided"


class GeoAssignment(StrEnum):
    STRATIFIED_SAMPLING = "stratified_sampling"
    RANDOM = "random"


class GeoMethod(StrEnum):
    TBR = "tbr"
    TBR_HAC = "tbr_hac"
    CLASSIC_TBR = "classic_tbr"
    TRIMMED_MATCH = "trimmed_match"
    RATIO = "ratio"
    SYNTHETIC_CONTROL = "synthetic_control"
    SYNTHDID = "synthdid"


class GeoCell(BaseModel):
    """One treatment group and what changes in it."""

    experiment_type: GeoExperimentType
    channel_ids: list[str] = Field(
        default_factory=list,
        description="Channels whose spend the test changes. Their spend columns are summed. "
        "Required for go-dark and heavy-up cells (spend sizes the budget and the slope check).",
    )
    cost_per_incremental_conversion: float | None = Field(
        default=None,
        gt=0,
        description="Holdback: expected cost of one incremental conversion, used to size the "
        "budget the test needs (budget = MDE x treated volume x cost).",
    )
    budget: float | None = Field(
        default=None, ge=0, description="Holdback: budget available (a warning if exceeded)"
    )
    budget_pct: float | None = Field(
        default=None,
        description="Go-dark/heavy-up: spend change as a fraction of the treated geos' usual "
        "spend (default -1 for go-dark, +1 for heavy-up). Go-dark: between -1 (all spend "
        "off) and 0.",
    )

    @model_validator(mode="after")
    def _check(self) -> GeoCell:
        t = self.experiment_type
        if t is GeoExperimentType.HOLDBACK:
            if self.cost_per_incremental_conversion is None:
                raise ValueError("a holdback cell needs cost_per_incremental_conversion")
            if self.budget_pct is not None:
                raise ValueError("a holdback cell takes budget, not budget_pct")
            return self
        if not self.channel_ids:
            raise ValueError(f"a {t.value} cell needs channel_ids (whose spend it changes)")
        if self.budget is not None:
            raise ValueError(f"a {t.value} cell takes budget_pct, not budget")
        if t is GeoExperimentType.GO_DARK and not -1 <= (self.budget_pct or -1) <= 0:
            raise ValueError("go_dark budget_pct must be between -1 and 0")
        if t is GeoExperimentType.HEAVY_UP and (self.budget_pct or 0) < 0:
            raise ValueError("heavy_up budget_pct must be >= 0")
        return self


class GeoDesignRequest(BaseModel):
    """What to design. Defaults are meridian-geox 1.0.1's."""

    request_version: Literal["1"] = "1"
    kpi: str = Field(default="conversions", description="Response column (conversions, revenue)")
    cells: list[GeoCell] = Field(min_length=1, max_length=8)
    experiment_duration_days: int = Field(ge=7, le=365)
    alpha: float = Field(default=0.1, gt=0, lt=1, description="False-alarm rate")
    power: float = Field(default=0.8, gt=0, lt=1, description="Chance of detecting the MDE")
    test_type: GeoTestType = GeoTestType.TWO_SIDED
    assignment: GeoAssignment = GeoAssignment.STRATIFIED_SAMPLING
    n_candidates: int = Field(default=100_000, ge=1, le=5_000_000)
    n_ranked_candidates: int = Field(
        default=100, ge=1, description="Candidates with the best R² that get a full MDE"
    )
    design_output_count: int = Field(default=10, ge=1, le=1000)
    num_strata: int = Field(default=4, ge=1, description="Clusters of similar geos (stratified)")
    k_means_iterations: int = Field(default=10, ge=1)
    min_r2: float = Field(default=0.8, gt=0, lt=1)
    slope_tolerance: float = Field(
        default=0.2,
        ge=0,
        description="Go-dark/heavy-up: largest allowed difference in spend-response slope "
        "between treatment and control",
    )
    max_conversions_percent: float = Field(
        default=0.3,
        gt=0,
        lt=0.5,
        description="Largest share of total volume all treatment cells together may hold "
        "(split evenly between cells)",
    )
    max_candidate_generation_retries: int = Field(default=10, ge=1)
    excluded_geos: list[str] = Field(default_factory=list)
    included_control_geos: list[str] = Field(
        default_factory=list, description="Geos that must stay in control"
    )
    excluded_dates: list[date] = Field(default_factory=list)
    exclude_outlier_dates: bool = True
    exclude_geos_no_response: bool = Field(
        default=True, description="Drop geos with spend but no response"
    )
    seed: int = Field(default=42, ge=0)

    @model_validator(mode="after")
    def _check(self) -> GeoDesignRequest:
        if overlap := set(self.excluded_geos) & set(self.included_control_geos):
            raise ValueError(f"geos both excluded and forced into control: {sorted(overlap)}")
        return self


class GeoQualityIssue(BaseModel):
    metric: str
    value: float
    threshold: float | None = None
    message: str


class GeoQualityReport(BaseModel):
    """Data checks run before a design or readout (meridian-geox's quality checks)."""

    issues: list[GeoQualityIssue] = Field(default_factory=list)
    outlier_geos: list[str] = Field(default_factory=list)
    outlier_dates: list[date] = Field(default_factory=list)
    excluded_geos: list[str] = Field(
        default_factory=list, description="Excluded by request or by the checks"
    )
    excluded_dates: list[date] = Field(default_factory=list)


class GeoCellDesign(BaseModel):
    cell: str = Field(description="cell_1, cell_2, ...")
    experiment_type: GeoExperimentType
    channel_ids: list[str] = Field(default_factory=list)
    treatment_geos: list[str]
    mde: float = Field(
        description="Minimum detectable effect as a fraction of the treated geos' volume "
        "(0.05 = 5%)"
    )
    mde_abs: float = Field(
        description="Minimum detectable effect in KPI units, over a test as long as the "
        "experiment, measured on the last experiment-length window of the design data"
    )
    p_value_aa: float = Field(description="A/A test p-value (large is good)")
    r2: float = Field(description="Out-of-sample R² of the pre-test fit")
    budget: float = Field(
        description="Holdback: budget needed to detect the MDE. Go-dark/heavy-up: spend change"
    )
    design_implied_cpic: float = Field(
        description="Cost per incremental conversion at which the budget just reaches the MDE"
    )
    treatment_conversions_pct: float = Field(
        description="Treated share of total volume over the last experiment-length window of "
        "the design data, in percent (0-100), as meridian-geox reports it"
    )
    treatment_geo_count: int


class GeoDesign(BaseModel):
    """One ranked design."""

    design_version: Literal["1"] = "1"
    design_id: str
    rank: int = Field(ge=1)
    max_mde: float = Field(description="Largest MDE across cells (designs are ranked by it)")
    cells: list[GeoCellDesign]
    control_geos: list[str]
    excluded_geos: list[str]
    excluded_dates: list[date] = Field(default_factory=list)
    geo_strata: dict[str, int] | None = Field(
        default=None, description="Stratum (cluster) of each geo, stratified designs only"
    )
    data_start: date = Field(description="First design date; the readout reuses this window")
    data_end: date
    data_hash: str = Field(
        default="",
        description="Hash of the design panel; the readout checks its placebo data against it",
    )
    request: GeoDesignRequest


class GeoDesignSet(BaseModel):
    designs: list[GeoDesign]
    n_candidates: int
    n_scored: int | None = Field(description="Candidates given a full MDE; None if not reported")
    n_passed_r2: int | None = Field(description="Candidates that passed the R² screen")
    n_passed_aa: int | None = Field(description="Candidates that passed the A/A test")
    warnings: list[str] = Field(default_factory=list)
    quality: GeoQualityReport
    engine: str
    data_hash: str


class GeoReadoutRequest(BaseModel):
    """What to read out: a design, the test window and the methods."""

    request_version: Literal["1"] = "1"
    design: GeoDesign
    analysis_start: date
    analysis_end: date
    pretest_end: date | None = Field(
        default=None, description="Last pre-test date; default the day before analysis_start"
    )
    excluded_dates: list[date] = Field(
        default_factory=list,
        description="Days to leave out of the pre-test and test (an outage, a tracking break)",
    )
    alpha: float | None = Field(default=None, gt=0, lt=1, description="Default: the design's")
    test_type: GeoTestType | None = None
    methods: list[GeoMethod] = Field(
        default_factory=lambda: [GeoMethod.TBR, GeoMethod.CLASSIC_TBR, GeoMethod.TRIMMED_MATCH]
    )
    ratio_pretest_days: int | None = Field(
        default=None,
        ge=1,
        description="Ratio readout: the pre-test dates its ratio learns from (the last ones "
        "before the test); default 3 x the design's experiment duration (D276)",
    )
    synth_model: Literal["none", "ridge"] = Field(
        default="none",
        description="Synthetic control readout: GeoLift's model, plain synthetic control "
        "weights ('none', GeoLift's default) or with ridge augmentation ('ridge')",
    )
    synth_fixed_effects: bool = Field(
        default=True, description="Synthetic control readout: remove each geo's pre-test mean"
    )
    synth_pretest_days: int | None = Field(
        default=None,
        ge=3,
        description="Synthetic control readout: the pre-test dates the weights learn from "
        "(the last ones before the test); default all of them, as GeoLift does",
    )
    synth_permutation: Literal["iid", "block"] = Field(
        default="iid",
        description="Synthetic control readout: conformal permutations, 1000 random "
        "reshuffles of the days ('iid', GeoLift's default) or every cyclic shift ('block')",
    )
    n_placebo_candidates: int = Field(default=100_000, ge=10)
    n_top_placebos: int = Field(default=500, ge=10)
    min_placebo_r2: float = Field(default=0.6, gt=-1, lt=1)
    min_placebo_count_warning: int = Field(default=100, ge=1)
    min_placebo_count_error: int = Field(default=10, ge=1)
    exclude_outlier_dates: bool = True

    @model_validator(mode="after")
    def _check(self) -> GeoReadoutRequest:
        if self.analysis_end < self.analysis_start:
            raise ValueError("analysis_end is before analysis_start")
        if self.pretest_end is not None and self.pretest_end >= self.analysis_start:
            raise ValueError("pretest_end must be before analysis_start")
        if not self.methods:
            raise ValueError("at least one method is needed")
        test_type = self.test_type or self.design.request.test_type
        alpha = self.alpha if self.alpha is not None else self.design.request.alpha
        if test_type is GeoTestType.ONE_SIDED and alpha >= 0.5:
            raise ValueError("a one-sided test needs alpha below 0.5")
        return self


class GeoEffect(BaseModel):
    """One readout quantity with its interval."""

    metric: Literal["lift", "percent_lift", "iroas"] = Field(
        description="lift: KPI units over the test; percent_lift: fraction of the "
        "counterfactual (what the treated geos would have done without the test); iroas: "
        "lift per unit of spend change (meridian-geox's 'icpd')"
    )
    estimate: float
    ci_low: float | None = Field(description="None when the interval could not be computed")
    ci_high: float | None = Field(
        description="None when unbounded (one-sided tests) or when the interval could not be "
        "computed"
    )
    ci_level: float
    standard_deviation: float | None = None
    p_value: float | None = None


class GeoCumulativePoint(BaseModel):
    date: date
    estimate: float
    ci_low: float | None
    ci_high: float | None


class GeoMethodReadout(BaseModel):
    method: GeoMethod
    effects: list[GeoEffect]
    covers_all_treatment_geos: bool = Field(
        default=True,
        description="False when the method could only use some treatment geos (trimmed "
        "match with fewer control geos to pair with); it is then left out of the agreement",
    )
    cumulative_lift: list[GeoCumulativePoint] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class GeoAgreement(BaseModel):
    """Do the methods tell the same story about a cell's lift?"""

    methods: list[GeoMethod]
    agree: bool = Field(
        description="True when every two methods' intervals overlap and no two methods "
        "reach opposite conclusions (one sure the effect is positive, another negative)"
    )
    close: bool = Field(
        description="Stricter: every method's estimate also lies inside every other method's "
        "interval"
    )
    max_relative_difference: float = Field(
        description="Largest gap between two methods' lift estimates, relative to the TBR "
        "interval's half-width (for a one-sided interval, the distance from the estimate to "
        "its bound)"
    )
    summary: str = Field(description="Plain English")


class GeoCellReadout(BaseModel):
    cell: str
    experiment_type: GeoExperimentType
    treatment_geos: list[str]
    methods: list[GeoMethodReadout]
    agreement: GeoAgreement | None = Field(default=None, description="None with one method")


class GeoReadout(BaseModel):
    readout_version: Literal["1"] = "1"
    design_id: str
    analysis_start: date
    analysis_end: date
    cells: list[GeoCellReadout]
    n_placebos: int
    warnings: list[str] = Field(default_factory=list)
    quality: GeoQualityReport
    engine: str
    data_hash: str
