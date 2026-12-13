"""Spec ensembles: several model specs fitted to the same data, compared by
out-of-sample prediction and combined (brief sections 3 and 6.3, "robust").

Plain English:

- **elpd (expected log predictive density)**: how well a model predicts data
  it did not see, as a log probability summed over observations. Higher is
  better. Differences of a few units are noise; compare them with their
  standard error (`se_diff`).
- **PSIS-LOO**: estimates elpd by leaving each observation out in turn,
  without refitting (Pareto-smoothed importance sampling).
- **k-hat**: the reliability of that estimate per observation. Above the
  threshold (0.7 for 4,000 draws) the observation's elpd can't be trusted,
  and a model with many such observations may look better than it is.
- **Observation**: what "one left-out data point" means. `cell` is one geo in
  one period. `period` leaves out all geos in a period (or a block of
  periods) together, which is stricter for time series: with `cell`,
  neighbouring periods and the other geos in the same period still inform
  the prediction, so elpd is optimistic about forecasting.
- **Exact LFO (leave-future-out)**: refit on the periods before a cut-off and
  score the next few periods. The honest forecasting check, one fit per
  cut-off.
- **Stacking**: weights for the specs chosen so that the weighted mixture of
  their predictions does best out of sample (Yao et al. 2018). It can spread
  weight over specs that are each right about different parts of the data,
  and it gives no weight to a spec that adds nothing.
- **Pseudo-BMA / pseudo-BMA+**: weights proportional to exp(elpd), without
  and with a Bayesian bootstrap that accounts for the uncertainty in elpd.
  They tend to put nearly all weight on one spec.
- **Stacked estimate**: an ROI (or other quantity) from the mixture of the
  specs' posteriors, each spec weighted by its stacking weight.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from caliper.contracts.run import Estimate
from caliper.contracts.spec import ModelSpec

EnsembleMethod = Literal["stacking", "pseudo_bma", "pseudo_bma_plus"]
Criterion = Literal["psis_loo", "exact_lfo"]
Observation = Literal["cell", "period", "geo"]


class KhatCounts(BaseModel):
    good: int = Field(ge=0, description="k-hat at or below the threshold: reliable")
    bad: int = Field(ge=0, description="threshold < k-hat <= 1: unreliable")
    very_bad: int = Field(ge=0, description="k-hat above 1, or a tail that couldn't be fitted")


class EnsembleWarning(BaseModel):
    code: str = Field(description="Stable code, e.g. W_KHAT_HIGH, W_TIME_SERIES_OPTIMISTIC")
    message: str
    member: str | None = Field(default=None, description="The spec it concerns, if one")


class EnsembleMember(BaseModel):
    """One spec in the ensemble, with its out-of-sample score and weight."""

    name: str
    spec: ModelSpec | None = None
    spec_hash: str | None = None
    engine: str | None = None
    weight: float = Field(ge=0, le=1)
    rank: int = Field(ge=0, description="0 is the best elpd")
    elpd: float
    se_elpd: float = Field(ge=0)
    p_loo: float = Field(description="Effective number of parameters")
    looic: float = Field(description="-2 * elpd (deviance scale)")
    elpd_diff: float = Field(le=0, description="elpd minus the best spec's elpd")
    se_diff: float = Field(ge=0)
    p_worse: float | None = Field(
        default=None,
        description="Normal-approximation probability that this spec predicts worse than the "
        "best one (None for the best)",
    )
    n_samples: int = Field(ge=1)
    khat_threshold: float | None = Field(
        default=None, description="k-hat above this is unreliable (None for exact LFO: no k-hat)"
    )
    khat_max: float | None = Field(
        default=None, description="Largest k-hat; None when it is infinite (an unfittable tail)"
    )
    khat_counts: KhatCounts


class StackingFit(BaseModel):
    """How well the stacking optimiser solved its problem."""

    log_score: float = Field(description="sum_i log sum_k w_k exp(elpd_ik) at the weights")
    kkt_residual: float = Field(ge=0, description="Optimality-condition residual (0 = optimal)")
    converged: bool


class EnsembleResult(BaseModel):
    """Weights over a set of specs, their LOO scores, warnings and stacked estimates."""

    ensemble_version: Literal["1"] = "1"
    method: EnsembleMethod
    criterion: Criterion = Field(
        default="psis_loo",
        description="psis_loo: leave-one-out without refitting; exact_lfo: refit on the past, "
        "score the next periods",
    )
    observation: Observation
    block_length: int = Field(
        default=1, ge=1, description="Periods per left-out block (observation='period')"
    )
    n_observations: int = Field(ge=1)
    members: list[EnsembleMember] = Field(min_length=1)
    stacking: StackingFit | None = None
    estimates: list[Estimate] = Field(
        default_factory=list,
        description="Stacked (weighted-mixture) estimates per channel and metric, for channels "
        "every member has",
    )
    warnings: list[EnsembleWarning] = Field(default_factory=list)
