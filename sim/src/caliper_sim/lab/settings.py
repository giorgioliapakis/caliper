"""Lab settings: everything a world unit does that isn't the world itself (D211).

Settings are chosen on the dev set and frozen into the evaluation manifest by
hash (`bench/atlas/eval_manifest.json`). `caliper lab run --set eval` refuses
settings whose hash differs from the frozen one, so the evaluation set is
never used to tune them: changing a setting means a new manifest version,
logged in DECISIONS.md, and a full rerun.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Sampler(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chains: int = 4
    warmup: int = 1000
    draws: int = 1000


class Geo(BaseModel):
    """Design and readout settings for the geo tests (caliper.geo, meridian-geox's
    defaults except where noted: fewer candidates, a lower R² bar)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_candidates: int = 5000
    n_placebo_candidates: int = 5000
    min_r2: float = 0.5
    alpha: float = 0.1
    #: well powered: 8 weeks, up to 30% of volume treated
    high_power_days: int = 56
    high_power_share: float = 0.3
    #: under powered: 3 weeks, up to 10% of volume treated
    low_power_days: int = 21
    low_power_share: float = 0.1
    #: days between the end of one test slot and the start of the next one's window
    slot_gap_days: int = 14
    #: the last test ends this many days before the history does
    end_margin_days: int = 7
    #: leaky tests: this share of the removed delivery still reaches the treated geos
    leak_fraction: float = 0.5
    #: contaminated tests: another channel's spend is multiplied by this in the treated
    #: geos from `contamination_start` of the way through the test to its end
    contamination_multiplier: float = 2.0
    contamination_start: float = 0.33


class Calibrated(BaseModel):
    """The `calibrated` arm (D250): refit the core with ROI priors from a programme's tests
    (`caliper.calibration.calibrate`), on the programmes listed (a refit each, so not all
    24 that have tests), in this order: where the time budget binds, the first ones run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    programmes: tuple[str, ...] = (
        "3x_big_clean_high",
        "3x_big_clean_low",
    )
    #: How a test enters the model (D258): `product`, the channel's prior times the
    #: test's likelihood (Bayes); `meridian`, Meridian's replacement prior (D202).
    prior: Literal["product", "meridian"] = "product"

    @field_validator("programmes")
    @classmethod
    def _known(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        from caliper_sim.lab.grid import PROGRAMME_IDS

        bad = [p for p in v if p not in PROGRAMME_IDS or p == "none"]
        if bad:
            raise ValueError(f"not programmes with tests: {bad}")
        return v


class Count(BaseModel):
    """The `count` arm (D251): the core with a count likelihood, on count-KPI worlds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    likelihood: Literal["poisson", "negative_binomial"] = "negative_binomial"


class Time(BaseModel):
    """The in-container time budget (D253). Modal stops a world at one hour and returns
    nothing; inside that, fits of worlds at least `deadline_min_size` geo-weeks x
    channels run in a child process with a deadline, so a fit that can't finish is
    recorded as `too_slow` and the rest of the record (screen, tests, other arms) is
    kept."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    world_budget_s: float = 3300.0
    #: kept free for the experiments and scoring after the main fit
    experiments_reserve_s: float = 240.0
    #: an extra fit starts only if this many times the main fit's time is left
    extra_fit_margin: float = 1.25
    deadline_min_size: int = 50_000


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    settings_version: str = "2"
    sampler: Sampler = Field(default_factory=Sampler)
    #: one shared geometric max lag, in weeks (the core's only adstock)
    max_lag_weeks: int = 8
    #: knots: one per this many weeks (one per week is refused when a channel is national)
    knot_spacing_weeks: int = 4
    screen_iterations: int = 2000
    screen_trials: int = 5
    geo: Geo = Field(default_factory=Geo)
    #: pooled arm: below this many effective draws after reweighting, fall back to a
    #: Gaussian combination for the tested channels
    pooled_min_ess: float = 200.0
    #: "close" for the share-of-channels-close metric
    close: float = 0.25
    calibrated: Calibrated = Field(default_factory=Calibrated)
    count: Count = Field(default_factory=Count)
    time: Time = Field(default_factory=Time)
    #: large-profile worlds: only those with index below this get the extra fits
    #: (calibrated, count); the rest run the main fit only. 0: none do. On the dev pilot
    #: no large world had time left for one inside its hour (D252)
    extra_fits_large_max_index: int = 0

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def settings_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()


DEFAULT = Settings()
