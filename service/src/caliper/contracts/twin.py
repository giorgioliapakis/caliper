"""Brand twin leans: what `caliper-sim twin --fit report` hands `caliper report --twin` (D685).

A brand twin (D680) is a set of simulated brands shaped like one dataset, with known truth.
Fitted with the report's own setup, each twin shows how far the model's ROI lands from the
truth on each channel. D684's pre-registered holdout found that where the twins' median
signed log error leans by more than 0.2, the sign of the model's error on the brand itself
matched about three times in four on simulated brands, better than any twin-free rule
tried. Only the sign is claimed: the twins' error *size* failed its test (D683).

The file is written by code from the twins' fits; nothing in it comes from an LLM, and the
report only copies it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

#: The lean D684 tested: the twins' median signed log error beyond this (about 22%).
LEAN_THRESHOLD = 0.2
#: D684 fitted 4 twins per brand; fewer were never tested.
MIN_TWINS = 4
#: A channel's lean is shown only when this many twins scored it (a product guard, D685:
#: a median of one or two twins is not what D684 tested).
MIN_TWINS_SCORED = 3


def lean_of(median: float | None, twins_scored: int) -> Literal["over", "under", "none"]:
    """D684's lean: the twins' median beyond the threshold, with enough twins scoring it."""
    if median is None or twins_scored < MIN_TWINS_SCORED or abs(median) <= LEAN_THRESHOLD:
        return "none"
    return "over" if median > 0 else "under"


def not_validated_because(setup: str, sampler: str, twins: int, fitted: int) -> list[str]:
    """Why a twin set wasn't built as D684 tested it (empty when it was)."""
    why = []
    if setup != "report":
        why.append(f"the twins were fitted with the {setup!r} setup, not the report's")
    if sampler != "calibrated":
        why.append("the twins were fitted with a quick sampler, not the report's calibrated one")
    if twins < MIN_TWINS:
        why.append(f"{twins} twins were built; the tested design used {MIN_TWINS}")
    elif fitted < MIN_TWINS:
        why.append(
            f"only {fitted} of {twins} twins were fitted; the tested design fitted {MIN_TWINS}"
        )
    return why


class TwinDataset(BaseModel):
    """The dataset the twins copied, as the report checks it against its own load."""

    start: str = Field(description="First complete day (YYYY-MM-DD)")
    n_days: int
    n_geos: int
    channels: list[str] = Field(description="Channel ids, in the shape's order")
    kpi_name: str
    kpi_is_revenue: bool


class TwinChannelLean(BaseModel):
    channel: str
    type: str = Field(description="The channel type the twins drew its truth from")
    type_source: str = Field(description="name, platform, user or default (a guess)")
    twins_scored: int = Field(description="Twins whose fit scored this channel")
    median_signed_log_err: float | None = Field(
        default=None,
        description="Median over twins of log(estimated ROI / true ROI); positive = over-rated",
    )
    lean: Literal["over", "under", "none"] = Field(
        description="over / under when the median is beyond the threshold and enough twins "
        "scored the channel; otherwise none"
    )


class TwinFits(BaseModel):
    twins: int
    fitted: int
    converged: int
    errors: int


class TwinLeans(BaseModel):
    """`twin_leans.json`, written beside the twins' records by `caliper-sim twin --fit report`."""

    twin_leans_version: Literal["1"] = "1"
    evidence: str = Field(default="D684", description="The decision whose holdout backs the leans")
    salt: str = Field(description="The twin set's own salt")
    setup: str = Field(description="The model setup fitted on the twins (the report's: report)")
    sampler: Literal["calibrated", "override"] = Field(
        description="calibrated: the report's 4 chains x 1000 + 1000; override: a quick check"
    )
    lean_threshold: float = LEAN_THRESHOLD
    min_twins_scored: int = MIN_TWINS_SCORED
    dataset: TwinDataset
    described: list[str] = Field(description="What the twins copied, in plain words")
    fits: TwinFits
    channels: list[TwinChannelLean]
    validated: bool = Field(
        description="Built as D684 tested it: the report setup, the calibrated sampler, at "
        f"least {MIN_TWINS} twins built and fitted. When false the report shows no leans; "
        "the file is refused if this doesn't follow from setup, sampler and fits."
    )
    not_validated_because: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> TwinLeans:
        """The file can't claim more than its own numbers: the threshold and guard are
        D684's, each lean follows from its median and twin count, and `validated` from how
        the twins were built (a hand-edited or stale file is refused, not trusted)."""
        if self.lean_threshold != LEAN_THRESHOLD or self.min_twins_scored != MIN_TWINS_SCORED:
            raise ValueError(
                f"lean_threshold must be {LEAN_THRESHOLD} and min_twins_scored "
                f"{MIN_TWINS_SCORED} (the tested design, D684, D685)"
            )
        for c in self.channels:
            want = lean_of(c.median_signed_log_err, c.twins_scored)
            if c.lean != want:
                raise ValueError(
                    f"channel {c.channel!r}: lean {c.lean!r} doesn't follow from its median "
                    f"and twin count (expected {want!r})"
                )
        why = not_validated_because(self.setup, self.sampler, self.fits.twins, self.fits.fitted)
        if self.validated != (not why):
            raise ValueError(
                "validated doesn't follow from how the twins were built"
                + (f" ({'; '.join(why)})" if why else "")
            )
        return self
