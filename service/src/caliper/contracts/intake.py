"""Intake: what the brand tells us (brief section 6.11).

An agent runs the interview (skill `setup`) and writes the answers to
`context/intake.yaml`. Code validates them, and the readiness report and
measurement plan read them.
"""

from __future__ import annotations

from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, Field


class KPI(BaseModel):
    name: str = Field(description="e.g. revenue, orders, signups")
    is_revenue: bool
    value_per_unit: float | None = Field(
        default=None, description="Revenue or margin per unit if not revenue"
    )
    value_basis: Literal["revenue", "margin", "ltv"] = "revenue"
    source: str = Field(description="Where it comes from: shopify, ga4, stripe, warehouse table...")


class ChannelInfo(BaseModel):
    name: str
    platform: str | None = None
    budget_set_by: Literal["fixed_plan", "follows_sales", "auto_bidding", "agency", "unknown"] = (
        "unknown"
    )
    can_pause: bool = True
    can_hold_out_regions: bool = True
    fixed_budget: bool = Field(
        default=False,
        description="Spend is committed (a contract, a sponsorship, a minimum the business "
        "sets): `caliper report --intake` keeps it at today's level in the budget shift",
    )
    notes: str | None = None


class PastExperiment(BaseModel):
    channel: str
    kind: Literal["geo_holdout", "geo_scale", "platform_lift", "go_dark", "other"]
    period: str
    result: str | None = None


class DataSource(BaseModel):
    name: str
    status: Literal["connected", "available", "elsewhere", "missing"]
    notes: str | None = None


class Goals(BaseModel):
    """What the brand is aiming for and the limits on a budget change (D646).

    `caliper report --intake` gives the limits to the budget shift and compares each
    channel's range with the target. Every field is optional; unset means Caliper's default."""

    target_roi: float | None = Field(
        default=None,
        gt=0,
        description="The return per unit spent a channel should reach, in the report's ROI "
        "units: revenue (or value) per unit spent, or KPI units per unit spent for a count "
        "KPI with no value per unit. 1 is break-even for revenue",
    )
    target_cost_per_kpi: float | None = Field(
        default=None,
        gt=0,
        description="For a KPI that isn't revenue (orders, sign-ups): the most one unit should "
        "cost, in the reporting currency",
    )
    monthly_budget: float | None = Field(
        default=None,
        gt=0,
        description="Total paid spend a month the budget shift may reach, every channel "
        "included (default: today's planned total)",
    )
    max_channel_growth: float = Field(
        default=1.5,
        ge=1,
        description="Most a channel may grow to in one budget shift, as a multiple of today's "
        "plan (Caliper's default 1.5, the limit its confident re-plan was chosen with)",
    )
    min_channel_cut: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Least a channel may be cut to, as a multiple of today's plan (0: it may "
        "stop; default 0.5)",
    )
    notes: str | None = Field(
        default=None, description="Anything else: seasonal targets, who sets them, deadlines"
    )


class Intake(BaseModel):
    intake_version: Literal["1"] = "1"
    brand: str
    experience: Literal["beginner", "intermediate", "advanced"] | None = Field(
        default=None,
        description="How much measurement the person running Caliper knows; agents adapt "
        "their explanations to it",
    )
    business_model: str = Field(description="e.g. DTC ecommerce, subscription app, retail + online")
    kpis: list[KPI] = Field(min_length=1)
    channels: list[ChannelInfo] = Field(min_length=1)
    regions: str = Field(description="Where the brand sells and what geo unit makes sense")
    seasonality: str | None = None
    promotions: str | None = None
    past_experiments: list[PastExperiment] = Field(default_factory=list)
    protected_regions: list[str] = Field(default_factory=list)
    decision_cadence: Literal["weekly", "monthly", "quarterly"] = "monthly"
    approvers: list[str] = Field(
        default_factory=list, description="Emails of people who approve changes"
    )
    data_sources: list[DataSource] = Field(default_factory=list)
    goals: Goals | None = None
    open_questions: list[str] = Field(
        default_factory=list, description="Business questions to answer, in priority order"
    )


def _model_in(annotation: Any) -> type[BaseModel] | None:
    """The model a field holds, directly or inside list[...], X | None and the like."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    if get_origin(annotation) in (list, tuple, set, frozenset, Union, UnionType):
        for arg in get_args(annotation):
            found = _model_in(arg)
            if found is not None:
                return found
    return None


def unknown_keys(raw: Any, model: type[BaseModel] = Intake, prefix: str = "") -> list[str]:
    """Keys in `raw` that `model` doesn't define, as dotted paths (`channels[1].budget`).

    Pydantic ignores unknown keys, so a misspelt answer would silently disappear;
    `caliper plan` reports these as warnings instead."""
    if not isinstance(raw, dict):
        return []
    names = {}
    for name, f in model.model_fields.items():
        names[name] = f
        if f.alias:
            names[f.alias] = f
    out: list[str] = []
    for key, value in raw.items():
        path = f"{prefix}{key}"
        f = names.get(key)
        if f is None:
            out.append(path)
            continue
        sub = _model_in(f.annotation)
        if sub is None:
            continue
        if isinstance(value, dict):
            out += unknown_keys(value, sub, f"{path}.")
        elif isinstance(value, list):
            for i, item in enumerate(value):
                out += unknown_keys(item, sub, f"{path}[{i}].")
    return out
