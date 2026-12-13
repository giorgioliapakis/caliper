"""Deliberate misbehaviour for a simulated server.

Every setting defaults to "behave". All randomness is a pure function of
`seed` and a counter (request number, date, geo), so a run with the same
chaos and the same request sequence fails in exactly the same places.
"""

from __future__ import annotations

import hashlib
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


def unit_hash(*parts: object) -> float:
    """Deterministic value in [0, 1) from any parts."""
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


def int_hash(*parts: object, mod: int = 2**31) -> int:
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") % mod


class RateLimit(BaseModel):
    """Each request starts a storm with `probability`; a storm rejects `burst`
    consecutive requests (including the one that started it)."""

    probability: float = Field(ge=0, le=1)
    burst: int = Field(default=1, ge=1)
    retry_after_seconds: int = 60


class Outage(BaseModel):
    """Partial outage: a fraction of requests fail with a 5xx-style error."""

    probability: float = Field(ge=0, le=1)
    status: Literal[500, 503] = 503
    scope: Literal["reports", "all"] = "reports"
    fail_async_jobs: bool = Field(
        default=False, description="Async report jobs end in 'Job Failed' (Meta)"
    )


class Restatement(BaseModel):
    """Days `start`..`start+days-1` are first reported scaled by `factor`; when the
    clock reaches `restated_on` they are restated to the true numbers. Must sit
    inside the platform's restatement window (Meta 28 days)."""

    start: date
    days: int = Field(default=7, ge=1)
    factor: float = Field(default=0.8, gt=0)
    restated_on: date


class LeakRule(BaseModel):
    """Delivery that ignores geo exclusions. `fraction` of an excluded campaign's
    normal delivery still reaches the excluded geo, starting `delay_days` after
    the exclusion takes effect."""

    campaigns: Literal["automated", "manual", "all"] = "automated"
    fraction: float = Field(ge=0, le=1)
    delay_days: int = Field(default=0, ge=0)


class NewCampaign(BaseModel):
    """A campaign created mid-test, without the test's exclusions."""

    channel_id: str
    created_on: date
    share: float = Field(gt=0, lt=1, description="Share of the channel's delivery it takes")
    automated: bool = False
    name: str | None = None


class PlatformExperiment(BaseModel):
    """The platform's own test (a Google Ads experiment, a Meta split test) on a channel's
    campaigns, which a geo test running at the same time would conflict with."""

    channel_id: str
    start: date
    end: date
    name: str | None = None
    kind: str = Field(default="SPLIT_TEST", description="Google: SEARCH_CUSTOM, ...")


class CampaignEdit(BaseModel):
    """Someone edits a running campaign: from `on`, its daily budget is x `budget_factor`
    and, if set, its bid strategy changes. Only the settings change; delivery stays the
    world's."""

    channel_id: str
    on: date
    campaign: int = Field(default=0, ge=0, description="Index among the channel's campaigns")
    budget_factor: float = Field(default=1.5, gt=0)
    bid_strategy: str | None = None


class DeliveryDrop(BaseModel):
    """A channel's delivery falls to `factor` of normal in every geo for `days` from
    `start` (a disapproval, a payment failure)."""

    channel_id: str
    start: date
    days: int = Field(default=7, ge=1)
    factor: float = Field(default=0.2, ge=0, lt=1)


class KpiDropout(BaseModel):
    """A KPI source reports zero for some geos for some days (broken tracking)."""

    geo_ids: list[str]
    start: date
    days: int = Field(default=7, ge=1)


class Chaos(BaseModel):
    seed: int = 0
    # transport and auth
    rate_limit: RateLimit | None = None
    outage: Outage | None = None
    token_expires_after_requests: int | None = Field(
        default=None, description="The access token in use expires after N API requests"
    )
    token_revoked_after_requests: int | None = None
    missing_permissions: list[str] = Field(default_factory=list)
    permission_revoked_after_requests: int | None = None
    revoked_permission: str | None = Field(
        default=None, description="Permission/scope removed when the above triggers"
    )
    # data
    restatement: Restatement | None = None
    late_days: int = Field(default=0, ge=0, le=7, description="Last N days arrive incomplete")
    account_currency: str | None = None
    account_timezone: str | None = None
    sparse_geos: list[str] = Field(default_factory=list)
    sparse_missing_probability: float = Field(default=0.7, ge=0, le=1)
    unknown_geo_fraction: float = Field(default=0.0, ge=0, lt=1)
    dma_comscore_switch: date | None = Field(
        default=None, description="Meta: dma breakdown before, comscore_market from this date"
    )
    # delivery
    automated_leak_fraction: float = Field(
        default=0.0, ge=0, le=1, description="Advantage+/PMax/Smart+ leak into excluded geos"
    )
    leak_rules: list[LeakRule] = Field(default_factory=list)
    new_campaigns: list[NewCampaign] = Field(default_factory=list)
    interest_targeting: bool = Field(
        default=False,
        description="Google: campaigns target people in *or interested in* their locations",
    )
    interest_leak_fraction: float = Field(
        default=0.05, ge=0, le=1, description="Excluded delivery that arrives through interest"
    )
    delivery_drops: list[DeliveryDrop] = Field(default_factory=list)
    # account setup
    shared_budget_channels: list[str] = Field(
        default_factory=list, description="Google: these channels' campaigns share one budget"
    )
    portfolio_bidding_channels: list[str] = Field(
        default_factory=list, description="Google: these channels' campaigns share a bid strategy"
    )
    campaign_edits: list[CampaignEdit] = Field(default_factory=list)
    experiments: list[PlatformExperiment] = Field(default_factory=list)
    # studies and jobs
    lift_bias: float = Field(default=1.0, gt=0, description="Meta lift study result / truth")
    async_polls_to_complete: int = Field(default=2, ge=0)
    # KPI sources
    kpi_dropout: KpiDropout | None = None

    def all_leak_rules(self) -> list[LeakRule]:
        rules = list(self.leak_rules)
        if self.automated_leak_fraction > 0:
            rules.append(LeakRule(campaigns="automated", fraction=self.automated_leak_fraction))
        return rules


class ChaosState:
    """Counters that make chaos deterministic for a sequence of requests."""

    def __init__(self, chaos: Chaos | None = None) -> None:
        self.chaos = chaos or Chaos()
        self.requests = 0
        self._storm_left = 0
        self.permission_revoked = False

    def next_request(self) -> int:
        self.requests += 1
        return self.requests

    def rate_limited(self, n: int) -> bool:
        rl = self.chaos.rate_limit
        if rl is None:
            return False
        if self._storm_left > 0:
            self._storm_left -= 1
            return True
        if unit_hash(self.chaos.seed, "rate", n) < rl.probability:
            self._storm_left = rl.burst - 1
            return True
        return False

    def outage(self, n: int, is_report: bool) -> int | None:
        o = self.chaos.outage
        if o is None or (o.scope == "reports" and not is_report):
            return None
        return o.status if unit_hash(self.chaos.seed, "outage", n) < o.probability else None
