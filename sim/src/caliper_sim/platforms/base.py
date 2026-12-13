"""State shared by every simulated ad platform: account, campaigns, geo
exclusions, tokens, chaos counters, and the delivery report."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING

from caliper.contracts import Intervention
from caliper_sim.auth import Token, TokenProblem, TokenStore
from caliper_sim.chaos import Chaos, ChaosState, int_hash
from caliper_sim.delivery import (
    Campaign,
    ChannelPlan,
    Delivery,
    ExclusionSpan,
    campaign_count,
    plan_channel,
    plan_interventions,
    report,
    timezone_delta,
)
from caliper_sim.worlds import NATIONAL_GEO_ID

if TYPE_CHECKING:
    from caliper_sim.env import SimEnv


class Denial(StrEnum):
    """Why a request was refused, before the platform formats its own error."""

    TOKEN_MISSING = "token_missing"
    TOKEN_INVALID = "token_invalid"
    TOKEN_EXPIRED = "token_expired"
    TOKEN_REVOKED = "token_revoked"
    PERMISSION = "permission"
    RATE_LIMIT = "rate_limit"
    OUTAGE = "outage"


_TOKEN_DENIAL = {
    TokenProblem.MISSING: Denial.TOKEN_MISSING,
    TokenProblem.INVALID: Denial.TOKEN_INVALID,
    TokenProblem.EXPIRED: Denial.TOKEN_EXPIRED,
    TokenProblem.REVOKED: Denial.TOKEN_REVOKED,
}


@dataclass
class Refusal:
    denial: Denial
    status: int | None = None  # outage HTTP status
    permission: str | None = None


@dataclass
class Account:
    id: str
    name: str
    currency: str
    timezone: str


#: Automated campaign type per platform.
AUTOMATED_LABEL = {"meta": "Advantage+", "google": "Performance Max", "tiktok": "Smart+"}


class Guarded:
    """Token, scope and chaos checks every simulated API runs before serving."""

    platform: str = ""
    read_scope: str = "read"
    write_scope: str = "write"

    def __init__(self, chaos: Chaos | None = None) -> None:
        self.chaos = chaos or Chaos()
        self.state = ChaosState(self.chaos)
        self.tokens = TokenStore(self.platform, {self.read_scope, self.write_scope})
        for p in self.chaos.missing_permissions:
            self.tokens.default_scopes.discard(p)
        self._fired: set[str] = set()
        self.request_ids = 0

    # auth and chaos ----------------------------------------------------------
    def guard(
        self, access_token: str | None, *, scope: str | None = None, is_report: bool = False
    ) -> tuple[Token | None, Refusal | None]:
        tok, problem = self.tokens.lookup(access_token)
        if problem is not None:
            return tok, Refusal(_TOKEN_DENIAL[problem])
        assert tok is not None
        n = self.state.next_request()
        c = self.chaos
        if (
            c.token_expires_after_requests
            and n > c.token_expires_after_requests
            and "expire" not in self._fired
        ):
            self._fired.add("expire")
            self.tokens.expire(tok.access_token)
            return tok, Refusal(Denial.TOKEN_EXPIRED)
        if (
            c.token_revoked_after_requests
            and n > c.token_revoked_after_requests
            and "revoke" not in self._fired
        ):
            self._fired.add("revoke")
            self.tokens.revoke()
            return tok, Refusal(Denial.TOKEN_REVOKED)
        if (
            c.permission_revoked_after_requests
            and n > c.permission_revoked_after_requests
            and "permission" not in self._fired
        ):
            self._fired.add("permission")
            lost = c.revoked_permission or self.read_scope
            self.tokens.remove_scope(lost)
            self.tokens.default_scopes.discard(lost)
        needed = scope or self.read_scope
        if needed not in tok.scopes or needed in c.missing_permissions:
            return tok, Refusal(Denial.PERMISSION, permission=needed)
        if self.state.rate_limited(n):
            return tok, Refusal(Denial.RATE_LIMIT)
        status = self.state.outage(n, is_report)
        if status is not None:
            return tok, Refusal(Denial.OUTAGE, status=status)
        return tok, None

    def request_id(self) -> str:
        self.request_ids += 1
        return secrets.token_hex(8)


class PlatformCore(Guarded):
    platform: str = ""
    read_scope: str = "read"
    write_scope: str = "write"

    def __init__(self, env: SimEnv, chaos: Chaos | None = None) -> None:
        super().__init__(chaos)
        self.env = env
        cfg = env.config
        setup = env.brand.account(self.platform)
        self.account = Account(
            id=self.make_account_id(),
            name=f"{env.brand.name} {self.platform.title()}",
            currency=self.chaos.account_currency or setup.currency or cfg.currency,
            timezone=self.chaos.account_timezone or setup.timezone or env.brand.timezone,
        )
        self.campaigns: list[Campaign] = self._build_campaigns()
        self.spans: list[ExclusionSpan] = []
        self._cache: tuple[tuple, Delivery] | None = None
        self._apply_drops()

    # structure ---------------------------------------------------------------
    def make_account_id(self) -> str:
        return str(10**9 + int_hash(self.env.config.world_id, self.platform, "account", mod=10**9))

    def campaign_id(self, channel_id: str, n: int) -> str:
        return str(
            10**11 + int_hash(self.env.config.world_id, self.platform, channel_id, n, mod=10**11)
        )

    def campaign_name(self, channel_id: str, n: int, automated: bool) -> str:
        kind = (
            AUTOMATED_LABEL[self.platform]
            if automated
            else ("Prospecting", "Retargeting", "Brand")[(n - 1) % 3]
        )
        return f"{self.env.brand.brand_id} | {channel_id} | {kind} {n:02d}"

    @property
    def channel_ids(self) -> list[str]:
        return [c.channel_id for c in self.env.config.channels if c.platform == self.platform]

    def _build_campaigns(self) -> list[Campaign]:
        cfg = self.env.config
        out: list[Campaign] = []
        for ch in self.channel_ids:
            n = campaign_count(cfg.world_id, self.platform, ch)
            for i in range(n):
                automated = i == 0
                out.append(
                    Campaign(
                        id=self.campaign_id(ch, i),
                        name=self.campaign_name(ch, i, automated),
                        channel_id=ch,
                        automated=automated,
                        created_on=cfg.start_date,
                    )
                )
        for i, nc in enumerate(self.chaos.new_campaigns):
            if nc.channel_id not in self.channel_ids:
                continue
            out.append(
                Campaign(
                    id=self.campaign_id(nc.channel_id, 100 + i),
                    name=nc.name
                    or f"{self.env.brand.brand_id} | {nc.channel_id} | New launch {i + 1:02d}",
                    channel_id=nc.channel_id,
                    automated=nc.automated,
                    created_on=nc.created_on,
                    share=nc.share,
                )
            )
        return out

    def _apply_drops(self) -> None:
        """chaos.delivery_drops: the channel delivers less in every geo for a while."""
        if not self.chaos.delivery_drops:
            return
        cfg = self.env.config
        label = f"{self.platform}:drop"
        self.env.backend.retract(label)
        for d in self.chaos.delivery_drops:
            if d.channel_id not in self.channel_ids:
                continue
            lo = max(0, (d.start - cfg.start_date).days)
            hi = min(cfg.n_days, lo + d.days)
            if lo < hi:
                self.env.backend.apply(
                    Intervention(
                        channel_id=d.channel_id,
                        geo_ids=[NATIONAL_GEO_ID],
                        start_day=lo,
                        end_day=hi,
                        spend_multiplier=d.factor,
                        label=label,
                    )
                )

    # settings ------------------------------------------------------------------
    def settings(self, c: Campaign) -> dict[str, object]:
        """A campaign's daily budget (account currency) and bid strategy today, with
        chaos.campaign_edits applied from their day."""
        ch = next(x for x in self.env.config.channels if x.channel_id == c.channel_id)
        mine = [x for x in self.campaigns if x.channel_id == c.channel_id]
        budget = round(ch.mean_daily_spend * 1.25 / max(len(mine), 1), 2)
        bid = "MAXIMIZE_CONVERSIONS" if c.automated else "LOWEST_COST"
        today = self.env.clock.today
        for e in self.chaos.campaign_edits:
            if (
                e.channel_id == c.channel_id
                and e.campaign < len(mine)
                and mine[e.campaign].id == c.id
                and today >= e.on
            ):
                budget = round(budget * e.budget_factor, 2)
                bid = e.bid_strategy or bid
        return {"daily_budget": budget, "bid_strategy": bid}

    def visible_campaigns(self) -> list[Campaign]:
        today = self.env.clock.today
        return [c for c in self.campaigns if c.created_on <= today]

    def campaign(self, campaign_id: str) -> Campaign | None:
        for c in self.visible_campaigns():
            if c.id == campaign_id:
                return c
        return None

    def campaign_index(self, campaign_id: str) -> int:
        return next(i for i, c in enumerate(self.campaigns) if c.id == campaign_id)

    # exclusions ----------------------------------------------------------------
    def today_index(self) -> int:
        return (self.env.clock.today - self.env.config.start_date).days

    def excluded_geos(self, campaign_id: str) -> list[str]:
        return sorted(
            s.geo_id for s in self.spans if s.campaign_id == campaign_id and s.end_day is None
        )

    def set_exclusions(self, campaign_id: str, geo_ids: set[str]) -> tuple[set[str], set[str]]:
        """Replace a campaign's excluded geos from today on; returns (added, removed)."""
        current = set(self.excluded_geos(campaign_id))
        added, removed = geo_ids - current, current - geo_ids
        today = self.today_index()
        for s in self.spans:
            if s.campaign_id == campaign_id and s.end_day is None and s.geo_id in removed:
                s.end_day = today
        for g in sorted(added):
            self.spans.append(ExclusionSpan(campaign_id, g, today))
        if added or removed:
            self.sync_interventions()
        return added, removed

    def targeting_key(self) -> tuple:
        return tuple(tuple(c.extra.get("interest_spans", ())) for c in self.campaigns)  # type: ignore[arg-type]

    def plans(self) -> dict[str, ChannelPlan]:
        cfg = self.env.config
        return {
            ch: plan_channel(cfg, self.platform, ch, self.campaigns, self.spans, self.chaos)
            for ch in self.channel_ids
        }

    def sync_interventions(self) -> None:
        label = f"{self.platform}:exclusions"
        new = []
        for ch, plan in self.plans().items():
            new.extend(plan_interventions(self.env.config, ch, plan, label))
        self.env.backend.retract(label)
        for i in new:
            self.env.backend.apply(i)

    # reporting -----------------------------------------------------------------
    @property
    def delta_hours(self) -> float:
        return timezone_delta(
            self.env.brand.timezone, self.account.timezone, self.env.config.start_date
        )

    def delivery(self) -> Delivery:
        key = (
            self.env.backend.version,
            len(self.spans),
            tuple((s.campaign_id, s.geo_id, s.start_day, s.end_day) for s in self.spans),
            self.env.clock.today,
            self.targeting_key(),
        )
        if self._cache is None or self._cache[0] != key:
            d = report(
                self.env.cube(),
                self.env.config,
                self.plans(),
                self.chaos,
                world_currency=self.env.config.currency,
                account_currency=self.account.currency,
                delta_hours=self.delta_hours,
                today=self.env.clock.today,
            )
            self._cache = (key, d)
        return self._cache[1]

    def day_date(self, i: int) -> date:
        return self.env.cube().day(i)
