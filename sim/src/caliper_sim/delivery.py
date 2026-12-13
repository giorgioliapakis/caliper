"""From a world's channel-level media to what an ad platform reports.

The world says how much a channel spent per geo per day. A platform reports
that spend split across campaigns, in the account's currency and timezone,
with chaos applied (late data, restatements, sparse and unknown geos). Geo
exclusions on campaigns become interventions on the world, so the world stays
the single source of truth for totals: summing a clean platform report over
campaigns and geos gives back the world's spend to the cent.

All money is handled in integer cents of the account currency, and campaign
splits use largest-remainder rounding so nothing is lost or invented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from caliper.contracts import Intervention, WorldConfig
from caliper_sim.chaos import Chaos, int_hash, unit_hash
from caliper_sim.fx import rate, utc_offset_hours
from caliper_sim.worlds import NATIONAL_GEO_ID, World

#: Share of final delivery already reported, by days since the day ended (late data).
LATE_COMPLETENESS = (0.55, 0.8, 0.92, 0.97, 0.99, 0.995, 0.999)


#: Delivery geo codes that aren't an index into the config's geos.
UNKNOWN_ROW = -1  # the platform couldn't place the user
NATIONAL_ROW = -2  # a national-only channel: a country-level row


def to_cents(x: np.ndarray | float) -> np.ndarray:
    """Round money to integer cents, half up. Used everywhere money is rounded."""
    return np.floor(np.asarray(x, dtype=np.float64) * 100 + 0.5).astype(np.int64)


@dataclass
class Cube:
    """A world's media as dense arrays [day, geo, channel], over the config's geos.

    National-only channels (`has_geo=False`) have their media under the geo id
    `NATIONAL`; that lands in `national` ([day, channel] arrays keyed like the
    geo arrays) and is zero on the geo axis, so `total(...)` is the channel's
    whole delivery either way."""

    start: date
    geo_ids: list[str]
    channel_ids: list[str]
    spend: np.ndarray
    impressions: np.ndarray
    clicks: np.ndarray
    national: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_days(self) -> int:
        return self.spend.shape[0]

    def day(self, i: int) -> date:
        return self.start + timedelta(days=int(i))

    def total(self, channel_id: str, metric: str = "spend") -> np.ndarray:
        """Daily delivery of one channel, over geos and the national row."""
        c = self.channel_ids.index(channel_id)
        out = getattr(self, metric)[:, :, c].sum(axis=1)
        if metric in self.national:
            out = out + self.national[metric][:, c]
        return out

    @classmethod
    def from_world(cls, world: World) -> Cube:
        cfg = world.config
        geo_ids = [g.geo_id for g in cfg.geos]
        ch_ids = [c.channel_id for c in cfg.channels]
        shape = (cfg.n_days, len(geo_ids), len(ch_ids))
        out = {k: np.zeros(shape) for k in ("spend", "impressions", "clicks")}
        national = {k: np.zeros((cfg.n_days, len(ch_ids))) for k in out}
        t = world.media
        if t.num_rows:
            days = pc.days_between(pa.scalar(cfg.start_date, pa.date32()), t["date"])
            d = days.to_numpy(zero_copy_only=False).astype(np.int64)
            nat = pc.equal(t["geo_id"], NATIONAL_GEO_ID).to_numpy(zero_copy_only=False)
            g = pc.index_in(t["geo_id"], value_set=pa.array(geo_ids)).to_numpy(zero_copy_only=False)
            c = pc.index_in(t["channel_id"], value_set=pa.array(ch_ids)).to_numpy(
                zero_copy_only=False
            )
            in_range = (d >= 0) & (d < cfg.n_days) & ~np.isnan(c.astype(float))
            ok = in_range & ~np.isnan(g.astype(float))
            on = in_range & nat
            dd, gg, cc = d[ok], g[ok].astype(np.int64), c[ok].astype(np.int64)
            dn, cn = d[on], c[on].astype(np.int64)
            for k in out:
                vals = t[k].to_numpy(zero_copy_only=False).astype(np.float64)
                np.add.at(out[k], (dd, gg, cc), vals[ok])
                np.add.at(national[k], (dn, cn), vals[on])
        return cls(cfg.start_date, geo_ids, ch_ids, **out, national=national)


@dataclass
class Campaign:
    id: str
    name: str
    channel_id: str
    automated: bool
    created_on: date
    share: float | None = None  # set for campaigns created mid-history (chaos.new_campaigns)
    extra: dict[str, object] = field(default_factory=dict)


@dataclass
class ExclusionSpan:
    campaign_id: str
    geo_id: str
    start_day: int
    end_day: int | None = None  # exclusive; None while still excluded


@dataclass
class Delivery:
    """Reported rows, one per day, geo and campaign."""

    day: np.ndarray
    geo: np.ndarray  # index into the config's geos, or UNKNOWN_ROW / NATIONAL_ROW
    campaign: np.ndarray  # index into the platform's campaign list
    spend_cents: np.ndarray
    impressions: np.ndarray
    clicks: np.ndarray

    def __len__(self) -> int:
        return len(self.day)

    def select(self, mask: np.ndarray) -> Delivery:
        return Delivery(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))


def allocate(total: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Split non-negative integer totals [..., ] by weights [..., n_k] with largest
    remainder, so each split sums exactly to its total."""
    total = np.asarray(total, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    s = w.sum(axis=-1, keepdims=True)
    k = w.shape[-1]
    w = np.where(s > 0, w / np.where(s > 0, s, 1), 1.0 / k)
    raw = total[..., None] * w
    fl = np.floor(raw).astype(np.int64)
    rem = total - fl.sum(axis=-1)
    order = np.argsort(-(raw - fl), axis=-1, kind="stable")
    ranks = np.argsort(order, axis=-1, kind="stable")
    return fl + (ranks < rem[..., None])


def shift_timezone(x: np.ndarray, delta_hours: float) -> np.ndarray:
    """Re-cut integer daily amounts [n_d, ...] into days `delta_hours` ahead of
    (positive) or behind (negative) the world's timezone. Amounts that fall
    outside the world's date range are dropped."""
    if delta_hours == 0:
        return x
    frac = min(abs(delta_hours), 24) / 24
    moved = np.floor(x * frac + 0.5).astype(np.int64)
    stay = x - moved
    out = stay.copy()
    if delta_hours < 0:  # account is behind: early world hours belong to the previous account day
        out[:-1] += moved[1:]
    else:  # account is ahead: late world hours belong to the next account day
        out[1:] += moved[:-1]
    return out


def campaign_weights(
    world_id: str, platform: str, campaigns: list[Campaign], geo_ids: list[str]
) -> np.ndarray:
    """Stable per-geo split [n_k, n_g] for campaigns that existed from the start."""
    k = len(campaigns)
    w = np.zeros((k, len(geo_ids)))
    for i, c in enumerate(campaigns):
        base = 0.5 + unit_hash(world_id, platform, c.id)
        for j, g in enumerate(geo_ids):
            w[i, j] = base * (0.8 + 0.4 * unit_hash(world_id, platform, c.id, g))
    return w / w.sum(axis=0, keepdims=True)


@dataclass
class ChannelPlan:
    """Effective campaign weights for one channel over the world's days."""

    campaign_idx: list[int]  # into the platform campaign list
    base: np.ndarray  # [n_d, n_g, n_k] share of channel delivery per campaign
    excluded: np.ndarray  # [n_d, n_g, n_k] bool
    leak: np.ndarray  # [n_d, n_g, n_k] fraction delivered despite the exclusion

    @property
    def effective(self) -> np.ndarray:
        return self.base * np.where(self.excluded, self.leak, 1.0)


def plan_channel(
    cfg: WorldConfig,
    platform: str,
    channel_id: str,
    campaigns: list[Campaign],
    spans: list[ExclusionSpan],
    chaos: Chaos,
) -> ChannelPlan:
    geo_ids = [g.geo_id for g in cfg.geos]
    gidx = {g: i for i, g in enumerate(geo_ids)}
    n_d, n_g = cfg.n_days, len(geo_ids)
    idx = [i for i, c in enumerate(campaigns) if c.channel_id == channel_id]
    mine = [campaigns[i] for i in idx]
    n_k = len(mine)
    originals = [j for j, c in enumerate(mine) if c.share is None]
    base = np.zeros((n_d, n_g, n_k))
    new_share = np.zeros(n_d)
    for j, c in enumerate(mine):
        if c.share is not None:
            start = max(0, (c.created_on - cfg.start_date).days)
            base[start:, :, j] = c.share
            new_share[start:] += c.share
    w = campaign_weights(cfg.world_id, platform, [mine[j] for j in originals], geo_ids)
    for n, j in enumerate(originals):
        base[:, :, j] = w[n][None, :] * (1 - new_share)[:, None]

    excluded = np.zeros((n_d, n_g, n_k), dtype=bool)
    leak = np.zeros((n_d, n_g, n_k))
    rules = chaos.all_leak_rules()
    by_id = {c.id: j for j, c in enumerate(mine)}
    for s in spans:
        j = by_id.get(s.campaign_id)
        if j is None or s.geo_id not in gidx:
            continue
        lo, hi = max(0, s.start_day), min(n_d, n_d if s.end_day is None else s.end_day)
        if lo >= hi:
            continue
        g = gidx[s.geo_id]
        excluded[lo:hi, g, j] = True
        for r in rules:
            if r.campaigns == "all" or (r.campaigns == "automated") == mine[j].automated:
                a = lo + r.delay_days
                if a < hi:
                    leak[a:hi, g, j] = np.maximum(leak[a:hi, g, j], r.fraction)
        # targeting people *interested in* the locations reaches some excluded users
        for a, b in interest_spans(mine[j], cfg.start_date):
            a, b = max(a, lo), min(b if b is not None else hi, hi)
            if a < b:
                leak[a:b, g, j] = np.maximum(leak[a:b, g, j], chaos.interest_leak_fraction)
    return ChannelPlan(idx, base, excluded, leak)


def interest_spans(c: Campaign, start: date) -> list[tuple[int, int | None]]:
    """Day ranges [a, b) (b None: still) a campaign targets people in *or interested in*
    its locations (`Campaign.extra["interest_spans"]`, Google)."""
    return [(a, b) for a, b in c.extra.get("interest_spans", [])]  # type: ignore[union-attr]


def plan_interventions(
    cfg: WorldConfig, channel_id: str, plan: ChannelPlan, label: str
) -> list[Intervention]:
    """Turn a channel's exclusion state into non-overlapping interventions:
    `spend_multiplier` is the share of delivery from campaigns that honour the
    exclusion's absence, `leak_fraction` the share of the removed delivery that
    still arrives."""
    if not next(c for c in cfg.channels if c.channel_id == channel_id).has_geo:
        return []  # a national channel has no per-geo delivery to exclude (D40)
    kept = (plan.base * ~plan.excluded).sum(axis=2)  # [n_d, n_g]
    leaked = (plan.base * plan.excluded * plan.leak).sum(axis=2)
    any_excl = plan.excluded.any(axis=2)
    geo_ids = [g.geo_id for g in cfg.geos]
    runs: dict[tuple[int, int, float, float], list[str]] = {}
    n_d = kept.shape[0]
    for g, geo in enumerate(geo_ids):
        d = 0
        while d < n_d:
            if not any_excl[d, g]:
                d += 1
                continue
            m, lk = round(float(kept[d, g]), 12), round(float(leaked[d, g]), 12)
            e = d + 1
            while (
                e < n_d
                and any_excl[e, g]
                and round(float(kept[e, g]), 12) == m
                and round(float(leaked[e, g]), 12) == lk
            ):
                e += 1
            lf = 0.0 if m >= 1 else min(1.0, lk / (1 - m))
            runs.setdefault((d, e, m, round(lf, 12)), []).append(geo)
            d = e
    return [
        Intervention(
            channel_id=channel_id,
            geo_ids=geos,
            start_day=s,
            end_day=e,
            spend_multiplier=m,
            leak_fraction=lf,
            label=label,
        )
        for (s, e, m, lf), geos in sorted(runs.items())
    ]


def report(
    cube: Cube,
    cfg: WorldConfig,
    plans: dict[str, ChannelPlan],
    chaos: Chaos,
    *,
    world_currency: str,
    account_currency: str,
    delta_hours: float,
    today: date,
) -> Delivery:
    """Every reportable row up to yesterday (account days before `today`)."""
    today_idx = (today - cfg.start_date).days
    avail = max(0, min(cube.n_days, today_idx))
    cols: dict[str, list[np.ndarray]] = {k: [] for k in Delivery.__dataclass_fields__}
    days = [cube.day(i) for i in range(cube.n_days)]
    fx = np.array([rate(d, world_currency, account_currency) for d in days])
    gi = {g: i for i, g in enumerate(cube.geo_ids)}
    sparse = np.zeros((cube.n_days, len(cube.geo_ids)), dtype=bool)
    for g in chaos.sparse_geos:
        if g in gi:
            sparse[:, gi[g]] = [
                unit_hash(chaos.seed, "sparse", g, d) < chaos.sparse_missing_probability
                for d in range(cube.n_days)
            ]
    scale = np.ones(cube.n_days)
    if chaos.restatement and today < chaos.restatement.restated_on:
        r = chaos.restatement
        lo = (r.start - cfg.start_date).days
        scale[max(0, lo) : max(0, lo + r.days)] *= r.factor
    for lag, completeness in enumerate(LATE_COMPLETENESS[: chaos.late_days], start=1):
        d = today_idx - lag
        if 0 <= d < cube.n_days:
            scale[d] *= completeness

    national_ids = {ch.channel_id for ch in cfg.channels if not ch.has_geo}
    for ch_id, plan in plans.items():
        c = cube.channel_ids.index(ch_id)
        national = ch_id in national_ids
        if national:
            # one country-level row per campaign and day; geo exclusions don't apply
            src = {k: cube.national[k][:, c : c + 1] for k in cube.national}
            eff = plan.base.mean(axis=1, keepdims=True)
        else:
            src = {k: getattr(cube, k)[:, :, c] for k in ("spend", "impressions", "clicks")}
            eff = plan.effective
            eff = np.where(eff.sum(axis=2, keepdims=True) > 0, eff, plan.base)
        money = to_cents(src["spend"] * fx[:, None])
        imps = np.rint(src["impressions"]).astype(np.int64)
        clicks = np.rint(src["clicks"]).astype(np.int64)
        # split each world day into campaigns with that day's weights, then move
        # campaign amounts into account days (D41)
        parts = {
            "spend_cents": shift_timezone(allocate(money, eff), delta_hours),
            "impressions": shift_timezone(allocate(imps, eff), delta_hours),
            "clicks": shift_timezone(allocate(clicks, eff), delta_hours),
        }
        for k, v in parts.items():
            if not np.all(scale == 1):
                v = np.floor(v * scale[:, None, None] + 0.5).astype(np.int64)
            if national:
                parts[k] = v
                continue
            unknown = np.zeros((cube.n_days, v.shape[2]), dtype=np.int64)
            if chaos.unknown_geo_fraction > 0:
                moved = np.floor(v * chaos.unknown_geo_fraction + 0.5).astype(np.int64)
                v = v - moved
                unknown += moved.sum(axis=1)
            if sparse.any():
                moved = v * sparse[:, :, None]
                v = v - moved
                unknown += moved.sum(axis=1)
            parts[k] = np.concatenate([v, unknown[:, None, :]], axis=1)  # geo index n_g = unknown
        n_d, n_g1, n_k = parts["spend_cents"].shape
        d_ix, g_ix, k_ix = np.meshgrid(
            np.arange(n_d), np.arange(n_g1), np.arange(n_k), indexing="ij"
        )
        keep = (d_ix < avail) & ((parts["spend_cents"] > 0) | (parts["impressions"] > 0))
        cols["day"].append(d_ix[keep])
        if national:
            cols["geo"].append(np.full(int(keep.sum()), NATIONAL_ROW, dtype=np.int64))
        else:
            cols["geo"].append(np.where(g_ix[keep] == n_g1 - 1, UNKNOWN_ROW, g_ix[keep]))
        cols["campaign"].append(np.asarray(plan.campaign_idx, dtype=np.int64)[k_ix[keep]])
        for k in parts:
            cols[k].append(parts[k][keep])
    if not cols["day"]:
        empty = np.zeros(0, dtype=np.int64)
        return Delivery(*(empty for _ in Delivery.__dataclass_fields__))
    out = Delivery(*(np.concatenate(cols[f]) for f in Delivery.__dataclass_fields__))
    order = np.lexsort((out.geo, out.campaign, out.day))
    return out.select(order)


def timezone_delta(brand_tz: str, account_tz: str, on: date) -> float:
    return utc_offset_hours(account_tz, on) - utc_offset_hours(brand_tz, on)


def campaign_count(world_id: str, platform: str, channel_id: str) -> int:
    return 2 + int_hash(world_id, platform, channel_id, mod=3)
