"""Business-model presets and the scenario-lab sampler (brief 7.6, D181-D184).

Each business model is a family of worlds, not one world: every parameter has a
documented range (`Range`), labelled `sourced` (a public benchmark backs it; see
`SOURCES` and `docs/research/world-realism.md`) or `assumed` (our judgement,
stated as such). A world is drawn from a business model crossed with a data
profile (`DataProfile`: history, geos, channels, spend variation, collinearity,
demand-following, ROI spread, carryover, saturation, tracking breaks, KPI gaps).

    from caliper_sim.worlds import sample, simulate
    s = sample("saas", "typical", seed=7)        # a WorldSample: config + what was drawn
    world = simulate(s.config)

    from caliper_sim.worlds.business import preset
    cfg = preset("saas", seed=0)                 # the "typical" profile, for demos

`sample` is pure Python and deterministic per (business model, profile, seed).
How ROI targets become generator inputs: each channel draws a target ROI from its
channel type's range (narrowed towards the typical value by `roi_spread`). For
revenue KPIs that is `true_roi`. For funnel worlds the target is long-run revenue
per unit of spend (`WorldTruth.long_run`), so `true_roi` (first-stage units per
unit of spend) is the target divided by the value of a first-stage unit (rates
down the funnel times cohort revenue over `long_run_days`) and by the word-of-mouth
multiplier. The baseline level is then set so media make `media_share` of the
first stage. Realised truth lands near the targets; `tests/test_realism.py`
checks it does.

No real company names appear here. Geographies are synthetic markets, or real
countries with rounded populations.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np

from caliper.contracts import WorldConfig

Basis = Literal["sourced", "assumed"]

# --- sources --------------------------------------------------------------------------

#: Citation keys used in ranges. Full notes in docs/research/world-realism.md.
SOURCES: dict[str, str] = {
    "profit_ability_2": "Thinkbox, Ebiquity, EssenceMediacom, Gain Theory: Profit Ability 2 "
    "(UK, 2023/24). Profit ROI per GBP over 24 months; short-term average 1.87, full 4.11.",
    "big_chalk_2024": "Big Chalk via MediaPost (US, 2024): ~200 campaigns, gross profit ROI at "
    "a 30% margin by channel (implied revenue ROAS ~2 linear TV to ~11 streaming audio).",
    "shapiro_2021": "Shapiro, Hitsch, Tuchman (2021), TV Advertising Effectiveness and "
    "Profitability, Econometrica: median TV elasticity 0.014, >80% of brands' TV below "
    "break-even at the margin.",
    "meridian_prior": "Google Meridian default ROI prior LogNormal(0.2, 0.9): median 1.22, "
    "80% between 0.5 and 6.",
    "blake_2015": "Blake, Nosko, Tadelis (2015), Econometrica: brand-keyword ads near-zero "
    "incremental (organic recovers ~99.5% of traffic).",
    "simonov_2018": "Simonov, Nosko, Rao (2018), Marketing Science: brand ads add 1-4% of "
    "clicks without competing bidders.",
    "coviello_2017": "Coviello, Gneezy, Goette (2017): >50% of paid brand traffic lost when "
    "competitors bid.",
    "magna_2025": "Magna global ad forecast (June 2025): digital pure players 73% of ad "
    "spend; traditional media 27%.",
    "wpp_tyny_2025": "WPP Media This Year Next Year (Dec 2025): TV ~15% of global ad revenue, "
    "search ~21%, retail media ~16%.",
    "gartner_cmo_2025": "Gartner CMO Spend Survey 2025: marketing budget 7.7% of revenue, paid "
    "media 30.6% of it (large firms).",
    "saas_barometer_2025": "The SaaS Barometer (2025): B2B SaaS marketing 9-13% of revenue.",
    "gordon_2019": "Gordon, Zettelmeyer, Bhargava, Chapsky (2019), Marketing Science: 15 "
    "Facebook lift studies, checkout lift median ~7%.",
    "gordon_2022": "Gordon, Moakler, Zettelmeyer (2022): 663 Facebook experiments, median "
    "lower-funnel lift 5%.",
    "johnson_2017": "Johnson, Lewis, Nubbemeyer (2017): 432 display experiments, median "
    "conversion lift 8%.",
    "lewis_rao_2015": "Lewis, Rao (2015), QJE: advertising effects small relative to sales "
    "noise; median ROI CI wider than 100 points.",
    "lenny_2023": "Lenny Rachitsky with OpenView and Pendo: freemium self-serve 3-5% good, "
    "6-8% great; free trial 8-12% good, 15-25% great.",
    "revenuecat_2026": "RevenueCat State of Subscription Apps (2025 data): download to paid "
    "within 35 days 2.1% freemium, 10.7% hard paywall; trials mostly 3-9 days.",
    "chartmogul_churn": "ChartMogul: SMB SaaS median monthly logo churn 6.1% under $25 ARPA; "
    "under 3.5% good below $100 ARPA.",
    "benchmarkit_payback": "Benchmarkit (2023-2026): median CAC payback 14-18 months; ~9-11 "
    "months under $5k ACV, 22-24 months for $50k+.",
    "keybanc_payback": "KeyBanc/Sapphire SaaS survey (2022): median CAC payback ~23 months.",
    "ebsta_2024": "Ebsta and Pavilion (2024): median win rate ~21%; sales cycle 84 days for "
    "deals over $100k.",
    "first_page_sage": "First Page Sage via aggregators (2025): MQL to SQL ~13% average, "
    "13-51% by channel.",
    "adjust_att_2025": "Adjust (2025): ATT opt-in ~35% of users shown the prompt.",
    "appsflyer_att": "AppsFlyer (2024): ATT opt-in ~50% among apps that show the prompt.",
    "cpi_aggregators": "AppsFlyer-based aggregators: CPI iOS ~$3.6, Android ~$1.2 (non-game "
    "higher).",
    "robyn_adstock": "Robyn docs: weekly geometric decay TV 0.3-0.8, OOH/print/radio 0.1-0.4, "
    "digital 0-0.3 (anecdotal).",
    "census_ecommerce": "US Census Bureau quarterly retail e-commerce: ~16% of US retail sales "
    "online (2024).",
    "openview_plg_2023": "OpenView Product Benchmarks (2023): free-to-paid conversion for "
    "self-serve freemium products typically 3-5%, few above 10%; activation the main lever.",
}


@dataclass(frozen=True)
class Range:
    """A documented parameter range. `basis` says whether a public benchmark backs it
    (`source` is then a `SOURCES` key) or it is our assumption (`source` says why)."""

    lo: float
    hi: float
    basis: Basis
    source: str = ""
    scale: Literal["linear", "log"] = "linear"
    integer: bool = False

    def __post_init__(self) -> None:
        if not self.lo <= self.hi:
            raise ValueError(f"range {self.lo}..{self.hi} is empty")
        if self.scale == "log" and self.lo <= 0:
            raise ValueError("log ranges need lo > 0")
        if self.basis == "sourced" and not all(k in SOURCES for k in self.source.split("+")):
            raise ValueError(f"unknown source {self.source!r}")

    def at(self, q: float) -> float:
        """The value at quantile `q` in [0, 1] of the range (on its scale)."""
        if self.scale == "log":
            v = math.exp(math.log(self.lo) + q * (math.log(self.hi) - math.log(self.lo)))
        else:
            v = self.lo + q * (self.hi - self.lo)
        if self.integer:
            v = float(min(int(self.hi), max(int(self.lo), math.floor(v + 0.5))))
        return v

    def draw(self, rng: np.random.Generator) -> float:
        return self.at(float(rng.random()))

    @property
    def typical(self) -> float:
        return self.at(0.5)

    def contains(self, x: float, rel_tol: float = 0.0) -> bool:
        return self.lo * (1 - rel_tol) - 1e-12 <= x <= self.hi * (1 + rel_tol) + 1e-12


def _a(lo: float, hi: float, why: str, **kw: Any) -> Range:
    return Range(lo, hi, "assumed", why, **kw)


def _s(lo: float, hi: float, source: str, **kw: Any) -> Range:
    return Range(lo, hi, "sourced", source, **kw)


# --- data profiles ------------------------------------------------------------------------


@dataclass(frozen=True)
class DataProfile:
    """The data side of a scenario: what the brand's history looks like.

    - `history_days`: days of data (6 months to 3 years);
    - `n_geos`: regions (1 to 200; capped by the business model's geography);
    - `n_channels`: paid channels (3 to 15);
    - `spend_variation`: 0 flat always-on spend, 1 heavy flighting;
    - `collinearity`: the largest correlation between digital channels' spend;
    - `demand_following`: share of channels whose spend chases demand (confounding);
    - `demand_elasticity`: how hard they chase it;
    - `roi_spread`: 0 every channel at its type's typical ROI, 1 anywhere in its range;
    - `carryover`, `saturation`: multipliers on half-lives and half-saturation points;
    - `tracking_breaks`: KPI tracking changes (reported KPI shifts 5-30%);
    - `kpi_gaps`: tracking gaps (1-14 days in a few geos, unobserved)."""

    name: str
    history_days: Range = _a(182, 1095, "brief 7.6: 6 months to 3 years", integer=True)
    n_geos: Range = _a(1, 200, "brief 7.6: 1 to 200 regions", scale="log", integer=True)
    n_channels: Range = _a(3, 15, "brief 7.6", integer=True)
    spend_variation: Range = _a(0.05, 1.0, "lab dimension")
    collinearity: Range = _a(0.0, 0.95, "lab dimension")
    demand_following: Range = _a(0.0, 1.0, "lab dimension")
    demand_elasticity: Range = _a(0.5, 2.0, "lab dimension")
    roi_spread: Range = _a(0.0, 1.0, "lab dimension")
    carryover: Range = _a(0.5, 2.0, "lab dimension", scale="log")
    saturation: Range = _a(0.5, 2.0, "lab dimension", scale="log")
    tracking_breaks: Range = _a(0, 2, "lab dimension", integer=True)
    kpi_gaps: Range = _a(0, 3, "lab dimension", integer=True)

    def narrowed(self, name: str, **ranges: tuple[float, float]) -> DataProfile:
        out = {}
        for k, (lo, hi) in ranges.items():
            r: Range = getattr(self, k)
            out[k] = Range(lo, hi, r.basis, r.source, r.scale, r.integer)
        return DataProfile(name=name, **{**self._fields(), **out})

    def _fields(self) -> dict[str, Range]:
        return {k: v for k, v in self.__dict__.items() if k != "name"}


_ANY = DataProfile("any")

PROFILES: dict[str, DataProfile] = {
    "any": _ANY,
    "typical": _ANY.narrowed(
        "typical",
        history_days=(365, 1095),
        n_geos=(10, 60),
        n_channels=(4, 8),
        spend_variation=(0.3, 0.7),
        collinearity=(0.0, 0.5),
        demand_following=(0.0, 0.3),
        roi_spread=(0.3, 0.7),
        tracking_breaks=(0, 1),
        kpi_gaps=(0, 1),
    ),
    "clean": _ANY.narrowed(
        "clean",
        history_days=(730, 1095),
        n_geos=(30, 120),
        n_channels=(3, 6),
        spend_variation=(0.6, 1.0),
        collinearity=(0.0, 0.2),
        demand_following=(0.0, 0.0),
        tracking_breaks=(0, 0),
        kpi_gaps=(0, 0),
    ),
    "small": _ANY.narrowed("small", history_days=(182, 400), n_geos=(1, 10), n_channels=(3, 5)),
    "large": _ANY.narrowed("large", history_days=(730, 1095), n_geos=(60, 200), n_channels=(8, 15)),
    "hard": _ANY.narrowed(
        "hard",
        history_days=(182, 365),
        n_geos=(1, 20),
        spend_variation=(0.05, 0.3),
        collinearity=(0.7, 0.95),
        demand_following=(0.5, 1.0),
        demand_elasticity=(1.0, 2.0),
        tracking_breaks=(1, 2),
        kpi_gaps=(2, 3),
    ),
}

# --- channel types ------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelType:
    """A kind of media. `roi` is revenue per unit of spend for revenue KPIs; business
    models with funnels override it with long-run revenue ROI. Half-lives are daily."""

    key: str
    platforms: tuple[str, ...]
    roi: Range
    half_life_days: Range
    cpm: Range
    ctr: float = 0.0
    has_geo: bool = True
    policy: str = "calendar"
    saturation: str = "hill"
    half_sat: Range = _a(0.6, 1.8, "curvature, generic")
    offline: bool = False


_HL_DIGITAL = _s(0.5, 4.0, "robyn_adstock")  # weekly decay 0-0.3, as daily half-lives
_HL_VIDEO = _s(2.0, 10.0, "robyn_adstock")
_HL_TV = _s(4.0, 21.0, "robyn_adstock")  # weekly decay 0.3-0.8
_HL_OFFLINE = _s(2.0, 8.0, "robyn_adstock")

CHANNEL_TYPES: dict[str, ChannelType] = {
    t.key: t
    for t in (
        ChannelType(
            "linear_tv",
            ("offline",),
            _s(0.3, 4.0, "shapiro_2021+big_chalk_2024+profit_ability_2"),
            _HL_TV,
            _a(15, 40, "national TV CPMs"),
            has_geo=False,
            policy="random_flights",
            half_sat=_a(0.8, 2.0, "TV saturates late"),
            offline=True,
        ),
        ChannelType(
            "online_video",
            ("google",),
            _s(0.5, 7.0, "big_chalk_2024+profit_ability_2"),
            _HL_VIDEO,
            _a(8, 25, "video CPMs"),
            ctr=0.002,
            policy="random_flights",
        ),
        ChannelType(
            "paid_social",
            ("meta", "tiktok", "snap", "pinterest", "reddit"),
            _s(0.5, 8.0, "big_chalk_2024+profit_ability_2+meridian_prior"),
            _HL_DIGITAL,
            _a(5, 15, "social CPMs"),
            ctr=0.009,
        ),
        ChannelType(
            "generic_search",
            ("google", "microsoft"),
            _s(0.8, 10.0, "profit_ability_2+meridian_prior"),
            _a(0.5, 2.0, "search acts within days"),
            _a(20, 60, "CPC x CTR"),
            ctr=0.045,
            policy="demand_following",
            saturation="michaelis_menten",
        ),
        ChannelType(
            "brand_search",
            ("google",),
            _s(0.05, 1.5, "blake_2015+simonov_2018+coviello_2017"),
            _a(0.5, 1.0, "search acts within days"),
            _a(30, 80, "brand CPC x CTR"),
            ctr=0.12,
            policy="demand_following",
            saturation="michaelis_menten",
        ),
        ChannelType(
            "display",
            ("google",),
            _s(0.2, 8.0, "big_chalk_2024"),
            _HL_DIGITAL,
            _a(2, 6, "display CPMs"),
            ctr=0.002,
        ),
        ChannelType(
            "ooh",
            ("offline",),
            _a(0.3, 4.0, "no public absolute OOH ROI; Profit Ability 2 gives OOH 3.1% of profit"),
            _HL_OFFLINE,
            _a(3, 10, "OOH CPMs"),
            has_geo=False,
            policy="random_flights",
            saturation="tanh",
            offline=True,
        ),
        ChannelType(
            "audio",
            ("offline",),
            _s(0.5, 11.0, "big_chalk_2024+profit_ability_2"),
            _HL_OFFLINE,
            _a(5, 20, "audio CPMs"),
            has_geo=False,
            policy="random_flights",
            offline=True,
        ),
        ChannelType(
            "retail_media",
            ("amazon",),
            _s(0.8, 9.0, "big_chalk_2024"),
            _HL_DIGITAL,
            _a(8, 20, "retail media CPMs"),
            ctr=0.006,
            policy="budget_capped",
        ),
        ChannelType(
            "affiliate",
            ("offline",),
            _a(0.5, 5.0, "no public MMM figure for affiliate"),
            _a(0.5, 2.0, "affiliate acts within days"),
            _a(5, 15, "nominal"),
            ctr=0.01,
            policy="demand_following",
        ),
        ChannelType(
            "linkedin",
            ("linkedin",),
            _a(0.3, 5.0, "B2B social; no public MMM figure"),
            _HL_DIGITAL,
            _a(30, 90, "B2B social CPMs"),
            ctr=0.005,
        ),
        ChannelType(
            "app_network",
            ("meta", "google", "tiktok", "snap"),
            _a(0.3, 3.0, "mobile UA; anchored on 6-12 month ROAS goals"),
            _a(0.5, 2.0, "installs follow within days"),
            _a(5, 20, "app install CPMs"),
            ctr=0.01,
        ),
        ChannelType(
            "local_radio",
            ("offline",),
            _a(0.3, 4.0, "no public local-radio ROI"),
            _HL_OFFLINE,
            _a(4, 12, "local radio CPMs"),
            policy="calendar",
            offline=True,
        ),
        ChannelType(
            "local_ooh",
            ("offline",),
            _a(0.3, 4.0, "no public absolute OOH ROI"),
            _HL_OFFLINE,
            _a(3, 10, "OOH CPMs"),
            policy="calendar",
            saturation="tanh",
            offline=True,
        ),
        ChannelType(
            "local_social",
            ("meta",),
            _s(0.5, 8.0, "big_chalk_2024+meridian_prior"),
            _HL_DIGITAL,
            _a(5, 15, "social CPMs"),
            ctr=0.009,
        ),
        ChannelType(
            "delivery_app_ads",
            ("offline",),
            _a(0.5, 6.0, "retail-media-like; no public figure"),
            _HL_DIGITAL,
            _a(8, 20, "nominal"),
            ctr=0.006,
            policy="budget_capped",
        ),
        # PLG (D232): one city's billboards in a single long flight, short activation
        # events (stunts, pop-ups), and light organic social with steady spend.
        ChannelType(
            "city_ooh",
            ("offline",),
            _a(0.2, 3.0, "no public absolute OOH ROI; one city's billboards"),
            _HL_OFFLINE,
            _a(3, 10, "OOH CPMs"),
            policy="flight",
            saturation="tanh",
            half_sat=_a(0.8, 2.0, "a single flight at one level"),
            offline=True,
        ),
        ChannelType(
            "activation_events",
            ("offline",),
            _a(0.2, 3.0, "events and stunts; no public ROI figure"),
            _a(1.0, 5.0, "an event's buzz fades within days"),
            _a(5, 20, "nominal"),
            policy="events",
            half_sat=_a(0.8, 2.0, "events saturate late"),
            offline=True,
        ),
        ChannelType(
            "organic_social",
            ("meta", "tiktok"),
            _a(0.3, 4.0, "boosted organic posts; no public MMM figure"),
            _HL_DIGITAL,
            _a(3, 10, "social CPMs"),
            ctr=0.01,
            policy="steady",
        ),
        ChannelType(
            "supply_acquisition",
            ("meta", "google"),
            _a(0.1, 10.0, "supply-side units; only relative strength matters"),
            _HL_DIGITAL,
            _a(5, 20, "nominal"),
            ctr=0.01,
        ),
    )
}


@dataclass(frozen=True)
class MenuItem:
    """A channel type a business model buys. `weight` is its relative budget weight;
    `roi` overrides the type's range (funnel models: long-run revenue ROI)."""

    type: str
    weight: Range
    required: bool = False
    roi: Range | None = None
    side: Literal["demand", "supply"] = "demand"


# --- business models ---------------------------------------------------------------------


@dataclass(frozen=True)
class BusinessModel:
    """A family of worlds. `params` are this model's own ranges; `build` turns a draw
    into a `WorldConfig`."""

    name: str
    description: str
    kpi: str
    stages: tuple[str, ...]
    geography: Literal["markets", "countries"]
    max_geos: int
    menu: tuple[MenuItem, ...]
    params: Mapping[str, Range]
    build: Callable[[_Draw], dict[str, Any]] = field(repr=False)
    #: Emergent checks: name -> range (see world-realism.md).
    realism: Mapping[str, Range] = field(default_factory=dict)


@dataclass
class _Draw:
    """Everything drawn for one world, handed to the builders."""

    bm: BusinessModel
    rng: np.random.Generator
    knobs: dict[str, float]
    params: dict[str, float]
    seed: int


@dataclass
class WorldSample:
    """A sampled world: the config plus what was drawn (for the atlas to condition on)."""

    config: WorldConfig
    business_model: str
    profile: str
    seed: int
    knobs: dict[str, float]
    params: dict[str, float]
    channel_types: dict[str, str]
    roi_targets: dict[str, float]


def _stable(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


# Countries for global businesses: ISO code and population in millions (UN 2023,
# rounded; the internet-market weighting is ours).
COUNTRIES: tuple[tuple[str, str, float], ...] = (
    ("US", "United States", 335),
    ("IN", "India", 1430),
    ("BR", "Brazil", 216),
    ("ID", "Indonesia", 278),
    ("JP", "Japan", 124),
    ("DE", "Germany", 84),
    ("GB", "United Kingdom", 68),
    ("FR", "France", 68),
    ("MX", "Mexico", 129),
    ("IT", "Italy", 59),
    ("ES", "Spain", 48),
    ("CA", "Canada", 40),
    ("KR", "South Korea", 52),
    ("AU", "Australia", 27),
    ("NL", "Netherlands", 18),
    ("TR", "Turkey", 85),
    ("PL", "Poland", 37),
    ("PH", "Philippines", 117),
    ("VN", "Vietnam", 99),
    ("TH", "Thailand", 72),
    ("AR", "Argentina", 46),
    ("CO", "Colombia", 52),
    ("ZA", "South Africa", 61),
    ("NG", "Nigeria", 224),
    ("EG", "Egypt", 113),
    ("SA", "Saudi Arabia", 37),
    ("AE", "United Arab Emirates", 10),
    ("SE", "Sweden", 10.5),
    ("CH", "Switzerland", 8.8),
    ("BE", "Belgium", 11.7),
    ("AT", "Austria", 9.1),
    ("NO", "Norway", 5.5),
    ("DK", "Denmark", 5.9),
    ("FI", "Finland", 5.6),
    ("IE", "Ireland", 5.2),
    ("PT", "Portugal", 10.4),
    ("CZ", "Czechia", 10.5),
    ("RO", "Romania", 19),
    ("HU", "Hungary", 9.6),
    ("GR", "Greece", 10.3),
    ("IL", "Israel", 9.8),
    ("SG", "Singapore", 5.9),
    ("MY", "Malaysia", 34),
    ("NZ", "New Zealand", 5.2),
    ("CL", "Chile", 20),
    ("PE", "Peru", 34),
    ("PK", "Pakistan", 240),
    ("BD", "Bangladesh", 173),
    ("KE", "Kenya", 55),
    ("MA", "Morocco", 37),
    ("UA", "Ukraine", 37),
    ("TW", "Taiwan", 23.9),
    ("HK", "Hong Kong", 7.5),
    ("SK", "Slovakia", 5.4),
    ("BG", "Bulgaria", 6.4),
    ("HR", "Croatia", 3.9),
    ("RS", "Serbia", 6.6),
    ("LT", "Lithuania", 2.9),
    ("EE", "Estonia", 1.4),
    ("LV", "Latvia", 1.9),
)


def _geos(d: _Draw, n: int) -> list[dict[str, Any]]:
    if d.bm.geography == "countries":
        n = min(n, len(COUNTRIES))
        return [
            {"geo_id": f"{c}-ALL", "name": name, "population": int(pop * 1e6)}
            for c, name, pop in COUNTRIES[:n]
        ]
    if n == 1:
        return [{"geo_id": "US-ALL", "name": "United States", "population": 335_000_000}]
    pops = np.sort(d.rng.lognormal(0.0, 1.0, n))[::-1]
    pops = pops / pops.sum() * 335e6
    return [
        {"geo_id": f"US-M{i + 1:03d}", "name": f"Market {i + 1}", "population": int(max(p, 20_000))}
        for i, p in enumerate(pops)
    ]


def _half_life_decay(hl: float) -> float:
    return float(0.5 ** (1.0 / max(hl, 0.05)))


def _pick_channels(d: _Draw, n: int) -> list[tuple[MenuItem, str, str]]:
    """(menu item, platform, channel id) for `n` channels: required types first, then
    weighted draws without replacement; repeats get a numbered id."""
    menu = list(d.bm.menu)
    chosen = [m for m in menu if m.required]
    rest = [m for m in menu if not m.required]
    while len(chosen) < n:
        if rest:
            w = np.array([m.weight.typical for m in rest])
            i = int(d.rng.choice(len(rest), p=w / w.sum()))
            chosen.append(rest.pop(i))
        else:
            pool = [m for m in menu if m.side == "demand" and m.type != "brand_search"]
            chosen.append(pool[int(d.rng.integers(len(pool)))])
    out, seen = [], {}
    for m in chosen:
        t = CHANNEL_TYPES[m.type]
        plat = t.platforms[int(d.rng.integers(len(t.platforms)))]
        seen[m.type] = seen.get(m.type, 0) + 1
        cid = m.type if seen[m.type] == 1 else f"{m.type}_{seen[m.type]}"
        out.append((m, plat, cid))
    return out


def _roi_target(d: _Draw, r: Range) -> float:
    spread = d.knobs["roi_spread"]
    q = 0.5 + spread * (float(d.rng.random()) - 0.5)
    return r.at(q)


def _channels(
    d: _Draw, budget_per_day: float, first_unit_value: float, wom_mult: float
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, float], list[dict]]:
    """Channel configs, their types, ROI targets and correlation blocks."""
    k = d.knobs
    picks = _pick_channels(d, int(k["n_channels"]))
    weights = np.array([m.weight.draw(d.rng) for m, _, _ in picks])
    shares = weights / weights.sum()
    n_dem = max(0, round(k["demand_following"] * len(picks)))
    chase = set(d.rng.choice(len(picks), size=n_dem, replace=False).tolist()) if n_dem else set()
    channels, types, targets = [], {}, {}
    var = k["spend_variation"]
    for i, ((m, plat, cid), share) in enumerate(zip(picks, shares, strict=True)):
        t = CHANNEL_TYPES[m.type]
        target = _roi_target(d, m.roi or t.roi)
        targets[cid] = target
        types[cid] = m.type
        hl = t.half_life_days.draw(d.rng) * k["carryover"]
        if t.policy == "flight":
            # one flight at one level: the builder sets launch_day and end_day
            policy = {
                "kind": "random_flights",
                "params": {"on_prob": 1.0, "flight_days": 3650.0, "level_sd": 0.0},
            }
        elif t.policy == "events":
            # short irregular spikes: geometric runs of mean 3 days, on with this share
            per_year = float(d.params.get("events_per_year", 6.0))
            policy = {
                "kind": "random_flights",
                "params": {
                    "on_prob": float(np.clip(per_year * 3.0 / 365.0, 0.005, 0.5)),
                    "mean_flight_days": 3.0,
                    "level_sd": 0.5,
                },
            }
        elif t.policy == "steady":
            # low-variance spend: always on, little noise, slow drift
            policy = {
                "kind": "calendar",
                "params": {"burst": 0.0, "noise_sd": 0.03, "persistence": 0.95},
            }
        elif t.policy == "random_flights" or (var > 0.6 and t.policy == "calendar" and t.offline):
            policy = {
                "kind": "random_flights",
                "params": {
                    "on_prob": float(np.clip(1.0 - 0.6 * var, 0.3, 1.0)),
                    "mean_flight_days": float(d.rng.uniform(14, 42)),
                    "level_sd": 0.1 + 0.4 * var,
                },
            }
        elif t.policy == "budget_capped":
            policy = {"kind": "budget_capped", "params": {"cap_multiple": 1.2 + 0.3 * var}}
        elif t.policy == "demand_following" or i in chase:
            policy = {
                "kind": "demand_following",
                "params": {"elasticity": k["demand_elasticity"], "noise_sd": 0.05 + 0.25 * var},
            }
        else:
            policy = {
                "kind": "calendar",
                "params": {"burst": 1.5 * var, "noise_sd": 0.05 + 0.3 * var},
            }
        policy["params"].update(d.params.get("_policy_extra", {}).get(m.type, {}))
        half_sat = t.half_sat.draw(d.rng) * k["saturation"]
        if t.saturation == "michaelis_menten":
            sat = {"family": "michaelis_menten", "params": {"km": half_sat}}
        elif t.saturation == "tanh":
            sat = {"family": "tanh", "params": {"scale": half_sat}}
        else:
            sat = {
                "family": "hill",
                "params": {"half_sat": half_sat, "slope": float(d.rng.uniform(0.8, 2.0))},
            }
        if m.type == "linear_tv":
            adstock = {
                "family": "weibull_pdf",
                "params": {"shape": 1.5, "scale": hl * 1.4},
                "max_lag": int(min(90, max(14, 4 * hl))),
            }
        else:
            adstock = {
                "family": "geometric",
                "params": {"decay": _half_life_decay(hl)},
                "max_lag": 0,
            }
        geo_split = d.params.get("_geo_split", {})
        if geo_split and t.has_geo:
            policy["params"].update(geo_split)
        launch = 0
        if i >= 2 and d.rng.random() < 0.15:
            launch = int(d.rng.uniform(0.1, 0.4) * k["history_days"])
        cpm = t.cpm.draw(d.rng)
        channels.append(
            {
                "channel_id": cid,
                "platform": plat,
                "has_geo": t.has_geo,
                "mean_daily_spend": float(budget_per_day * share),
                "cpm": cpm,
                "ctr": t.ctr,
                "spend_policy": policy,
                "adstock": adstock,
                "saturation": sat,
                "true_roi": float(target / (first_unit_value * wom_mult)),
                "launch_day": launch,
                "side": m.side,
            }
        )
    # Collinearity among digital, always-on channels.
    digital = [
        c["channel_id"]
        for c in channels
        if c["has_geo"] and c["spend_policy"]["kind"] != "random_flights"
    ]
    corr = []
    if len(digital) >= 2 and k["collinearity"] > 0.05:
        n_pair = min(len(digital), 2 + int(k["collinearity"] * 3))
        group = d.rng.choice(digital, size=n_pair, replace=False).tolist()
        corr.append({"channels": group, "rho": float(k["collinearity"])})
    return channels, types, targets, corr


def _baseline_level(
    channels: list[dict],
    media_share: float,
    pop: float,
    spend_share: Range | None = None,
    unit_value: float = 1.0,
) -> float:
    """Per-capita first-stage baseline so planned media make `media_share` of it.

    With `spend_share` (the model's media-spend-to-revenue range), `media_share` is
    first clamped so planned spend / revenue lands inside the range's inner 80%:
    spend / revenue = media_share x spend / media revenue, and low ROI draws would
    otherwise make a brand spend an implausible share of its sales on media.
    `unit_value` is revenue per first-stage unit."""
    demand = [c for c in channels if c["side"] == "demand"]
    media = sum(c["true_roi"] * c["mean_daily_spend"] for c in demand)
    if spend_share is not None:
        spend = sum(c["mean_daily_spend"] for c in demand)
        roi = media * unit_value / spend  # revenue per unit of spend
        lo = spend_share.lo + 0.1 * (spend_share.hi - spend_share.lo)
        hi = spend_share.hi - 0.1 * (spend_share.hi - spend_share.lo)
        media_share = float(np.clip(media_share, lo * roi, min(hi * roi, 0.8)))
    return media * (1 - media_share) / media_share / pop


def _breaks_and_gaps(
    d: _Draw, geos: list[dict], n_days: int, stages: list[str]
) -> tuple[list, list]:
    k = d.knobs
    breaks = []
    for _ in range(int(k["tracking_breaks"])):
        mag = float(d.rng.uniform(0.05, 0.3)) * (1 if d.rng.random() < 0.5 else -1)
        breaks.append(
            {
                "kind": "tracking_change",
                "day": int(d.rng.uniform(0.2, 0.9) * n_days),
                "magnitude": mag,
            }
        )
    gaps = []
    for _ in range(int(k["kpi_gaps"])):
        days = int(d.rng.integers(1, 15))
        start = int(d.rng.integers(0, max(1, n_days - days)))
        m = max(1, min(len(geos), int(d.rng.integers(1, 4))))
        ids = d.rng.choice([g["geo_id"] for g in geos], size=m, replace=False).tolist()
        gaps.append({"start_day": start, "days": days, "geo_ids": ids, "stages": None})
    return breaks, gaps


def _base_config(d: _Draw, geos: list[dict]) -> dict[str, Any]:
    n_days = int(d.knobs["history_days"])
    start = date(2023, 1, 2) + timedelta(days=int(d.rng.integers(0, 365)))
    return {
        "world_version": "2",
        "world_id": f"{d.bm.name}-{d.seed}",
        "seed": d.seed,
        "preset": f"lab:{d.bm.name}",
        "start_date": start,
        "n_days": n_days,
        "kpi_name": d.bm.kpi,
        "currency": "USD",
        "geos": geos,
    }


def _halos(d: _Draw, channels: list[dict], types: dict[str, str]) -> list[dict]:
    targets = [c["channel_id"] for c in channels if types[c["channel_id"]] == "brand_search"]
    sources = [
        c["channel_id"]
        for c in channels
        if types[c["channel_id"]] in ("linear_tv", "online_video", "audio", "ooh", "paid_social")
    ]
    # The drawn (or overridden) `halo_strength` applies to every source-target pair.
    strength = float(d.params["halo_strength"])
    if strength <= 0:
        return []
    return [{"source": s, "target": t, "strength": strength} for t in targets for s in sources]


def _season(d: _Draw) -> dict[str, Any]:
    p = d.params
    return {
        "normalize_geo_multipliers": True,
        "trend_per_year": p.get("trend_per_year", 0.05),
        "weekly_amplitude": p.get("weekly_amplitude", 0.08),
        "yearly_amplitude": p.get("yearly_amplitude", 0.15),
        "noise_sd": p.get("noise_sd", 0.05),
        "geo_heterogeneity": p.get("geo_heterogeneity", 0.2),
    }


def _revenue_stage(
    name: str, value: float, early: float | None, churn: float | None, lag: int
) -> dict:
    stage: dict[str, Any] = {
        "name": name,
        "kind": "revenue",
        "unit": "currency",
        "value": value,
        "report_lag_days": lag,
    }
    if churn is not None:
        stage["retention"] = {"early_churn": early or 0.0, "monthly_churn": churn}
    return stage


def black_friday(year: int) -> date:
    """The day after the fourth Thursday of November."""
    nov1 = date(year, 11, 1)
    first_thursday = nov1 + timedelta(days=(3 - nov1.weekday()) % 7)
    return first_thursday + timedelta(days=22)


def _ltv(value: float, early: float | None, churn: float | None, horizon: int) -> float:
    """Revenue per paying unit over `horizon` days (matches funnel.rs)."""
    if churn is None:
        return value
    h1, h2 = math.exp(-1 / 30), (1 - churn) ** (1 / 30.4375)
    w = early or 0.0

    def geo(r: float) -> float:
        return float(horizon) if r >= 1.0 else (1 - r**horizon) / (1 - r)

    return value / 30.4375 * (w * geo(h1) + (1 - w) * geo(h2))


def value_per_unit(cfg: WorldConfig, stage: str) -> float | None:
    """Expected long-run revenue per unit of a count stage, as a company would estimate
    it from its funnel: the rates down to the revenue stage times revenue per paying
    unit over `long_run_days` (word of mouth and direct stage effects left out). None for
    currency stages and funnels without a revenue stage."""
    if cfg.funnel is None:
        return None
    stages = cfg.funnel.stages
    i = next(k for k, s in enumerate(stages) if s.name == stage)
    if stages[i].unit == "currency" or stages[-1].kind != "revenue":
        return None
    rev = stages[-1]
    early = rev.retention.early_churn if rev.retention else None
    churn = rev.retention.monthly_churn if rev.retention else None
    v = _ltv(rev.value, early, churn, max(cfg.funnel.long_run_days, 1))
    for s in stages[i + 1 : -1]:
        v *= s.rate
    return v


# --- builders -----------------------------------------------------------------------------


def _dtc(d: _Draw) -> dict[str, Any]:
    p = d.params
    geos = _geos(d, int(d.knobs["n_geos"]))
    pop = sum(g["population"] for g in geos)
    channels, types, targets, corr = _channels(d, p["annual_budget"] / 365, 1.0, 1.0)
    n_days = int(d.knobs["history_days"])
    cfg = _base_config(d, geos)
    breaks, gaps = _breaks_and_gaps(d, geos, n_days, ["revenue"])
    promos = []
    start = cfg["start_date"]
    for year in range(start.year, (start + timedelta(days=n_days)).year + 1):
        day = (black_friday(year) - start).days  # Black Friday to Cyber Monday + 1
        if day >= 0 and day + 5 <= n_days:
            promos.append({"start_day": day, "days": 5, "lift": p["bfcm_lift"]})
    for _ in range(int(p["sales_per_year"] * n_days / 365)):
        promos.append(
            {
                "start_day": int(d.rng.integers(0, n_days - 7)),
                "days": 7,
                "lift": float(d.rng.uniform(0.1, 0.4)),
            }
        )
    cfg |= {
        "kpi_is_revenue": True,
        "channels": channels,
        "correlations": corr,
        "baseline": {
            "level_per_capita": _baseline_level(
                channels, p["media_share"], pop, d.bm.realism["media_spend_share_of_revenue"]
            ),
            **_season(d),
        },
        "promos": promos,
        "breaks": breaks,
        "kpi_gaps": gaps,
        "halos": _halos(d, channels, types),
        "controls": [{"name": "holiday", "effect": 0.1, "observed": True}],
    }
    return {"config": cfg, "types": types, "targets": targets}


def _omni(d: _Draw) -> dict[str, Any]:
    p = d.params
    geos = _geos(d, int(d.knobs["n_geos"]))
    pop = sum(g["population"] for g in geos)
    channels, types, targets, corr = _channels(d, p["annual_budget"] / 365, 1.0, 1.0)
    for c in channels:
        if types[c["channel_id"]] in ("paid_social", "generic_search", "display", "retail_media"):
            # Digital tilts sales online: a direct effect on the online stage.
            c["stage_roi"] = {"online_sales": c["true_roi"] * p["digital_online_tilt"]}
    n_days = int(d.knobs["history_days"])
    cfg = _base_config(d, geos)
    breaks, gaps = _breaks_and_gaps(d, geos, n_days, ["total_sales", "online_sales"])
    breaks.append(
        {
            "kind": "level_shift",
            "day": int(d.rng.uniform(0.3, 0.8) * n_days),
            "magnitude": p["store_openings_shift"],
        }
    )
    cfg |= {
        "kpi_is_revenue": True,
        "channels": channels,
        "correlations": corr,
        "baseline": {
            "level_per_capita": _baseline_level(
                channels, p["media_share"], pop, d.bm.realism["media_spend_share_of_revenue"]
            ),
            **_season(d),
        },
        "funnel": {
            "stages": [
                {"name": "total_sales", "unit": "currency"},
                {"name": "online_sales", "unit": "currency", "rate": p["online_share"]},
            ],
            "long_run_days": 0,
        },
        "promos": [
            {"start_day": s, "days": 10, "lift": p["promo_lift"]}
            for s in range(60, n_days - 10, 120)
        ],
        "breaks": breaks,
        "kpi_gaps": gaps,
        "halos": _halos(d, channels, types),
        "controls": [
            {"name": "price_index", "effect": -1.2, "observed": True},
            {"name": "holiday", "effect": 0.15, "observed": True},
            {"name": "weather", "effect": 0.04, "observed": False},
        ],
    }
    return {"config": cfg, "types": types, "targets": targets}


def _saas(d: _Draw) -> dict[str, Any]:
    p = d.params
    geos = _geos(d, int(d.knobs["n_geos"]))
    pop = sum(g["population"] for g in geos)
    trial = p["trial"] >= 0.5
    rate = p["trial_to_paid"] if trial else p["freemium_to_paid"]
    horizon = 1095
    ltv = _ltv(p["arpu_monthly"], p["early_churn"], p["monthly_churn"], horizon)
    v0 = rate * ltv
    strength = min(p["referrals_per_paid"], 0.6 / rate)
    wom = 1.0 / (1.0 - strength * rate)
    channels, types, targets, corr = _channels(d, p["annual_budget"] / 365, v0, wom)
    n_days = int(d.knobs["history_days"])
    cfg = _base_config(d, geos)
    breaks, gaps = _breaks_and_gaps(d, geos, n_days, ["signups", "paid", "revenue"])
    lag = (
        {"family": "erlang", "mean_days": p["trial_days"], "shape": 3}
        if trial
        else {"family": "geometric", "mean_days": p["freemium_lag_days"]}
    )
    cfg |= {
        "kpi_is_revenue": False,
        "channels": channels,
        "correlations": corr,
        "baseline": {
            "level_per_capita": _baseline_level(channels, p["media_share"], pop),
            **_season(d),
        },
        "funnel": {
            "stages": [
                {
                    "name": "signups",
                    "observation": "negative_binomial",
                    "dispersion": p["dispersion"],
                },
                {
                    "name": "paid",
                    "rate": rate,
                    "lag": lag,
                    "observation": "poisson",
                    "report_lag_days": int(p["paid_report_lag"]),
                },
                _revenue_stage(
                    "revenue",
                    p["arpu_monthly"],
                    p["early_churn"],
                    p["monthly_churn"],
                    int(p["revenue_report_lag"]),
                ),
            ],
            "organic": {
                "source_stage": "paid",
                "strength": strength,
                "mean_lag_days": p["referral_lag_days"],
            },
            "long_run_days": horizon,
        },
        "breaks": breaks,
        "kpi_gaps": gaps,
        "halos": _halos(d, channels, types),
    }
    return {"config": cfg, "types": types, "targets": targets}


def _app(d: _Draw) -> dict[str, Any]:
    p = d.params
    geos = _geos(d, int(d.knobs["n_geos"]))
    pop = sum(g["population"] for g in geos)
    rate = p["install_to_payer"]
    horizon = 365
    ltv = _ltv(p["arppu_monthly"], p["early_churn"], p["monthly_churn"], horizon)
    channels, types, targets, corr = _channels(d, p["annual_budget"] / 365, rate * ltv, 1.0)
    for c in channels:
        if types[c["channel_id"]] == "app_network":
            c["reporting"] = {
                "coverage": float(d.rng.uniform(p["coverage_lo"], p["coverage_hi"])),
                "organic_credit": float(d.rng.uniform(0.02, p["organic_credit_hi"])),
                "threshold": float(p["privacy_threshold"]),
            }
    n_days = int(d.knobs["history_days"])
    cfg = _base_config(d, geos)
    breaks, gaps = _breaks_and_gaps(d, geos, n_days, ["installs", "payers", "revenue"])
    cfg |= {
        "kpi_is_revenue": False,
        "channels": channels,
        "correlations": corr,
        "baseline": {
            "level_per_capita": _baseline_level(channels, p["media_share"], pop),
            **_season(d),
        },
        "funnel": {
            "stages": [
                {
                    "name": "installs",
                    "observation": "negative_binomial",
                    "dispersion": p["dispersion"],
                },
                {
                    "name": "payers",
                    "rate": rate,
                    "lag": {"family": "erlang", "mean_days": p["trial_days"], "shape": 2},
                    "observation": "poisson",
                },
                _revenue_stage(
                    "revenue", p["arppu_monthly"], p["early_churn"], p["monthly_churn"], 0
                ),
            ],
            "long_run_days": horizon,
        },
        "breaks": breaks,
        "kpi_gaps": gaps,
    }
    return {"config": cfg, "types": types, "targets": targets}


def _b2b(d: _Draw) -> dict[str, Any]:
    p = d.params
    geos = _geos(d, int(d.knobs["n_geos"]))
    pop = sum(g["population"] for g in geos)
    horizon = 1095
    monthly = p["acv"] / 12
    ltv = _ltv(monthly, 0.0, p["monthly_churn"], horizon)
    v0 = p["lead_to_sql"] * p["sql_to_won"] * ltv
    channels, types, targets, corr = _channels(d, p["annual_budget"] / 365, v0, 1.0)
    n_days = int(d.knobs["history_days"])
    cfg = _base_config(d, geos)
    breaks, gaps = _breaks_and_gaps(d, geos, n_days, ["leads", "sqls", "won", "revenue"])
    cfg |= {
        "kpi_is_revenue": False,
        "channels": channels,
        "correlations": corr,
        "baseline": {
            "level_per_capita": _baseline_level(channels, p["media_share"], pop),
            **_season(d),
        },
        "funnel": {
            "stages": [
                {
                    "name": "leads",
                    "observation": "negative_binomial",
                    "dispersion": p["dispersion"],
                },
                {
                    "name": "sqls",
                    "rate": p["lead_to_sql"],
                    "lag": {"family": "erlang", "mean_days": p["sql_lag_days"], "shape": 2},
                    "observation": "poisson",
                },
                {
                    "name": "won",
                    "rate": p["sql_to_won"],
                    "lag": {"family": "erlang", "mean_days": p["sales_cycle_days"], "shape": 3},
                    "observation": "poisson",
                    "report_lag_days": int(p["crm_lag_days"]),
                },
                _revenue_stage("revenue", monthly, 0.0, p["monthly_churn"], int(p["crm_lag_days"])),
            ],
            "long_run_days": horizon,
        },
        "breaks": breaks,
        "kpi_gaps": gaps,
        "halos": _halos(d, channels, types),
    }
    return {"config": cfg, "types": types, "targets": targets}


def _marketplace(d: _Draw) -> dict[str, Any]:
    p = d.params
    geos = _geos(d, int(d.knobs["n_geos"]))
    pop = sum(g["population"] for g in geos)
    channels, types, targets, corr = _channels(
        d, p["annual_budget"] / 365, p["net_revenue_per_booking"], 1.0
    )
    supply = [c for c in channels if c["side"] == "supply"]
    for c in supply:
        targets.pop(c["channel_id"])  # supply-side ROI only comes from the truth
    n_days = int(d.knobs["history_days"])
    cfg = _base_config(d, geos)
    breaks, gaps = _breaks_and_gaps(d, geos, n_days, ["bookings", "revenue"])
    cfg |= {
        "kpi_is_revenue": False,
        "channels": channels,
        "correlations": corr,
        "baseline": {
            "level_per_capita": _baseline_level(channels, p["media_share"], pop),
            **_season(d),
        },
        "marketplace": {
            "supply_elasticity": p["supply_elasticity"],
            "supply_media_share": p["supply_media_share"],
        },
        "funnel": {
            "stages": [
                {"name": "bookings", "observation": "poisson"},
                _revenue_stage("revenue", p["net_revenue_per_booking"], None, None, 0),
            ],
            "long_run_days": 0,
        },
        "breaks": breaks,
        "kpi_gaps": gaps,
        "halos": _halos(d, channels, types),
    }
    return {"config": cfg, "types": types, "targets": targets}


def _qsr(d: _Draw) -> dict[str, Any]:
    p = d.params
    geos = _geos(d, int(d.knobs["n_geos"]))
    pop = sum(g["population"] for g in geos)
    d.params["_policy_extra"] = {
        t: {"geo_on_prob": p["local_on_prob"], "geo_flight_days": 21.0}
        for t in ("local_radio", "local_ooh", "local_social")
    }
    d.params["_geo_split"] = {"geo_heterogeneity": p["geo_spend_heterogeneity"], "geo_jitter": 0.3}
    channels, types, targets, corr = _channels(d, p["annual_budget"] / 365, p["avg_ticket"], 1.0)
    n_days = int(d.knobs["history_days"])
    cfg = _base_config(d, geos)
    breaks, gaps = _breaks_and_gaps(d, geos, n_days, ["transactions", "sales"])
    cfg |= {
        "kpi_is_revenue": False,
        "channels": channels,
        "correlations": corr,
        "baseline": {
            "level_per_capita": _baseline_level(
                channels,
                p["media_share"],
                pop,
                d.bm.realism["media_spend_share_of_revenue"],
                p["avg_ticket"],
            ),
            **_season(d),
        },
        "funnel": {
            "stages": [
                {"name": "transactions", "observation": "poisson"},
                _revenue_stage("sales", p["avg_ticket"], None, None, 0),
            ],
            "long_run_days": 0,
        },
        "promos": [
            {"start_day": s, "days": 28, "lift": p["lto_lift"], "geo_ids": None}
            for s in range(30, n_days - 28, 91)
        ],
        "breaks": breaks,
        "kpi_gaps": gaps,
        "controls": [{"name": "weather", "effect": 0.05, "observed": True}],
    }
    return {"config": cfg, "types": types, "targets": targets}


#: The city a PLG world's billboard flight runs in (geo 0 of its markets).
PLG_OOH_GEO = ("US-NYC", "New York")
#: Paid channel types whose budget grows with the business in a PLG world (D233).
PLG_GROWING = ("paid_social", "generic_search", "online_video", "affiliate", "display")


def _plg_geos(d: _Draw, n: int) -> list[dict[str, Any]]:
    """US markets with New York first (the billboard city); one geo: the whole country."""
    if n == 1:
        return _geos(d, 1)
    rest = _geos(d, n)[1:]
    pop = max(int(rest[0]["population"] * 1.5), 20_000_000) if rest else 20_000_000
    return [{"geo_id": PLG_OOH_GEO[0], "name": PLG_OOH_GEO[1], "population": pop}, *rest]


def _plg(d: _Draw) -> dict[str, Any]:
    """Freemium link-in-bio style software (D232): signups -> activated (publishes a
    profile) -> paid weeks later -> cohort revenue. Each activated user's public
    profile brings new signups (a growth loop with viral coefficient `viral_k` and lag
    `loop_lag_days`), so most signups are organic and paid media are an accelerant:
    a paid signup's long-run value is its direct value times the loop's multiplier.
    One billboard flight runs in one city, activation events spike for a few days,
    organic social spends steadily, and paid budgets grow with the business
    (`growth_confounding`: 0 flat, 1 as fast as organic demand), the overcredit trap."""
    p = d.params
    n_days = int(d.knobs["history_days"])
    geos = _plg_geos(d, int(d.knobs["n_geos"]))
    pop = sum(g["population"] for g in geos)
    act = p["activation_rate"]
    to_paid = min(p["signup_to_paid"] / act, 0.5)
    horizon = 1095
    ltv = _ltv(p["arpu_monthly"], p["early_churn"], p["monthly_churn"], horizon)
    v0 = act * to_paid * ltv
    k = p["viral_k"]
    strength = k / act  # each activated profile brings `strength` signups
    wom = 1.0 / (1.0 - k)
    growth = p["growth_confounding"] * p["trend_per_year"]
    d.params["_policy_extra"] = {t: {"growth_per_year": growth} for t in PLG_GROWING if growth}
    channels, types, targets, corr = _channels(d, p["annual_budget"] / 365, v0, wom)
    for c in channels:
        t = types[c["channel_id"]]
        if t == "city_ooh":
            # one long flight in one city, starting a quarter to a half into the history
            c["geo_ids"] = [geos[0]["geo_id"]]
            start = int(n_days * float(d.rng.uniform(0.25, 0.5)))
            c["launch_day"] = start
            c["spend_policy"]["params"]["end_day"] = float(
                min(start + int(p["ooh_flight_days"]), n_days)
            )
        elif t == "activation_events":
            c["geo_ids"] = [g["geo_id"] for g in geos[: min(3, len(geos))]]
            c["launch_day"] = 0
    cfg = _base_config(d, geos)
    cfg["currency"] = "AUD"
    breaks, gaps = _breaks_and_gaps(d, geos, n_days, ["signups", "activated", "paid", "revenue"])
    cfg |= {
        "kpi_is_revenue": False,
        "channels": channels,
        "correlations": corr,
        "baseline": {
            "level_per_capita": _baseline_level(channels, p["media_share"], pop),
            **_season(d),
        },
        "funnel": {
            "stages": [
                {
                    "name": "signups",
                    "observation": "negative_binomial",
                    "dispersion": p["dispersion"],
                },
                {
                    "name": "activated",
                    "rate": act,
                    "lag": {"family": "geometric", "mean_days": p["activation_lag_days"]},
                    "observation": "poisson",
                },
                {
                    "name": "paid",
                    "rate": to_paid,
                    "lag": {"family": "erlang", "mean_days": p["upgrade_lag_days"], "shape": 2},
                    "observation": "poisson",
                    "report_lag_days": int(p["paid_report_lag"]),
                },
                _revenue_stage(
                    "revenue",
                    p["arpu_monthly"],
                    p["early_churn"],
                    p["monthly_churn"],
                    int(p["revenue_report_lag"]),
                ),
            ],
            "organic": {
                "source_stage": "activated",
                "strength": strength,
                "mean_lag_days": p["loop_lag_days"],
            },
            "long_run_days": horizon,
        },
        "breaks": breaks,
        "kpi_gaps": gaps,
        "halos": _halos(d, channels, types),
    }
    return {"config": cfg, "types": types, "targets": targets}


# Long-run (3-year) revenue ROI for subscription and lead models, anchored on CAC
# payback: payback months = LTV months / (ROI * gross margin), so a 9-24 month median
# payback with 10-25 active months in 3 years means ROI ~0.5-3 (D183).
_LR = "long-run revenue ROI anchored on CAC payback benchmarks"
# 12-month revenue per unit of app-network spend: UA is usually bought against a
# 6-12 month ROAS goal near or below 1, and incremental installs cost more than
# attributed ones (D183).
_APP_LR = _a(0.2, 1.5, "mobile UA; 12-month ROAS goals near or below 1")

BUSINESS_MODELS: dict[str, BusinessModel] = {
    bm.name: bm
    for bm in (
        BusinessModel(
            "dtc",
            "Direct-to-consumer e-commerce: revenue that responds within days, promos "
            "(a Black Friday week and site-wide sales), yearly seasonality, digital-heavy.",
            "revenue",
            ("revenue",),
            "markets",
            200,
            (
                MenuItem("paid_social", _a(3, 8, "social-led DTC mix"), required=True),
                MenuItem("generic_search", _a(1.5, 4, "DTC mix"), required=True),
                MenuItem("brand_search", _a(0.5, 1.5, "DTC mix"), required=True),
                MenuItem("paid_social", _a(1, 3, "second social platform")),
                MenuItem("display", _a(0.3, 1, "DTC mix")),
                MenuItem("affiliate", _a(0.3, 1.5, "DTC mix")),
                MenuItem("online_video", _a(0.5, 2, "DTC mix")),
                MenuItem("audio", _a(0.2, 1, "podcast ads")),
                MenuItem("linear_tv", _a(0.5, 3, "DTC brands that scale into TV")),
                MenuItem("ooh", _a(0.2, 1, "DTC mix")),
            ),
            {
                "annual_budget": _a(5e5, 4e7, "DTC brands from small to large", scale="log"),
                "media_share": _a(
                    0.25, 0.6, "paid media's share of DTC revenue; no public benchmark"
                ),
                "bfcm_lift": _a(0.3, 1.0, "Black Friday to Cyber Monday baseline lift"),
                "sales_per_year": _a(1, 4, "site-wide sales a year", integer=True),
                "trend_per_year": _a(-0.05, 0.3, "growth"),
                "weekly_amplitude": _a(0.03, 0.12, "weekday pattern"),
                "yearly_amplitude": _a(0.1, 0.35, "seasonality"),
                "noise_sd": _a(0.04, 0.12, "daily demand noise"),
                "geo_heterogeneity": _a(0.1, 0.4, "regional differences"),
                "halo_strength": _a(0.1, 0.6, "brand-search queries created by awareness media"),
            },
            _dtc,
            {
                "media_spend_share_of_revenue": _a(
                    0.02, 0.4, "DTC spends a lot on ads; no public benchmark"
                ),
                "digital_share_of_spend": _s(0.55, 1.0, "magna_2025"),
            },
        ),
        BusinessModel(
            "omnichannel",
            "Retailer with stores and a website: total sales (most in stores) and online "
            "sales as a share stage, national TV, OOH and audio, retail media, price and "
            "holiday controls, an unobserved weather driver, store openings (level shift).",
            "total_sales",
            ("total_sales", "online_sales"),
            "markets",
            200,
            (
                MenuItem("linear_tv", _a(3, 8, "retailer mix"), required=True),
                MenuItem("paid_social", _a(1.5, 4, "retailer mix"), required=True),
                MenuItem("generic_search", _a(1.5, 4, "retailer mix"), required=True),
                MenuItem("retail_media", _a(1, 3, "retailer mix"), required=True),
                MenuItem("ooh", _a(0.5, 2, "retailer mix")),
                MenuItem("audio", _a(0.5, 1.5, "retailer mix")),
                MenuItem("brand_search", _a(0.3, 1, "retailer mix")),
                MenuItem("display", _a(0.5, 1.5, "retailer mix")),
                MenuItem("online_video", _a(0.5, 2, "retailer mix")),
            ),
            {
                "annual_budget": _a(1e7, 2e8, "national retailers", scale="log"),
                "media_share": _a(0.05, 0.2, "media's share of retail sales; no public benchmark"),
                "online_share": _s(0.1, 0.35, "census_ecommerce"),
                "digital_online_tilt": _a(0.0, 0.3, "digital media push online more than stores"),
                "promo_lift": _a(0.1, 0.35, "seasonal sale events"),
                "store_openings_shift": _a(-0.03, 0.1, "store network changes"),
                "trend_per_year": _a(-0.03, 0.08, "growth"),
                "weekly_amplitude": _a(0.1, 0.25, "weekend shopping"),
                "yearly_amplitude": _a(0.2, 0.45, "holiday season"),
                "noise_sd": _a(0.03, 0.08, "daily demand noise"),
                "geo_heterogeneity": _a(0.2, 0.5, "store density differs by market"),
                "halo_strength": _a(0.1, 0.5, "brand-search queries created by awareness media"),
            },
            _omni,
            {
                "media_spend_share_of_revenue": _s(0.005, 0.1, "gartner_cmo_2025"),
                "offline_share_of_spend": _a(
                    0.25,
                    0.75,
                    "retailers lean on TV/OOH more than the 27% global traditional share",
                ),
            },
        ),
        BusinessModel(
            "saas",
            "Freemium or free-trial software: signups (a count) are the KPI; a share "
            "converts to paid after a lag, and revenue arrives through cohorts over months. "
            "Strong organic demand, word of mouth from paying users, brand search created "
            "by awareness media, weak geo signal (spend split by population), many countries.",
            "signups",
            ("signups", "paid", "revenue"),
            "countries",
            60,
            (
                MenuItem(
                    "generic_search", _a(2, 5, "SaaS mix"), required=True, roi=_a(0.5, 4.0, _LR)
                ),
                MenuItem(
                    "brand_search",
                    _a(0.5, 2, "SaaS mix"),
                    required=True,
                    roi=_s(0.05, 1.0, "blake_2015+simonov_2018"),
                ),
                MenuItem(
                    "paid_social", _a(1.5, 4, "SaaS mix"), required=True, roi=_a(0.3, 3.0, _LR)
                ),
                MenuItem("linkedin", _a(0.5, 2, "SaaS mix"), roi=_a(0.3, 2.5, _LR)),
                MenuItem("online_video", _a(0.5, 2, "SaaS mix"), roi=_a(0.3, 2.5, _LR)),
                MenuItem("audio", _a(0.3, 1, "podcast ads"), roi=_a(0.3, 2.5, _LR)),
                MenuItem("display", _a(0.3, 1, "SaaS mix"), roi=_a(0.1, 1.5, _LR)),
                MenuItem(
                    "affiliate", _a(0.3, 1.5, "review sites and partners"), roi=_a(0.5, 3.0, _LR)
                ),
                MenuItem("linear_tv", _a(0.3, 2, "late-stage SaaS"), roi=_a(0.2, 2.0, _LR)),
            ),
            {
                "annual_budget": _a(5e5, 3e7, "SaaS paid media", scale="log"),
                "media_share": _a(
                    0.05, 0.25, "strong organic and word of mouth; no public benchmark"
                ),
                "trial": _a(0, 1, "freemium (<0.5) or free trial (>=0.5)"),
                "freemium_to_paid": _s(0.015, 0.08, "lenny_2023"),
                "trial_to_paid": _s(0.08, 0.25, "lenny_2023"),
                "trial_days": _a(7, 30, "trial lengths 7, 14 or 30 days"),
                "freemium_lag_days": _a(20, 120, "freemium upgrades spread over months"),
                "arpu_monthly": _a(10, 150, "SMB to mid-market SaaS", scale="log"),
                "early_churn": _a(0.1, 0.35, "first-month cancellations"),
                "monthly_churn": _s(0.015, 0.06, "chartmogul_churn"),
                "referrals_per_paid": _a(0.5, 4.0, "word of mouth per paying user"),
                "referral_lag_days": _a(14, 90, "time to refer"),
                "dispersion": _a(5, 30, "overdispersion of daily signups"),
                "paid_report_lag": _a(
                    0, 14, "conversions confirmed after trial or refund window", integer=True
                ),
                "revenue_report_lag": _a(0, 35, "billing settles monthly", integer=True),
                "trend_per_year": _a(0.0, 0.4, "growth"),
                "weekly_amplitude": _a(0.1, 0.3, "weekday signups"),
                "yearly_amplitude": _a(0.05, 0.15, "mild seasonality"),
                "noise_sd": _a(0.03, 0.1, "daily demand noise"),
                "geo_heterogeneity": _a(0.05, 0.3, "country differences"),
                "halo_strength": _a(0.2, 0.8, "brand-search queries created by awareness media"),
                "gross_margin": _a(0.7, 0.85, "SaaS gross margin for payback"),
            },
            _saas,
            {
                "signup_to_paid": _s(0.015, 0.25, "lenny_2023"),
                "cac_payback_months": _s(4.0, 48.0, "benchmarkit_payback+keybanc_payback"),
                "cac_payback_months_median": _s(9.0, 30.0, "benchmarkit_payback+keybanc_payback"),
            },
        ),
        BusinessModel(
            "plg",
            "Freemium link-in-bio style software (product-led growth): signups are the KPI; "
            "a share activate (publish a public profile) within days and some of those pay "
            "weeks later, revenue through cohorts. Activated users' public profiles bring "
            "most new signups (a growth loop with viral coefficient k < 1), so paid media "
            "are an accelerant whose value is direct plus loop-multiplied. One billboard "
            "flight in one city, short activation events, light organic social, and paid "
            "budgets that grow with the business (growth-confounded spend).",
            "signups",
            ("signups", "activated", "paid", "revenue"),
            "markets",
            60,
            (
                MenuItem(
                    "paid_social", _a(3, 7, "PLG paid mix"), required=True, roi=_a(0.3, 3.0, _LR)
                ),
                MenuItem(
                    "generic_search",
                    _a(1.5, 4, "PLG paid mix"),
                    required=True,
                    roi=_a(0.4, 3.5, _LR),
                ),  # fmt: skip
                MenuItem(
                    "brand_search",
                    _a(0.5, 1.5, "PLG paid mix"),
                    required=True,
                    roi=_s(0.05, 1.0, "blake_2015+simonov_2018"),
                ),
                MenuItem(
                    "city_ooh",
                    _a(0.8, 2.0, "one city's billboard flight, share while it runs"),
                    required=True,
                    roi=_a(0.2, 2.5, _LR),
                ),
                MenuItem(
                    "activation_events",
                    _a(0.2, 0.6, "occasional events and stunts"),
                    required=True,
                    roi=_a(0.2, 2.5, _LR),
                ),
                MenuItem(
                    "organic_social",
                    _a(0.2, 0.5, "light boosted organic social"),
                    required=True,
                    roi=_a(0.3, 3.0, _LR),
                ),
                MenuItem("online_video", _a(0.5, 2, "PLG paid mix"), roi=_a(0.3, 2.5, _LR)),
                MenuItem("affiliate", _a(0.5, 2, "creator partnerships"), roi=_a(0.4, 3.0, _LR)),
                MenuItem("display", _a(0.3, 1, "PLG paid mix"), roi=_a(0.1, 1.5, _LR)),
            ),
            {
                "annual_budget": _a(
                    1.2e6, 4.8e6, "paid media AUD 100k-400k a month today", scale="log"
                ),
                "media_share": _a(
                    0.08, 0.3, "paid's direct share of signups: most come from profiles"
                ),
                "activation_rate": _a(
                    0.25, 0.65, "signups who publish a profile; no public figure"
                ),
                "activation_lag_days": _a(1, 7, "profiles are published within days"),
                "signup_to_paid": _s(0.015, 0.06, "lenny_2023+openview_plg_2023"),
                "upgrade_lag_days": _a(14, 75, "upgrades come weeks after signup"),
                "arpu_monthly": _a(6, 30, "creator-tool subscriptions, AUD", scale="log"),
                "early_churn": _a(0.1, 0.35, "first-month cancellations"),
                "monthly_churn": _s(0.03, 0.07, "chartmogul_churn"),
                "viral_k": _a(0.2, 0.7, "viral coefficient of the profile loop; k < 1 always"),
                "loop_lag_days": _a(20, 120, "a new profile's visitors sign up over months"),
                "growth_confounding": _a(
                    0.0, 1.5, "paid budget growth / organic growth (0 flat, 1 in step)"
                ),
                "ooh_flight_days": _a(90, 240, "one long billboard flight", integer=True),
                "events_per_year": _a(3, 12, "occasional activations"),
                "dispersion": _a(5, 30, "overdispersion of daily signups"),
                "paid_report_lag": _a(0, 14, "upgrades confirmed after refunds", integer=True),
                "revenue_report_lag": _a(0, 35, "billing settles monthly", integer=True),
                "trend_per_year": _a(0.1, 0.6, "fast organic growth"),
                "weekly_amplitude": _a(0.05, 0.2, "weekday signups"),
                "yearly_amplitude": _a(0.05, 0.15, "mild seasonality"),
                "noise_sd": _a(0.03, 0.1, "daily demand noise"),
                "geo_heterogeneity": _a(0.1, 0.4, "market differences"),
                "halo_strength": _a(0.2, 0.8, "brand-search queries created by awareness media"),
                "gross_margin": _a(0.75, 0.9, "software gross margin for payback"),
            },
            _plg,
            {
                "signup_to_paid": _s(0.01, 0.07, "lenny_2023+openview_plg_2023"),
                "activation_share": _a(0.2, 0.7, "signups who publish a profile"),
                "organic_share_of_signups": _a(
                    0.6, 0.99, "most signups come from other users' profiles"
                ),
                "loop_multiplier": _a(1.1, 3.4, "realised long-run loop multiplier for k 0.2-0.7"),
                "cac_payback_months": _s(2.0, 48.0, "benchmarkit_payback+keybanc_payback"),
                "cac_payback_months_median": _s(6.0, 30.0, "benchmarkit_payback+keybanc_payback"),
            },
        ),
        BusinessModel(
            "mobile_app",
            "Subscription mobile app: installs are the KPI, a share becomes paying after a "
            "short trial, cohort revenue with heavy early churn. Ad networks report "
            "privacy-limited conversions (partial coverage, credit for organic installs, "
            "small counts suppressed).",
            "installs",
            ("installs", "payers", "revenue"),
            "markets",
            200,
            (
                MenuItem("app_network", _a(3, 8, "UA mix"), required=True, roi=_APP_LR),
                MenuItem("app_network", _a(1.5, 4, "second network"), required=True, roi=_APP_LR),
                MenuItem("app_network", _a(0.5, 2, "third network"), roi=_APP_LR),
                MenuItem(
                    "generic_search",
                    _a(0.5, 2, "app store and web search"),
                    roi=_a(0.3, 3.0, "mobile UA"),
                ),
                MenuItem("online_video", _a(0.5, 2, "UA mix"), roi=_a(0.2, 2.0, "mobile UA")),
                MenuItem("affiliate", _a(0.3, 1, "influencers"), roi=_a(0.2, 2.0, "mobile UA")),
                MenuItem(
                    "linear_tv",
                    _a(0.3, 2, "apps that scale into TV"),
                    roi=_a(0.1, 1.5, "mobile UA"),
                ),
            ),
            {
                "annual_budget": _a(5e5, 5e7, "mobile UA budgets", scale="log"),
                "media_share": _a(0.2, 0.6, "paid UA's share of installs; no public benchmark"),
                "install_to_payer": _s(0.01, 0.11, "revenuecat_2026"),
                "trial_days": _s(3, 9, "revenuecat_2026"),
                "arppu_monthly": _a(5, 20, "app subscription prices"),
                "early_churn": _s(0.3, 0.55, "revenuecat_2026"),
                "monthly_churn": _a(0.06, 0.15, "monthly-plan decay to 10-20% after a year"),
                "dispersion": _a(10, 50, "overdispersion of daily installs"),
                "coverage_lo": _s(0.25, 0.35, "adjust_att_2025"),
                "coverage_hi": _s(0.45, 0.7, "appsflyer_att"),
                "organic_credit_hi": _a(0.05, 0.3, "networks claim organic installs"),
                "privacy_threshold": _a(
                    0, 10, "crowd-anonymity tiers; no public thresholds", integer=True
                ),
                "trend_per_year": _a(-0.1, 0.5, "growth"),
                "weekly_amplitude": _a(0.05, 0.15, "weekend installs"),
                "yearly_amplitude": _a(0.05, 0.25, "January and holiday peaks"),
                "noise_sd": _a(0.04, 0.12, "daily demand noise"),
                "geo_heterogeneity": _a(0.1, 0.4, "regional differences"),
                "halo_strength": _a(0.0, 0.0, "no brand search in the app mix"),
            },
            _app,
            {"incremental_cpi": _s(0.3, 25.0, "cpi_aggregators")},
        ),
        BusinessModel(
            "b2b",
            "B2B lead generation: small daily lead counts, qualification and a long sales "
            "cycle (weeks to months), high value per won deal, CRM data that settles late.",
            "leads",
            ("leads", "sqls", "won", "revenue"),
            "markets",
            60,
            (
                MenuItem("linkedin", _a(2, 5, "B2B mix"), required=True, roi=_a(0.3, 4.0, _LR)),
                MenuItem(
                    "generic_search", _a(2, 5, "B2B mix"), required=True, roi=_a(0.5, 6.0, _LR)
                ),
                MenuItem(
                    "brand_search",
                    _a(0.5, 1.5, "B2B mix"),
                    required=True,
                    roi=_s(0.05, 1.0, "blake_2015+simonov_2018"),
                ),
                MenuItem("paid_social", _a(0.5, 2, "B2B mix"), roi=_a(0.2, 3.0, _LR)),
                MenuItem("display", _a(0.3, 1, "B2B mix"), roi=_a(0.1, 2.0, _LR)),
                MenuItem("online_video", _a(0.3, 1, "B2B mix"), roi=_a(0.2, 3.0, _LR)),
                MenuItem("affiliate", _a(0.5, 2, "content syndication"), roi=_a(0.3, 3.0, _LR)),
                MenuItem("audio", _a(0.2, 0.8, "B2B podcasts"), roi=_a(0.2, 3.0, _LR)),
            ),
            {
                "annual_budget": _a(2e5, 1e7, "B2B paid media", scale="log"),
                "media_share": _a(0.15, 0.5, "paid share of leads; no public benchmark"),
                "lead_to_sql": _s(0.1, 0.4, "first_page_sage"),
                "sql_to_won": _s(0.12, 0.3, "ebsta_2024"),
                "sql_lag_days": _a(5, 30, "qualification time"),
                "sales_cycle_days": _s(30, 150, "ebsta_2024"),
                "acv": _a(5e3, 1e5, "SMB to enterprise annual contract value", scale="log"),
                "monthly_churn": _a(0.005, 0.02, "annual contracts, low churn"),
                "dispersion": _a(2, 10, "lumpy leads"),
                "crm_lag_days": _a(0, 30, "won deals entered late", integer=True),
                "trend_per_year": _a(0.0, 0.3, "growth"),
                "weekly_amplitude": _a(0.2, 0.5, "weekday leads, quiet weekends"),
                "yearly_amplitude": _a(0.05, 0.2, "quarter ends, summer and December lulls"),
                "noise_sd": _a(0.05, 0.15, "daily demand noise"),
                "geo_heterogeneity": _a(0.2, 0.6, "business density differs by market"),
                "halo_strength": _a(0.1, 0.5, "brand-search queries created by awareness media"),
            },
            _b2b,
            {"lead_to_won": _a(0.012, 0.12, "product of sourced stage rates")},
        ),
        BusinessModel(
            "marketplace",
            "Two-sided marketplace: bookings need both demand and supply. Demand channels "
            "bring buyers, supply channels bring sellers or drivers, and bookings are demand "
            "times supply to an elasticity; the platform keeps a take of each booking.",
            "bookings",
            ("bookings", "revenue"),
            "markets",
            200,
            (
                MenuItem("paid_social", _a(2, 5, "demand mix"), required=True),
                MenuItem("generic_search", _a(2, 5, "demand mix"), required=True),
                MenuItem(
                    "supply_acquisition", _a(1.5, 4, "supply mix"), required=True, side="supply"
                ),
                MenuItem("brand_search", _a(0.5, 1.5, "demand mix")),
                MenuItem("supply_acquisition", _a(0.5, 2, "second supply channel"), side="supply"),
                MenuItem("online_video", _a(0.5, 2, "demand mix")),
                MenuItem("linear_tv", _a(0.5, 3, "demand mix")),
                MenuItem("display", _a(0.3, 1, "demand mix")),
            ),
            {
                "annual_budget": _a(2e6, 1e8, "marketplace paid media", scale="log"),
                "media_share": _a(0.1, 0.35, "paid share of demand; no public benchmark"),
                "supply_elasticity": _a(0.2, 0.8, "10% more supply lifts bookings 2-8%"),
                "supply_media_share": _a(0.1, 0.4, "supply that paid acquisition brings"),
                "net_revenue_per_booking": _a(3, 40, "take rate times booking value", scale="log"),
                "trend_per_year": _a(0.0, 0.4, "growth"),
                "weekly_amplitude": _a(0.1, 0.3, "weekend bookings"),
                "yearly_amplitude": _a(0.1, 0.35, "travel and holiday seasons"),
                "noise_sd": _a(0.04, 0.1, "daily demand noise"),
                "geo_heterogeneity": _a(0.3, 0.7, "cities differ a lot"),
                "halo_strength": _a(0.1, 0.5, "brand-search queries created by awareness media"),
            },
            _marketplace,
            {
                "supply_share_of_spend": _a(
                    0.05, 0.6, "supply acquisition 15-40% of spend, widened for draws"
                )
            },
        ),
        BusinessModel(
            "qsr",
            "Quick-service restaurants: daily transactions (footfall) in many local markets, "
            "national TV plus local radio, OOH and social that run their own flights per "
            "market (a strong geo signal), limited-time offers, weather.",
            "transactions",
            ("transactions", "sales"),
            "markets",
            200,
            (
                MenuItem("linear_tv", _a(3, 8, "QSR mix"), required=True),
                MenuItem("local_social", _a(1, 3, "QSR mix"), required=True),
                MenuItem("local_radio", _a(1, 3, "QSR mix"), required=True),
                MenuItem("local_ooh", _a(0.5, 2, "QSR mix")),
                MenuItem("generic_search", _a(0.3, 1, "QSR mix")),
                MenuItem("delivery_app_ads", _a(0.5, 2, "delivery marketplaces")),
                MenuItem("online_video", _a(0.5, 2, "QSR mix")),
                MenuItem("display", _a(0.2, 0.8, "QSR mix")),
            ),
            {
                "annual_budget": _a(5e6, 1.5e8, "QSR chains", scale="log"),
                "media_share": _a(0.05, 0.2, "incremental share of QSR sales; no public benchmark"),
                "avg_ticket": _a(9, 15, "US QSR average check; no public level found"),
                "local_on_prob": _a(0.4, 0.8, "markets on air at a time"),
                "geo_spend_heterogeneity": _a(0.4, 1.0, "local budgets differ a lot"),
                "lto_lift": _a(0.05, 0.25, "limited-time offers"),
                "trend_per_year": _a(-0.03, 0.08, "growth"),
                "weekly_amplitude": _a(0.1, 0.3, "weekend traffic"),
                "yearly_amplitude": _a(0.05, 0.2, "summer peak"),
                "noise_sd": _a(0.03, 0.08, "daily traffic noise"),
                "geo_heterogeneity": _a(0.3, 0.8, "restaurant density differs by market"),
                "halo_strength": _a(0.0, 0.0, "no brand search in the QSR mix"),
            },
            _qsr,
            {
                "media_spend_share_of_revenue": _a(
                    0.01, 0.12, "franchise ad funds are a few % of sales"
                )
            },
        ),
    )
}

_KNOBS = (
    "history_days",
    "n_geos",
    "n_channels",
    "spend_variation",
    "collinearity",
    "demand_following",
    "demand_elasticity",
    "roi_spread",
    "carryover",
    "saturation",
    "tracking_breaks",
    "kpi_gaps",
)


def sample(
    business_model: str,
    profile: str | DataProfile = "typical",
    seed: int = 0,
    **overrides: float,
) -> WorldSample:
    """Draw a world from `business_model` x `profile`. Deterministic per
    (business model, profile name, seed). `overrides` fix any knob or parameter. A
    sealed final-exam seed is refused outside the exam (`caliper_sim.lab.sealed`, D605):
    the guard is here, in the lowest shared sampler, so no caller can go around it."""
    from caliper_sim.lab.sealed import guard

    guard(seed, "caliper-sim")
    try:
        bm = BUSINESS_MODELS[business_model]
    except KeyError:
        raise ValueError(
            f"unknown business model {business_model!r}; choose from {sorted(BUSINESS_MODELS)}"
        ) from None
    prof = PROFILES[profile] if isinstance(profile, str) else profile
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, _stable(bm.name), _stable(prof.name)])
    )
    knobs = {k: getattr(prof, k).draw(rng) for k in _KNOBS}
    params = {k: r.draw(rng) for k, r in bm.params.items()}
    unknown = set(overrides) - set(knobs) - set(params)
    if unknown:
        raise ValueError(f"unknown overrides {sorted(unknown)}")
    for k, v in overrides.items():
        (knobs if k in knobs else params)[k] = float(v)
    knobs["n_geos"] = float(min(knobs["n_geos"], bm.max_geos))
    required = sum(m.required for m in bm.menu)
    knobs["n_channels"] = float(max(knobs["n_channels"], required))
    world_seed = _stable(f"{bm.name}/{prof.name}/{seed}") % (2**53)
    draw = _Draw(bm=bm, rng=rng, knobs=knobs, params=dict(params), seed=world_seed)
    built = bm.build(draw)
    cfg = WorldConfig.model_validate(built["config"])
    return WorldSample(
        config=cfg,
        business_model=bm.name,
        profile=prof.name,
        seed=seed,
        knobs=knobs,
        params=params,
        channel_types=built["types"],
        roi_targets=built["targets"],
    )


def preset(
    business_model: str, *, seed: int = 0, n_days: int | None = None, **overrides: float
) -> WorldConfig:
    """A demo world for a business model: the "typical" profile at `seed`, with
    `n_days` of history if given."""
    if n_days is not None:
        overrides["history_days"] = n_days
    return sample(business_model, "typical", seed, **overrides).config
