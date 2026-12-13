"""World presets: published generators and the four demo brands (brief 7.1, 7.3).

Every function returns a `WorldConfig`; pass it to `caliper_sim.worlds.simulate`.
Populations are recent official estimates (US Census 2023, ABS 2024, ONS mid-2022,
Statistics Canada 2024), rounded. Spend levels are plausible for the brand size,
not taken from any real advertiser.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date

import numpy as np

from caliper.contracts import WorldConfig

# --- geographies ---------------------------------------------------------------

US_STATES: list[tuple[str, str, int]] = [
    ("US-AL", "Alabama", 5_108_468),
    ("US-AK", "Alaska", 733_406),
    ("US-AZ", "Arizona", 7_431_344),
    ("US-AR", "Arkansas", 3_067_732),
    ("US-CA", "California", 38_965_193),
    ("US-CO", "Colorado", 5_877_610),
    ("US-CT", "Connecticut", 3_617_176),
    ("US-DE", "Delaware", 1_031_890),
    ("US-DC", "District of Columbia", 678_972),
    ("US-FL", "Florida", 22_610_726),
    ("US-GA", "Georgia", 11_029_227),
    ("US-HI", "Hawaii", 1_435_138),
    ("US-ID", "Idaho", 1_964_726),
    ("US-IL", "Illinois", 12_549_689),
    ("US-IN", "Indiana", 6_862_199),
    ("US-IA", "Iowa", 3_207_004),
    ("US-KS", "Kansas", 2_940_546),
    ("US-KY", "Kentucky", 4_526_154),
    ("US-LA", "Louisiana", 4_573_749),
    ("US-ME", "Maine", 1_395_722),
    ("US-MD", "Maryland", 6_180_253),
    ("US-MA", "Massachusetts", 7_001_399),
    ("US-MI", "Michigan", 10_037_261),
    ("US-MN", "Minnesota", 5_737_915),
    ("US-MS", "Mississippi", 2_939_690),
    ("US-MO", "Missouri", 6_196_156),
    ("US-MT", "Montana", 1_132_812),
    ("US-NE", "Nebraska", 1_978_379),
    ("US-NV", "Nevada", 3_194_176),
    ("US-NH", "New Hampshire", 1_402_054),
    ("US-NJ", "New Jersey", 9_290_841),
    ("US-NM", "New Mexico", 2_114_371),
    ("US-NY", "New York", 19_571_216),
    ("US-NC", "North Carolina", 10_835_491),
    ("US-ND", "North Dakota", 783_926),
    ("US-OH", "Ohio", 11_785_935),
    ("US-OK", "Oklahoma", 4_053_824),
    ("US-OR", "Oregon", 4_233_358),
    ("US-PA", "Pennsylvania", 12_961_683),
    ("US-RI", "Rhode Island", 1_095_962),
    ("US-SC", "South Carolina", 5_373_555),
    ("US-SD", "South Dakota", 919_318),
    ("US-TN", "Tennessee", 7_126_489),
    ("US-TX", "Texas", 30_503_301),
    ("US-UT", "Utah", 3_417_734),
    ("US-VT", "Vermont", 647_464),
    ("US-VA", "Virginia", 8_715_698),
    ("US-WA", "Washington", 7_812_880),
    ("US-WV", "West Virginia", 1_770_071),
    ("US-WI", "Wisconsin", 5_910_955),
    ("US-WY", "Wyoming", 584_057),
]

AU_STATES: list[tuple[str, str, int]] = [
    ("AU-NSW", "New South Wales", 8_469_600),
    ("AU-VIC", "Victoria", 6_959_200),
    ("AU-QLD", "Queensland", 5_560_500),
    ("AU-WA", "Western Australia", 2_951_600),
    ("AU-SA", "South Australia", 1_866_300),
    ("AU-TAS", "Tasmania", 575_700),
    ("AU-ACT", "Australian Capital Territory", 470_000),
    ("AU-NT", "Northern Territory", 253_600),
]

UK_REGIONS: list[tuple[str, str, int]] = [
    ("UK-NE", "North East", 2_683_000),
    ("UK-NW", "North West", 7_516_000),
    ("UK-YH", "Yorkshire and The Humber", 5_541_000),
    ("UK-EM", "East Midlands", 4_935_000),
    ("UK-WM", "West Midlands", 6_021_000),
    ("UK-EE", "East of England", 6_401_000),
    ("UK-LDN", "London", 8_866_000),
    ("UK-SE", "South East", 9_379_000),
    ("UK-SW", "South West", 5_764_000),
    ("UK-WLS", "Wales", 3_132_000),
    ("UK-SCT", "Scotland", 5_448_000),
    ("UK-NIR", "Northern Ireland", 1_911_000),
]

CA_PROVINCES: list[tuple[str, str, int]] = [
    ("CA-ON", "Ontario", 16_124_116),
    ("CA-QC", "Quebec", 9_030_684),
    ("CA-BC", "British Columbia", 5_698_430),
    ("CA-AB", "Alberta", 4_888_723),
    ("CA-MB", "Manitoba", 1_494_301),
    ("CA-SK", "Saskatchewan", 1_239_865),
    ("CA-NS", "Nova Scotia", 1_072_545),
    ("CA-NB", "New Brunswick", 854_355),
    ("CA-NL", "Newfoundland and Labrador", 545_579),
    ("CA-PE", "Prince Edward Island", 177_081),
]


def _geos(rows: Sequence[tuple[str, str, int]]) -> list[dict]:
    return [{"geo_id": g, "name": n, "population": p} for g, n, p in rows]


def _channel(
    channel_id: str,
    platform: str,
    spend: float,
    roi: float,
    *,
    cpm: float = 10.0,
    ctr: float = 0.01,
    policy: str = "calendar",
    policy_params: dict | None = None,
    adstock: tuple[str, dict, int] = ("geometric", {"decay": 0.5}, 14),
    saturation: tuple[str, dict] = ("hill", {"half_sat": 1.0, "slope": 1.0}),
    has_geo: bool = True,
    launch_day: int = 0,
    effect_noise_sd: float = 0.0,
    cpm_noise_sd: float = 0.05,
    ctr_noise_sd: float = 0.1,
) -> dict:
    return {
        "channel_id": channel_id,
        "platform": platform,
        "has_geo": has_geo,
        "mean_daily_spend": spend,
        "cpm": cpm,
        "ctr": ctr,
        "spend_policy": {"kind": policy, "params": policy_params or {}},
        "adstock": {"family": adstock[0], "params": adstock[1], "max_lag": adstock[2]},
        "saturation": {"family": saturation[0], "params": saturation[1]},
        "true_roi": roi,
        "launch_day": launch_day,
        "effect_noise_sd": effect_noise_sd,
        "cpm_noise_sd": cpm_noise_sd,
        "ctr_noise_sd": ctr_noise_sd,
    }


# --- siMMMulator --------------------------------------------------------------

_SIMMM_PLATFORMS = {"facebook": "meta", "search": "google", "tv": "offline"}


def _truncnorm_moments(mu: float, sd: float, lower: float) -> tuple[float, float]:
    """Mean and variance of N(mu, sd) truncated below at `lower`."""
    if sd <= 0:
        return max(mu, lower), 0.0
    a = (lower - mu) / sd
    pdf = math.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)
    sf = 0.5 * math.erfc(a / math.sqrt(2))
    lam = pdf / sf
    mean = mu + sd * lam
    var = sd * sd * (1 + a * lam - lam * lam)
    return mean, var


def simmmulator(
    *,
    seed: int = 0,
    world_id: str | None = None,
    years: int = 2,
    channels_impressions: Sequence[str] = ("Facebook", "TV"),
    channels_clicks: Sequence[str] = ("Search",),
    frequency_of_campaigns: int = 1,
    true_cvr: Sequence[float] = (0.001, 0.002, 0.003),
    revenue_per_conv: float = 1.0,
    start_date: date = date(2017, 1, 1),
    base_p: float = 10_000,
    trend_p: float = 0.5,
    temp_var: float = 2,
    temp_coef_mean: float = 100,
    temp_coef_sd: float = 500,
    error_std: float = 100,
    campaign_spend_mean: float = 329_000,
    campaign_spend_std: float = 100_000,
    max_min_proportion_on_each_channel: Sequence[float] = (0.45, 0.55, 0.1, 0.15),
    true_cpm: Sequence[float | None] = (2, 20, None),
    true_cpc: Sequence[float | None] = (None, None, 0.25),
    mean_noisy_cpm_cpc: Sequence[float] = (1, 0.05, 0.01),
    std_noisy_cpm_cpc: Sequence[float] = (0.01, 0.15, 0.01),
    mean_noisy_cvr: Sequence[float] = (0, 0.0001, 0.0002),
    std_noisy_cvr: Sequence[float] = (0.001, 0.002, 0.003),
    true_lambda_decay: Sequence[float] = (0.1, 0.2, 0.3),
    alpha_saturation: Sequence[float] = (2, 2, 2),
    gamma_saturation: Sequence[float] = (0.1, 0.2, 0.3),
) -> WorldConfig:
    """facebookexperimental/siMMMulator's generative process, with its argument names
    and demo defaults (siMMMulator 1.1.0, MIT).

    Mapping (one national geo):
    - step 1 baseline: base_p, linear trend reaching `trend_p` by the end, yearly sine with
      coefficient N(temp_coef_mean, temp_coef_sd) * temp_var (drawn from `seed`; its sign
      sets `yearly_peak_day`), noise error_std / base_p (log-normal here, additive normal
      there). siMMMulator's sine period is 365.18 days, ours 365.25.
    - step 2 spend: campaigns of `frequency_of_campaigns` days, total ~ N(mean, std)
      clipped at 0, split by uniform proportions (the last channel gets the rest). Here:
      `random_flights` with fixed flight length, always on, normal levels with the
      per-channel coefficient of variation, and a Gaussian copula with the implied
      correlation between channels. Mean daily spend is exact rather than random.
    - step 3 media: noisy CPM/CPC means become `cpm`; click channels use ctr 0.05 and
      cpm = 1000 * cpc * ctr so clicks match siMMMulator's. `std_noisy_cpm_cpc` becomes
      `cpm_noise_sd` (log-normal with the same coefficient of variation, so prices stay
      positive) and CTR noise is off.
    - step 4 CVR: noisy campaign CVRs become `effect_noise_sd` with the same coefficient of
      variation (daily rather than per campaign).
    - steps 5b-5c: geometric adstock (normalised here, so scaled by 1 - decay, absorbed in
      the coefficient) and siMMMulator's curve x * hill(x) with the half-saturation point at
      `gamma` of the way through the adstocked range (`range_gamma`, `times_exposure`).
    - steps 6-8 ROI: `true_roi` is siMMMulator's revenue / spend (its reported ROI is that
      minus 1), computed from the planned media with the expected CVR, so it costs one
      generator run.
    """
    from caliper_sim.worlds import simulate

    chans = [*channels_impressions, *channels_clicks]
    k = len(chans)
    if len(std_noisy_cpm_cpc) != k or any(not (x >= 0) for x in std_noisy_cpm_cpc):
        raise ValueError(f"std_noisy_cpm_cpc needs {k} values >= 0, got {std_noisy_cpm_cpc}")
    n_days = years * 365
    rng = np.random.default_rng(seed)
    coef_signed = float(rng.normal(temp_coef_mean, temp_coef_sd))
    coef = abs(coef_signed)

    # Spend proportions: uniform(min, max) for all but the last channel.
    mm = list(max_min_proportion_on_each_channel)
    lo, hi = mm[0::2], mm[1::2]
    m = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
    v = [(b - a) ** 2 / 12 for a, b in zip(lo, hi, strict=True)]
    m.append(1 - sum(m))
    v.append(sum(v))
    cov_p = np.diag(v)
    for i in range(k - 1):
        cov_p[i, k - 1] = cov_p[k - 1, i] = -v[i]
    mu, sd = campaign_spend_mean, campaign_spend_std
    mvec = np.array(m)
    # Cov(T p_i, T p_j) with T independent of p.
    cov = (sd**2 + mu**2) * (np.outer(mvec, mvec) + cov_p) - mu**2 * np.outer(mvec, mvec)
    sds = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sds, sds)
    cv = sds / (mu * mvec)

    channels = []
    for j, name in enumerate(chans):
        cid = name.lower()
        is_click = name in channels_clicks
        if is_click:
            ctr = 0.05
            price = true_cpc[j] + mean_noisy_cpm_cpc[j]
            cpm = 1000 * price * ctr
        else:
            ctr = 0.01
            price = cpm = true_cpm[j] + mean_noisy_cpm_cpc[j]
        # siMMMulator's price noise is N(0, std) on the CPM or CPC; ours is a
        # mean-one log-normal with the same coefficient of variation (D43)
        price_cv = std_noisy_cpm_cpc[j] / price
        cvr_mean, cvr_var = _truncnorm_moments(mean_noisy_cvr[j], std_noisy_cvr[j], -true_cvr[j])
        cvr_mean += true_cvr[j]
        cvr_cv = math.sqrt(cvr_var) / cvr_mean
        channels.append(
            _channel(
                cid,
                _SIMMM_PLATFORMS.get(cid, "offline"),
                mu * m[j] / frequency_of_campaigns,
                1.0,  # placeholder, calibrated below
                cpm=cpm,
                ctr=ctr,
                policy="random_flights",
                policy_params={
                    "on_prob": 1.0,
                    "flight_days": float(frequency_of_campaigns),
                    "level_sd": float(cv[j]),
                    "normal_levels": 1.0,
                    "persistence": 0.0,
                    "geo_jitter": 0.0,
                },
                adstock=("geometric", {"decay": true_lambda_decay[j]}, 0),
                saturation=(
                    "hill",
                    {
                        "slope": alpha_saturation[j],
                        "range_gamma": gamma_saturation[j],
                        "times_exposure": 1.0,
                    },
                ),
                effect_noise_sd=math.sqrt(math.log1p(cvr_cv**2)),
                cpm_noise_sd=math.sqrt(math.log1p(price_cv**2)),
                ctr_noise_sd=0.0,  # clicks follow the CPC exactly, as in siMMMulator
            )
            | {"_cvr": cvr_mean, "_click": is_click}
        )

    population = 1_000_000
    # siMMMulator counts days from 1: base * (1 + trend_p * (t + 1) / n). Fold the
    # one-day offset into the level so the trend and seasonality match exactly.
    level = base_p * (1 + trend_p / n_days)
    # Its season is temp_var * coef * sin(day * 3.14 / 182.5), phased from the start
    # date; a negative coefficient is the same wave peaking half a period later.
    period = 2 * math.pi * 182.5 / 3.14
    peak = period / 4 + (0 if coef_signed >= 0 else period / 2)
    start_doy = start_date.timetuple().tm_yday
    peak_doy = (start_doy - 1 + peak) % 365.25
    peak_doy = peak_doy if peak_doy >= 1 else peak_doy + 365.25
    correlations = [
        {"channels": [chans[i].lower(), chans[j].lower()], "rho": float(corr[i, j])}
        for i in range(k)
        for j in range(i + 1, k)
    ]
    extras = [(c.pop("_cvr"), c.pop("_click")) for c in channels]
    cfg = WorldConfig.model_validate(
        {
            "world_id": world_id or f"simmmulator-{seed}",
            "seed": seed,
            "preset": "simmmulator",
            "start_date": start_date,
            "n_days": n_days,
            "kpi_name": "revenue",
            "kpi_is_revenue": True,
            "currency": "USD",
            "geos": [{"geo_id": "NAT", "name": "National", "population": population}],
            "channels": channels,
            "correlations": correlations,
            "baseline": {
                "level_per_capita": level / population,
                "trend_per_year": trend_p * base_p / level * 365.25 / n_days,
                "weekly_amplitude": 0.0,
                "yearly_amplitude": coef * temp_var / level,
                "yearly_peak_day": peak_doy,
                "noise_sd": error_std / level,
                "geo_heterogeneity": 0.0,
            },
        }
    )

    # Calibrate true_roi: expected revenue / spend under siMMMulator's response.
    world = simulate(cfg)
    media = world.media.to_pydict()
    channel_col = np.array(media["channel_id"])
    imps_all = np.array(media["impressions"])
    spend_all = np.array(media["spend"])
    roi = {}
    for j, ch in enumerate(cfg.channels):
        sel = channel_col == ch.channel_id
        exposure = imps_all[sel] * (ch.ctr if extras[j][1] else 1.0)
        a = _geometric_raw(exposure, true_lambda_decay[j])
        g = round(a.min() + gamma_saturation[j] * (a.max() - a.min()), 4)
        alpha = alpha_saturation[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            resp = np.where(a > 0, a * a**alpha / (a**alpha + g**alpha), 0.0)
        roi[ch.channel_id] = extras[j][0] * revenue_per_conv * resp.sum() / spend_all[sel].sum()
    data = cfg.model_dump(mode="json")
    for ch in data["channels"]:
        ch["true_roi"] = float(roi[ch["channel_id"]])
    return WorldConfig.model_validate(data)


def _geometric_raw(x: np.ndarray, decay: float) -> np.ndarray:
    """siMMMulator step 5b: a_t = x_t + decay * a_{t-1} (not normalised)."""
    out = np.empty_like(x)
    acc = 0.0
    for t, v in enumerate(x):
        acc = v + decay * acc
        out[t] = acc
    return out


# --- Meridian-like ----------------------------------------------------------------


def meridian_like(*, seed: int = 0, n_geos: int = 40, n_weeks: int = 156) -> WorldConfig:
    """A geo-level world shaped like Meridian's simulated-data notebook: ~40 geos of very
    different sizes, three years, five paid channels with geometric adstock and Hill
    curves, two controls (competitor sales and a search-query index), and a weekly cycle.
    Daily here; aggregate to weeks for Meridian."""
    rng = np.random.default_rng(seed)
    pops = np.sort(rng.lognormal(mean=13.5, sigma=1.0, size=n_geos))[::-1]
    geos = [
        {"geo_id": f"Geo{i}", "name": f"Geo {i}", "population": int(max(p, 20_000))}
        for i, p in enumerate(pops)
    ]
    total_pop = sum(g["population"] for g in geos)
    per_capita = total_pop / 1e6
    specs = [
        ("channel0", "meta", 900, 1.4, 0.7, 2.5, 1.2, "calendar"),
        ("channel1", "google", 700, 2.1, 0.3, 1.0, 1.0, "demand_following"),
        ("channel2", "offline", 1200, 0.9, 0.85, 1.5, 2.0, "random_flights"),
        ("channel3", "tiktok", 400, 1.6, 0.5, 0.8, 1.5, "random_flights"),
        ("channel4", "pinterest", 250, 1.1, 0.6, 1.2, 0.8, "calendar"),
    ]
    channels = [
        _channel(
            cid,
            plat,
            spend * per_capita,
            roi,
            cpm={"meta": 9, "google": 25, "offline": 18, "tiktok": 7, "pinterest": 6}[plat],
            policy=pol,
            adstock=("geometric", {"decay": decay}, 0),
            saturation=("hill", {"half_sat": hs, "slope": slope}),
        )
        for cid, plat, spend, roi, decay, hs, slope, pol in specs
    ]
    return WorldConfig.model_validate(
        {
            "world_id": f"meridian-like-{seed}",
            "seed": seed,
            "preset": "meridian_notebook",
            "start_date": date(2021, 1, 4),
            "n_days": n_weeks * 7,
            "kpi_name": "revenue",
            "geos": geos,
            "channels": channels,
            "correlations": [{"channels": ["channel0", "channel4"], "rho": 0.4}],
            "baseline": {
                "level_per_capita": 0.012,
                "trend_per_year": 0.04,
                "weekly_amplitude": 0.12,
                "yearly_amplitude": 0.18,
                "noise_sd": 0.08,
                "geo_heterogeneity": 0.3,
            },
            "controls": [
                {"name": "competitor_spend", "effect": -0.08, "observed": True},
                {"name": "gqv", "effect": 0.3, "observed": True},
            ],
        }
    )


# --- demo brands (brief 7.3) ------------------------------------------------------


def us_dtc(*, seed: int = 0, n_days: int = 730) -> WorldConfig:
    """US direct-to-consumer brand: 50 states + DC, digital-heavy (~$33M/yr media,
    ~$150M/yr revenue). Search follows demand; TikTok launched in the second quarter."""
    channels = [
        _channel(
            "meta",
            "meta",
            42_000,
            1.8,
            cpm=11.5,
            ctr=0.009,
            adstock=("geometric", {"decay": 0.55}, 0),
            saturation=("hill", {"half_sat": 1.2, "slope": 1.1}),
        ),
        _channel(
            "google_search",
            "google",
            28_000,
            2.6,
            cpm=38.0,
            ctr=0.045,
            policy="demand_following",
            policy_params={"elasticity": 1.3, "noise_sd": 0.08},
            adstock=("geometric", {"decay": 0.2}, 0),
            saturation=("michaelis_menten", {"km": 0.8}),
        ),
        _channel(
            "tiktok",
            "tiktok",
            15_000,
            1.1,
            cpm=7.0,
            ctr=0.007,
            policy="random_flights",
            policy_params={"on_prob": 0.7, "mean_flight_days": 21},
            adstock=("weibull_pdf", {"shape": 1.8, "scale": 4.0}, 21),
            saturation=("hill", {"half_sat": 0.9, "slope": 1.5}),
            launch_day=100,
        ),
        _channel(
            "pinterest",
            "pinterest",
            5_000,
            0.7,
            cpm=5.5,
            ctr=0.004,
            policy="random_flights",
            policy_params={"on_prob": 0.5, "mean_flight_days": 14},
            adstock=("geometric", {"decay": 0.4}, 0),
        ),
    ]
    return WorldConfig.model_validate(
        {
            "world_id": f"us-dtc-{seed}",
            "seed": seed,
            "preset": "us_dtc",
            "start_date": date(2024, 1, 1),
            "n_days": n_days,
            "kpi_name": "revenue",
            "currency": "USD",
            "geos": _geos(US_STATES),
            "channels": channels,
            "correlations": [{"channels": ["meta", "pinterest"], "rho": 0.3}],
            "baseline": {
                "level_per_capita": 0.0012,
                "trend_per_year": 0.12,
                "weekly_amplitude": 0.08,
                "yearly_amplitude": 0.25,
                "noise_sd": 0.06,
                "geo_heterogeneity": 0.25,
            },
            "promos": [
                {"start_day": d, "days": 5, "lift": 0.35}
                for d in (332, 697)  # Thanksgiving to Cyber Monday, 2024 and 2025
                if d + 5 <= n_days
            ],
            "controls": [
                {"name": "price_index", "effect": -1.0, "observed": True},
                {"name": "holiday", "effect": 0.15, "observed": True},
            ],
        }
    )


def au_brand(*, seed: int = 0, n_days: int = 730) -> WorldConfig:
    """Australian brand: 8 states and territories (few regions, very uneven sizes, so geo
    tests are hard to design). National TV plus digital, in AUD."""
    channels = [
        _channel(
            "meta",
            "meta",
            9_000,
            1.6,
            cpm=9.0,
            adstock=("geometric", {"decay": 0.5}, 0),
        ),
        _channel(
            "google_search",
            "google",
            7_000,
            2.4,
            cpm=30.0,
            ctr=0.04,
            policy="demand_following",
            policy_params={"elasticity": 1.1},
            adstock=("geometric", {"decay": 0.2}, 0),
            saturation=("michaelis_menten", {"km": 1.0}),
        ),
        _channel(
            "youtube",
            "google",
            4_000,
            0.9,
            cpm=12.0,
            ctr=0.003,
            policy="random_flights",
            policy_params={"on_prob": 0.6, "mean_flight_days": 28},
            adstock=("weibull_cdf", {"shape": 1.2, "scale": 6.0}, 28),
        ),
        _channel(
            "tv",
            "offline",
            15_000,
            0.8,
            cpm=25.0,
            ctr=0.0,
            has_geo=False,
            policy="random_flights",
            policy_params={"on_prob": 0.5, "mean_flight_days": 28, "level_sd": 0.2},
            adstock=("delayed", {"decay": 0.8, "peak": 3.0}, 35),
            saturation=("hill", {"half_sat": 1.5, "slope": 2.0}),
        ),
    ]
    return WorldConfig.model_validate(
        {
            "world_id": f"au-brand-{seed}",
            "seed": seed,
            "preset": "au_brand",
            "start_date": date(2024, 7, 1),
            "n_days": n_days,
            "kpi_name": "revenue",
            "currency": "AUD",
            "geos": _geos(AU_STATES),
            "channels": channels,
            "baseline": {
                "level_per_capita": 0.004,
                "trend_per_year": 0.06,
                "weekly_amplitude": 0.1,
                "yearly_amplitude": 0.2,
                "noise_sd": 0.05,
                "geo_heterogeneity": 0.15,
            },
            "promos": [{"start_day": 360, "days": 4, "lift": 0.4}],  # EOFY-style sale
            "controls": [{"name": "holiday", "effect": 0.1, "observed": True}],
        }
    )


def enterprise(*, seed: int = 0, n_days: int = 1095) -> WorldConfig:
    """Enterprise retailer across the UK, Canada and Australia (30 regions): national-only
    TV and out-of-home, digital and retail media, store-sales KPI, promotions, price and
    competitor controls, a store-network expansion (level shift) and a weather driver the
    brand doesn't observe."""
    geos = _geos(UK_REGIONS + CA_PROVINCES + AU_STATES)
    channels = [
        _channel(
            "tv",
            "offline",
            140_000,
            0.9,
            cpm=22.0,
            ctr=0.0,
            has_geo=False,
            policy="random_flights",
            policy_params={"on_prob": 0.55, "mean_flight_days": 35, "level_sd": 0.25},
            adstock=("weibull_pdf", {"shape": 2.0, "scale": 7.0}, 42),
            saturation=("hill", {"half_sat": 1.3, "slope": 1.8}),
        ),
        _channel(
            "ooh",
            "offline",
            45_000,
            0.6,
            cpm=6.0,
            ctr=0.0,
            has_geo=False,
            policy="calendar",
            policy_params={"burst": 1.0},
            adstock=("geometric", {"decay": 0.8}, 0),
            saturation=("tanh", {"scale": 1.2}),
        ),
        _channel(
            "meta",
            "meta",
            35_000,
            1.5,
            cpm=10.0,
            adstock=("geometric", {"decay": 0.5}, 0),
        ),
        _channel(
            "google_search",
            "google",
            50_000,
            2.2,
            cpm=32.0,
            ctr=0.04,
            policy="demand_following",
            policy_params={"elasticity": 1.2},
            adstock=("geometric", {"decay": 0.15}, 0),
            saturation=("michaelis_menten", {"km": 0.9}),
        ),
        _channel(
            "retail_media",
            "amazon",
            20_000,
            1.9,
            cpm=14.0,
            ctr=0.006,
            policy="budget_capped",
            policy_params={"cap_multiple": 1.25},
            adstock=("geometric", {"decay": 0.3}, 0),
            launch_day=365,
        ),
    ]
    return WorldConfig.model_validate(
        {
            "world_id": f"enterprise-{seed}",
            "seed": seed,
            "preset": "enterprise",
            "start_date": date(2023, 1, 2),
            "n_days": n_days,
            "kpi_name": "store_sales",
            "currency": "USD",
            "geos": geos,
            "channels": channels,
            "correlations": [{"channels": ["tv", "ooh"], "rho": 0.5}],
            "baseline": {
                "level_per_capita": 0.006,
                "trend_per_year": 0.03,
                "weekly_amplitude": 0.15,
                "yearly_amplitude": 0.3,
                "noise_sd": 0.04,
                "geo_heterogeneity": 0.3,
            },
            "promos": [
                {"start_day": d, "days": 10, "lift": 0.25}
                for d in (150, 330, 515, 695, 880, 1060)
                if d + 10 <= n_days
            ],
            "breaks": [{"kind": "level_shift", "day": 540, "magnitude": 0.06}],
            "controls": [
                {"name": "price_index", "effect": -1.5, "observed": True},
                {"name": "competitor_spend", "effect": -0.05, "observed": True},
                {"name": "holiday", "effect": 0.2, "observed": True},
                {"name": "weather", "effect": 0.04, "observed": False},
            ],
        }
    )


def adversarial(*, seed: int = 0, n_days: int = 730) -> WorldConfig:
    """Data that genuinely can't answer the question: Meta and TikTok spend move together
    (rho >= 0.97) and both follow demand, which is partly driven by an unobserved
    search-interest confounder. The split between them is unidentifiable from
    observational data; their sum is, nationally and per geo (their geo splits and
    prices don't vary independently). The system should say so and recommend a test."""
    # Collinear where a geo model looks too: both split spend across geos by
    # population alone (no per-geo multipliers or daily jitter) and pay a fixed
    # CPM, so per-geo exposure is national spend times the same geo shares.
    common = {
        "policy": "demand_following",
        "policy_params": {
            "elasticity": 1.5,
            "noise_sd": 0.04,
            "persistence": 0.6,
            "geo_heterogeneity": 0.0,
            "geo_jitter": 0.0,
        },
        "adstock": ("geometric", {"decay": 0.5}, 0),
        "saturation": ("hill", {"half_sat": 1.0, "slope": 1.0}),
        "cpm_noise_sd": 0.0,
    }
    channels = [
        _channel("meta", "meta", 30_000, 2.5, cpm=11.0, **common),
        _channel("tiktok", "tiktok", 20_000, 0.5, cpm=7.0, **common),
        _channel(
            "google_search",
            "google",
            15_000,
            1.8,
            cpm=35.0,
            ctr=0.04,
            policy="calendar",
            adstock=("geometric", {"decay": 0.2}, 0),
        ),
    ]
    return WorldConfig.model_validate(
        {
            "world_id": f"adversarial-{seed}",
            "seed": seed,
            "preset": "adversarial",
            "start_date": date(2024, 1, 1),
            "n_days": n_days,
            "kpi_name": "revenue",
            "currency": "USD",
            "geos": _geos(US_STATES),
            "channels": channels,
            "correlations": [{"channels": ["meta", "tiktok"], "rho": 0.995}],
            "baseline": {
                "level_per_capita": 0.0009,
                "trend_per_year": 0.05,
                "weekly_amplitude": 0.05,
                "yearly_amplitude": 0.35,
                "noise_sd": 0.08,
                "geo_heterogeneity": 0.25,
            },
            "controls": [{"name": "gqv", "effect": 0.4, "observed": False}],
        }
    )


DEMO_BRANDS = {
    "us_dtc": us_dtc,
    "au_brand": au_brand,
    "enterprise": enterprise,
    "adversarial": adversarial,
}


# --- off-model variants -------------------------------------------------------------


def off_model_variants(base: WorldConfig) -> dict[str, WorldConfig]:
    """Variants of `base` built from blocks a standard MMM doesn't assume (brief 7.1),
    so truth recovery measures robustness rather than correct code:
    - `tanh`: every channel's saturation becomes tanh (scale 1);
    - `demand_following`: every channel's spend follows demand (elasticity 1.2);
    - `weibull`: every channel's carryover becomes a delayed Weibull density;
    - `tanh_demand`: tanh saturation and demand-following spend together."""

    def variant(name: str, *, tanh: bool = False, demand: bool = False, weibull: bool = False):
        data = base.model_dump(mode="json")
        data["world_id"] = f"{base.world_id}--{name}"
        data["preset"] = f"{base.preset or 'custom'}+{name}"
        for ch in data["channels"]:
            if tanh:
                ch["saturation"] = {"family": "tanh", "params": {"scale": 1.0}}
            if demand:
                ch["spend_policy"] = {
                    "kind": "demand_following",
                    "params": {"elasticity": 1.2, "noise_sd": 0.1},
                }
            if weibull:
                ch["adstock"] = {
                    "family": "weibull_pdf",
                    "params": {"shape": 2.0, "scale": 5.0},
                    "max_lag": 28,
                }
        return WorldConfig.model_validate(data)

    return {
        "tanh": variant("tanh", tanh=True),
        "demand_following": variant("demand_following", demand=True),
        "weibull": variant("weibull", weibull=True),
        "tanh_demand": variant("tanh_demand", tanh=True, demand=True),
    }
