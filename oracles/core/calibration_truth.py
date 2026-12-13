"""Truth check for experiment calibration (D203): on simulated worlds with a known
intervention, does an experiment of known precision move the posterior by the amount
Bayes' rule says, toward the truth when it is unbiased and away from it when not?

One world: `caliper_sim.worlds.simulate` (the Rust generator), 10 geos x 104 periods
(a simulated step is read as one week, as in bench/stacking), three channels with
geometric adstock (decay 0.5) and Hill saturation, one observed control. The known
intervention zeroes the calibrated channel's spend in every geo for 8 weeks (the
first 8 live weeks from week 40); with
common random numbers, the change in its contributions over the whole history over
the spend removed is the true ROI of that period's media, carryover included:
exactly what a calibrated ROI prior is about (Meridian's `roi_calibration_period`).

Three fits share the same spec, data and calibration period, and differ only in the
channel's ROI prior:
- `base`: Meridian's default LogNormal(0.2, 0.9);
- `unbiased`: an experiment reading truth + noise, noise ~ Normal(0, se);
- `biased`: an experiment reading truth x `bias` + the same noise.

The likelihood is the same in all three, so the calibrated posterior is the base
posterior reweighted by new prior / old prior on roi_m. That reweighting (Pareto
smoothed, with its k-hat) is the expected posterior; each calibrated fit's mean of
roi_m and of the channel's reported ROI must match it within Monte Carlo error. The
experiments are built as rows of the data contract's `experiments` table and go
through `caliper.calibration.calibrate`, so the whole path is tested.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

import _caliper_engine as engine
from caliper.calibration import calibrate
from caliper.contracts import ModelSpec, WorldConfig
from caliper.contracts.data import KpiDefinition
from caliper.contracts.world import Intervention
from caliper.engines import MMMDataset
from caliper.engines.caliper_rust import ENGINE
from caliper_sim.worlds import simulate

N_GEOS, N_WEEKS = 10, 104
START = date(2024, 1, 1)
CHANNELS = [
    # id, platform, mean spend per step, true roi, hill half_sat, slope
    ("search", "google", 600.0, 2.0, 1.2, 1.0),
    ("social", "meta", 800.0, 1.2, 1.0, 1.0),
    ("video", "tiktok", 400.0, 0.8, 0.8, 1.0),
]
CONTROL = "competitor_spend"
TARGET = "social"
WINDOW_WEEKS = 8  # the experiment's length
WINDOW_FROM = 40  # it starts at the first week from here when the channel is live
KPI = KpiDefinition(name="revenue", is_revenue=True)
DEFAULT_PRIOR = (0.2, 0.9)


def world_config(seed: int) -> WorldConfig:
    rng = np.random.default_rng(2000 + seed)
    pops = np.sort(rng.lognormal(13.0, 0.8, N_GEOS))[::-1]
    per_capita = pops.sum() / 1e6
    channels = [
        {
            "channel_id": cid,
            "platform": plat,
            "has_geo": True,
            "mean_daily_spend": spend * per_capita,
            "cpm": 10.0,
            "ctr": 0.01,
            "spend_policy": {"kind": "random_flights", "params": {}},
            "adstock": {"family": "geometric", "params": {"decay": 0.5}, "max_lag": 8},
            "saturation": {"family": "hill", "params": {"half_sat": hs, "slope": s}},
            "true_roi": roi,
            "launch_day": 0,
            "effect_noise_sd": 0.0,
            "cpm_noise_sd": 0.05,
            "ctr_noise_sd": 0.1,
        }
        for cid, plat, spend, roi, hs, s in CHANNELS
    ]
    return WorldConfig.model_validate(
        {
            "world_id": f"calibration-{seed}",
            "seed": seed,
            "start_date": START,
            "n_days": N_WEEKS,
            "geos": [
                {"geo_id": f"G{i}", "name": f"Geo {i}", "population": int(p)}
                for i, p in enumerate(pops)
            ],
            "channels": channels,
            "baseline": {
                "level_per_capita": 0.01,
                "trend_per_year": 0.05,
                "weekly_amplitude": 0.0,
                "yearly_amplitude": 0.0,
                "noise_sd": 0.06,
                "geo_heterogeneity": 0.3,
            },
            "controls": [{"name": CONTROL, "effect": -0.15, "observed": True}],
        }
    )


def _dataset(world) -> MMMDataset:
    cfg = world.config
    geos = [g.geo_id for g in cfg.geos]
    chans = [c.channel_id for c in cfg.channels]
    gi = {g: i for i, g in enumerate(geos)}
    ci = {c: i for i, c in enumerate(chans)}
    spend = np.zeros((len(geos), N_WEEKS, len(chans)))
    m = world.media.to_pydict()
    for d, g, c, s in zip(m["date"], m["geo_id"], m["channel_id"], m["spend"], strict=True):
        spend[gi[g], (d - START).days, ci[c]] += s
    kpi = np.zeros((len(geos), N_WEEKS))
    k = world.kpi.to_pydict()
    for d, g, v in zip(k["date"], k["geo_id"], k["value"], strict=True):
        kpi[gi[g], (d - START).days] = v
    controls = np.zeros((len(geos), N_WEEKS, 1))
    c = world.controls.to_pydict()
    for d, g, n, v in zip(c["date"], c["geo_id"], c["control_name"], c["value"], strict=True):
        if n == CONTROL:
            controls[gi[g], (d - START).days, 0] = v
    return MMMDataset(
        dates=[START + timedelta(weeks=t) for t in range(N_WEEKS)],
        geos=geos,
        channels=chans,
        kpi=kpi,
        spend=spend,
        population=np.array([float(g.population) for g in cfg.geos]),
        controls=controls,
        control_names=[CONTROL],
    )


def _contribution(world, channel: str) -> float:
    c = world.contributions.to_pydict()
    return float(sum(v for ch, v in zip(c["channel_id"], c["value"], strict=True) if ch == channel))


class NoSpendInWindowError(ValueError):
    pass


@dataclass
class World:
    seed: int
    data: MMMDataset
    window: tuple[int, int]  # the experiment's weeks [a, b)
    truth_window_roi: float  # ROI of the experiment period's spend, carryover included
    truth_roi: float  # ROI over the whole history (the reported ROI's truth)


def _window(data: MMMDataset) -> tuple[int, int]:
    """The experiment's weeks: the first WINDOW_WEEKS-week span from WINDOW_FROM on in
    which the channel has spend every week (a test is run while a channel is live)."""
    j = data.channels.index(TARGET)
    live = data.spend[:, :, j].sum(0) > 0
    for a in range(WINDOW_FROM, N_WEEKS - WINDOW_WEEKS - 8):
        if live[a : a + WINDOW_WEEKS].all():
            return a, a + WINDOW_WEEKS
    raise NoSpendInWindowError(f"{TARGET} is never live for {WINDOW_WEEKS} weeks in a row")


def make_world(seed: int) -> World:
    cfg = world_config(seed)
    base = simulate(cfg)
    geos = [g.geo_id for g in cfg.geos]
    data = _dataset(base)
    window = _window(data)
    dark = simulate(
        cfg,
        [
            Intervention(
                channel_id=TARGET,
                geo_ids=geos,
                start_day=window[0],
                end_day=window[1],
                spend_multiplier=0.0,
                label="calibration truth: go dark everywhere",
            )
        ],
    )
    j = data.channels.index(TARGET)
    removed = float(data.spend[:, window[0] : window[1], j].sum())
    if removed <= 0:
        raise NoSpendInWindowError(f"world {seed}: {TARGET} has no spend in the experiment window")
    lost = _contribution(base, TARGET) - _contribution(dark, TARGET)
    truth = next(c.roi for c in base.truth.channels if c.channel_id == TARGET)
    return World(
        seed=seed, data=data, window=window, truth_window_roi=lost / removed, truth_roi=truth
    )


def spec(draws: int, seed: int) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "channels": [
                {
                    "name": cid,
                    "spend_column": cid,
                    "adstock": {"family": "geometric", "max_lag": 8},
                }
                for cid, *_ in CHANNELS
            ],
            "controls": [CONTROL],
            "knots": 26,
            "sampler": {"chains": 4, "warmup": draws, "draws": draws, "seed": seed},
        }
    )


def experiment(world: World, roi: float, se: float, eid: str) -> dict:
    """A row of the data contract's `experiments` table: ROI with a 90% interval."""
    z = 1.6448536269514722
    return {
        "experiment_id": eid,
        "channel_id": TARGET,
        "kind": "go_dark",
        "start_date": (START + timedelta(weeks=world.window[0])).isoformat(),
        "end_date": (START + timedelta(weeks=world.window[1]) - timedelta(days=1)).isoformat(),
        "kpi_name": "revenue",
        "estimate": roi,
        "ci_low": roi - z * se,
        "ci_high": roi + z * se,
        "ci_level": 0.9,
        "unit": "roi",
    }


def _lognormal_logpdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    lx = np.log(x)
    return -lx - math.log(sigma) - 0.5 * math.log(2 * math.pi) - 0.5 * ((lx - mu) / sigma) ** 2


def _mean_mcse(draws: np.ndarray) -> tuple[float, float]:
    return float(np.mean(draws)), float(engine.mcse_mean(draws))


def run(seed: int, draws: int, se_rel: float = 0.15, bias: float = 1.6) -> dict:
    """Base, unbiased and biased fits on one world, with the expected (reweighted) posteriors."""
    w = make_world(seed)
    rng = np.random.default_rng(10_000 + seed)
    se = se_rel * w.truth_window_roi
    noise = float(rng.normal(0.0, se))
    readings = {
        "unbiased": w.truth_window_roi + noise,
        "biased": w.truth_window_roi * bias + noise,
    }
    s0 = spec(draws, seed)
    # The base fit has the same calibration period with the default prior: an
    # experiment whose prior is Meridian's default (calibrate, then reset the prior).
    # Meridian's rule (D202): this bench (D203) checks the replacement prior; the
    # product rule (D258) is checked in service/tests/test_calibration.py.
    cal, _ = calibrate(
        s0, w.data, [experiment(w, readings["unbiased"], se, "probe")], KPI, prior="meridian"
    )
    j = [c.name for c in s0.channels].index(TARGET)
    ch = cal.channels[j]
    from caliper.contracts.spec import LogNormalPrior

    base_spec = cal.model_copy(
        update={
            "channels": [
                c
                if c.name != TARGET
                else ch.model_copy(
                    update={
                        "roi_prior": LogNormalPrior(mu=DEFAULT_PRIOR[0], sigma=DEFAULT_PRIOR[1])
                    }
                )
                for c in cal.channels
            ]
        }
    )
    fits = {"base": ENGINE.fit(base_spec, w.data)}
    priors = {}
    for name, reading in readings.items():
        sp, rep = calibrate(s0, w.data, [experiment(w, reading, se, name)], KPI, prior="meridian")
        assert [c.channel for c in rep.channels] == [TARGET], rep
        priors[name] = sp.channels[j].roi_prior
        fits[name] = ENGINE.fit(sp, w.data)

    key = f"roi_m.{j + 1}"
    base_roi_m = np.asarray(fits["base"].draws[key])
    base_roi = np.asarray(fits["base"].draws["roi"])[:, :, j]
    out: dict = {
        "seed": seed,
        "truth_window_roi": w.truth_window_roi,
        "truth_roi": w.truth_roi,
        "window": list(w.window),
        "experiment_se": se,
        "readings": readings,
        "fits": {},
    }
    for name, f in fits.items():
        rm, rm_se = _mean_mcse(np.asarray(f.draws[key]))
        rr, rr_se = _mean_mcse(np.asarray(f.draws["roi"])[:, :, j])
        out["fits"][name] = {
            "roi_m": rm,
            "roi_m_mcse": rm_se,
            "roi_m_sd": float(np.std(f.draws[key])),
            "roi": rr,
            "roi_mcse": rr_se,
            "converged": f.diagnostics.converged,
            "rhat_max": f.diagnostics.rhat_max,
            "divergences": f.extra["divergences"],
            "seconds": f.wall_seconds,
        }
    flat_m = base_roi_m.reshape(-1)
    for name in readings:
        p = priors[name]
        log_r = _lognormal_logpdf(flat_m, p.mu, p.sigma) - _lognormal_logpdf(flat_m, *DEFAULT_PRIOR)
        lw, khat, _ = engine.psislw(log_r)
        wts = np.exp(np.asarray(lw) - np.max(lw))
        wts /= wts.sum()
        ess_is = 1.0 / float(np.sum(wts**2))
        exp_m = float(np.sum(wts * flat_m))
        exp_r = float(np.sum(wts * base_roi.reshape(-1)))
        sd_m = math.sqrt(float(np.sum(wts * (flat_m - exp_m) ** 2)))
        sd_r = math.sqrt(float(np.sum(wts * (base_roi.reshape(-1) - exp_r) ** 2)))
        # MCSE of a self-normalised IS mean, with the base chain's autocorrelation
        # folded in through its bulk ESS.
        n_eff = min(ess_is, float(engine.ess_bulk(base_roi_m)) * ess_is / flat_m.size)
        fit = out["fits"][name]
        z_m = (fit["roi_m"] - exp_m) / math.hypot(fit["roi_m_mcse"], sd_m / math.sqrt(n_eff))
        z_r = (fit["roi"] - exp_r) / math.hypot(fit["roi_mcse"], sd_r / math.sqrt(n_eff))
        fit.update(
            {
                "expected_roi_m": exp_m,
                "expected_roi": exp_r,
                "is_khat": float(khat),
                "is_ess": ess_is,
                "z_roi_m": z_m,
                "z_roi": z_r,
                "prior": {"mu": p.mu, "sigma": p.sigma},
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    rows = []
    for seed in args.seeds:
        try:
            r = run(seed, args.draws)
        except NoSpendInWindowError as e:
            print(f"{e}: skipped")
            continue
        rows.append(r)
        t = r["truth_window_roi"]
        print(f"world {seed}: truth (window) {t:.3f}, experiment se {r['experiment_se']:.3f}")
        for name, f in r["fits"].items():
            extra = ""
            if "expected_roi_m" in f:
                extra = (
                    f" expected {f['expected_roi_m']:.3f} z={f['z_roi_m']:+.2f}"
                    f" (roi z={f['z_roi']:+.2f}, k-hat {f['is_khat']:.2f}, IS ESS {f['is_ess']:.0f})"
                )
            print(
                f"  {name:8s} roi_m {f['roi_m']:.3f} ± {f['roi_m_sd']:.3f} "
                f"|err| {abs(f['roi_m'] - t):.3f}{extra} "
                f"converged={f['converged']} (r-hat {f['rhat_max']:.3f}, "
                f"{f['divergences']} div) {f['seconds']:.0f}s"
            )
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2, default=float) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
