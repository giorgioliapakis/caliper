"""Oracle: the `simmmulator` preset against facebookexperimental/siMMMulator 1.1.0.

Fixtures come from `oracles/simmmulator/generate_fixtures.R` (real siMMMulator in R).

1. Transforms (deterministic, rtol 1e-10): the engine's geometric adstock equals
   siMMMulator's step 5b up to the normalising factor (1 - decay), and its Hill curve
   with `times_exposure` equals step 5c given siMMMulator's half-saturation point.
2. Pipeline (deterministic, rtol 1e-10): inside a generated preset world, each channel's
   contribution is proportional to siMMMulator's steps 5b-6 applied to the world's own
   exposure.
3. Distribution: 40 preset worlds vs 40 siMMMulator demo runs. For each summary
   statistic, the seed means must agree within rtol 5% AND a two-sample z-test on the
   seed means must give |z| <= 4.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from oracles.harness import assert_matches, load_reference, tolerance

engine = pytest.importorskip("_caliper_engine")

Z_MAX = 4.0


def _geometric_raw(x: np.ndarray, decay: float) -> np.ndarray:
    out = np.empty_like(x)
    acc = 0.0
    for t, v in enumerate(x):
        acc = v + decay * acc
        out[t] = acc
    return out


def _hill_times_x(a: np.ndarray, k: float, alpha: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, a * a**alpha / (a**alpha + k**alpha), 0.0)


def test_transforms_match_simmmulator():
    ref = load_reference("simmmulator", "transforms")
    inp, out = ref["inputs"], ref["outputs"]
    for i, ch in enumerate(inp["channels"]):
        lam, alpha = inp["lambda"][i], inp["alpha"][i]
        x = np.asarray(inp["x"][ch], dtype=float)
        ad = json.dumps({"family": "geometric", "params": {"decay": lam}, "max_lag": 0})
        ours = engine.world_adstock(x, ad) / (1 - lam)
        assert_matches("simmmulator_transforms", ours, out["adstocked"][ch])

        a = np.asarray(out["adstocked"][ch], dtype=float)
        sat = {
            "family": "hill",
            "params": {"half_sat": out["gamma_trans"][ch], "slope": alpha, "times_exposure": 1},
        }
        ours = engine.world_saturation(a, json.dumps(sat), xi=1.0)
        assert_matches("simmmulator_transforms", ours, out["diminished"][ch])


def test_range_gamma_reproduces_simmmulator_half_saturation():
    ref = load_reference("simmmulator", "transforms")
    inp, out = ref["inputs"], ref["outputs"]
    for i, ch in enumerate(inp["channels"]):
        a = np.asarray(out["adstocked"][ch], dtype=float)
        k = a.min() + inp["gamma"][i] * (a.max() - a.min())
        # siMMMulator rounds its half-saturation point to 4 decimals.
        assert round(k, 4) == pytest.approx(out["gamma_trans"][ch], abs=1e-9)
        sat = {
            "family": "hill",
            "params": {
                "range_gamma": inp["gamma"][i],
                "slope": inp["alpha"][i],
                "times_exposure": 1,
            },
        }
        ours = engine.world_saturation(a, json.dumps(sat), xi=1.0)
        assert_matches("simmmulator_transforms", ours, _hill_times_x(a, k, inp["alpha"][i]))


def _preset(seed: int, **overrides):
    from caliper_sim.worlds.presets import simmmulator

    p = load_reference("simmmulator", "distribution")["inputs"]["params"]
    na = load_reference("simmmulator", "distribution")["inputs"]["na_marker"]

    def opt(v):
        return [None if x == na else x for x in v]

    kwargs = {
        k: p[k]
        for k in (
            "years",
            "true_cvr",
            "revenue_per_conv",
            "base_p",
            "trend_p",
            "temp_var",
            "temp_coef_mean",
            "temp_coef_sd",
            "error_std",
            "campaign_spend_mean",
            "campaign_spend_std",
            "max_min_proportion_on_each_channel",
            "mean_noisy_cpm_cpc",
            "std_noisy_cpm_cpc",
            "mean_noisy_cvr",
            "std_noisy_cvr",
            "true_lambda_decay",
            "alpha_saturation",
            "gamma_saturation",
        )
    }
    kwargs.update(true_cpm=opt(p["true_cpm"]), true_cpc=opt(p["true_cpc"]))
    kwargs.update(overrides)
    return simmmulator(seed=seed, **kwargs)


def test_generated_contributions_follow_simmmulator_steps_5_to_6():
    from caliper_sim.worlds import simulate

    cfg = _preset(3)
    data = cfg.model_dump(mode="json")
    for ch in data["channels"]:
        ch["effect_noise_sd"] = 0.0
    cfg = type(cfg).model_validate(data)
    w = simulate(cfg)
    media, contrib = w.media.to_pydict(), w.contributions.to_pydict()
    for ch in cfg.channels:
        sel = np.array(media["channel_id"]) == ch.channel_id
        exposure = np.array(media["impressions"])[sel]
        a = _geometric_raw(exposure, ch.adstock.params["decay"])
        p = ch.saturation.params
        k = a.min() + p["range_gamma"] * (a.max() - a.min())
        expected = _hill_times_x(a, k, p["slope"])
        got = np.array(contrib["value"])[np.array(contrib["channel_id"]) == ch.channel_id]
        scale = got.sum() / expected.sum()
        assert_matches("simmmulator_transforms", got, scale * expected)


def _delivery_sd(m: dict, c: str, click: bool) -> float:
    """Sd of the realised daily CPM (impression channels) or CPC (click channels)."""
    ch = np.array(m["channel_id"])
    spend = np.array(m["spend"])[ch == c]
    media = np.array(m["clicks" if click else "impressions"])[ch == c]
    ok = media > 0
    unit = spend[ok] / media[ok]
    return float(np.std(unit if click else unit * 1000, ddof=1))


def _stats(seed: int, **overrides) -> dict[str, float]:
    from caliper_sim.worlds import simulate

    w = simulate(_preset(seed, **overrides))
    k, m = w.kpi.to_pydict(), w.media.to_pydict()
    s = {
        "baseline_mean": np.mean(k["baseline"]),
        "baseline_sd": np.std(k["baseline"], ddof=1),
        "revenue_mean": np.mean(k["true_value"]),
        "revenue_sd": np.std(k["true_value"], ddof=1),
    }
    ch = np.array(m["channel_id"])
    spend = {}
    for t in w.truth.channels:
        c = t.channel_id
        x = np.array(m["spend"])[ch == c]
        spend[c] = x
        s[f"spend_mean_{c}"] = x.mean()
        s[f"spend_sd_{c}"] = x.std(ddof=1)
        s[f"roi_{c}"] = t.roi - 1  # siMMMulator reports net ROI
        if c == "search":
            s["clicks_mean_search"] = np.array(m["clicks"])[ch == c].mean()
            s["cpc_sd_search"] = _delivery_sd(m, c, click=True)
        else:
            s[f"impressions_mean_{c}"] = np.array(m["impressions"])[ch == c].mean()
            s[f"cpm_sd_{c}"] = _delivery_sd(m, c, click=False)
    s["spend_corr_facebook_tv"] = np.corrcoef(spend["facebook"], spend["tv"])[0, 1]
    s["spend_corr_facebook_search"] = np.corrcoef(spend["facebook"], spend["search"])[0, 1]
    return s


def _compare(summary: dict, runs: list[dict[str, float]]) -> list[str]:
    rtol = tolerance("simmmulator_distribution").rtol
    failures = []
    for key, r in summary.items():
        v = np.array([run[key] for run in runs])
        se = np.sqrt(v.var(ddof=1) / len(v) + r["sd"] ** 2 / r["n"])
        z = abs(v.mean() - r["mean"]) / se if se > 0 else 0.0
        rel = abs(v.mean() - r["mean"]) / abs(r["mean"])
        if z > Z_MAX or rel > rtol:
            failures.append(
                f"{key}: ours {v.mean():.6g} ref {r['mean']:.6g} z={z:.2f} rel={rel:.3%}"
            )
    return failures


def test_preset_matches_simmmulator_in_distribution():
    ref = load_reference("simmmulator", "distribution")
    runs = [_stats(s) for s in ref["inputs"]["seeds"]]
    failures = _compare(ref["outputs"]["summary"], runs)
    assert not failures, failures


def test_delivery_variance_follows_std_noisy_cpm_cpc():
    """siMMMulator at a non-default `std_noisy_cpm_cpc` (10x-20x the demo's):
    realised CPM/CPC spread and media means still match in distribution."""
    ref = load_reference("simmmulator", "delivery")
    std = ref["inputs"]["params"]["std_noisy_cpm_cpc"]
    runs = [_stats(s, std_noisy_cpm_cpc=std) for s in ref["inputs"]["seeds"]]
    failures = _compare(ref["outputs"]["summary"], runs)
    assert not failures, failures


def test_std_noisy_cpm_cpc_changes_delivery_and_zero_means_fixed_prices():
    from caliper_sim.worlds import simulate

    flat = simulate(_preset(3, std_noisy_cpm_cpc=(0, 0, 0))).media.to_pydict()
    noisy = simulate(_preset(3, std_noisy_cpm_cpc=(0.3, 3, 0.03))).media.to_pydict()
    assert flat["spend"] == noisy["spend"], "price noise doesn't change spend"
    for c, click in (("facebook", False), ("tv", False), ("search", True)):
        assert _delivery_sd(flat, c, click) < 1e-9
        assert _delivery_sd(noisy, c, click) > 0.01
    with pytest.raises(ValueError, match="std_noisy_cpm_cpc"):
        _preset(3, std_noisy_cpm_cpc=(-1, 0, 0))
