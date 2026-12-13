"""Short tests, long-run value: carrying a test past its window (D235, D240).

A geo test of a few weeks measures the KPI the channel moves during the test. In a
world with a growth loop (word of mouth, referrals, public profiles) each unit the
channel brings brings more units later, through the loop. Some of those arrive
inside the test window, and the readout already counts them; the rest arrive after
it. The truth the lab scores against counts all of them (business truth: the long
run; estimand: contributions over the history, which include the loop units that
arrived within it).

The MMM is already on that long-run scale, roughly: loop units arrive while spend
is running, so the regression credits them to the channels (on 12 dev worlds per
model its ROI was above business truth, not below it; docs/research/
saas-experiments.md). So the lab carries the *tests* to the long run before pooling
them with the MMM, not the pooled result.

The factor is window-specific (D240). Let a test change the channel's direct
first-stage units at a constant rate over its `L` days. Through the loop's
renewal equation `x = d + k g * x` (g the loop's delay distribution: the lags of
the stages up to the loop's source, then the referral lag), the window holds
`W = sum_{t<L} x_t` units, and the whole future `L / (1 - k)`. The test's iROAS is
multiplied by `L / ((1 - k) W)`, which is `1 / (1 - k)` only for a test so short
that no loop unit arrives inside it, and tends to 1 for a long one. Scaling by
`1 / (1 - k)` double counts the loop units the window saw: with k = 0.7, a 20-day
referral lag and a 56-day test, by about 50%.

A brand knows its lags from its own product data (time to activate, time from a
profile going live to the signups it brings) and estimates k (referred signups per
active user); the lab gives it the world's lags and k with a log-normal error of
`LOOP_K_CV` (an assumption). That error is one error shared by every test of the
brand, so carried tests are correlated (D241): `pooled` integrates the one k out
of the tests' joint likelihood (`marginal_logw`, over quantiles of the brand's
belief), and its Gaussian fallback uses their joint covariance (`carry_tests`:
independent readout errors plus a rank-one term for the shared k). Worlds without a loop have no
estimate and no `pooled_lr` arm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from caliper.contracts import WorldConfig
from caliper_sim.lab.score import Arm, arm_from_draws

#: How well a brand knows its loop's viral coefficient: the sd of log(k_hat / k).
#: Assumed: referral tracking (invite links, "how did you hear", profile-visit
#: attribution) undercounts or overcounts the loop by about a quarter.
LOOP_K_CV = 0.25
#: The brand's estimate is capped here (a loop at 0.95 or above would explode).
K_HAT_MAX = 0.9
#: Days of loop delay kept in the kernel (its tail mass is below 1e-9 for the
#: worlds' lags; checked when built).
KERNEL_DAYS = 4000
Z90 = 1.6448536269514722


def loop_gain(cfg: WorldConfig) -> float | None:
    """The world's true viral coefficient k (as the generator computes it), or None."""
    f = cfg.funnel
    if f is None or f.organic is None or f.organic.strength <= 0:
        return None
    names = [s.name for s in f.stages]
    src = names.index(f.organic.source_stage)
    k = f.organic.strength
    for s in f.stages[1 : src + 1]:
        k *= s.rate
    return float(k)


def _filter(x: np.ndarray, family: str, mean_days: float, shape: int) -> np.ndarray:
    """The generator's causal lag filter (`engine/worlds/src/funnel.rs`, `LagFilter`):
    `shape` geometric filters `y_t = (1 - q) x_t + q y_{t-1}`, q = m / (1 + m) with
    m = mean_days / shape; `none` passes through."""
    if family == "none":
        return x
    k = 1 if family == "geometric" else int(shape)
    per = mean_days / k
    q = per / (1.0 + per)
    y = x
    for _ in range(k):
        out = np.empty_like(y)
        s = 0.0
        for t, v in enumerate(y):
            s = (1.0 - q) * v + q * s
            out[t] = s
        y = out
    return y


def loop_kernel(cfg: WorldConfig, days: int = KERNEL_DAYS) -> np.ndarray | None:
    """The loop's delay distribution g (sums to 1): of the first-stage units one
    first-stage unit brings back through the loop, the share arriving `d` days later.
    Built by pushing an impulse through the generator's own filters: the stage lags
    up to the loop's source stage, then the referral lag (`W(t+1) = q W(t) + (1 - q)
    source(t)`, so at least a day)."""
    f = cfg.funnel
    if loop_gain(cfg) is None:
        return None
    names = [s.name for s in f.stages]
    src = names.index(f.organic.source_stage)
    x = np.zeros(days)
    x[0] = 1.0
    for s in f.stages[1 : src + 1]:
        fam = getattr(s.lag.family, "value", s.lag.family)
        x = _filter(x, fam, s.lag.mean_days, s.lag.shape)
    q = 1.0 - 1.0 / f.organic.mean_lag_days
    w = np.zeros(days)
    acc = 0.0
    for t in range(days - 1):
        acc = q * acc + (1.0 - q) * x[t]
        w[t + 1] = acc
    tail = 1.0 - w.sum()
    if tail > 1e-6:
        raise ValueError(f"loop kernel loses {tail:.2e} of its mass past {days} days")
    return w / w.sum()


def window_multiplier(k: float, kernel: np.ndarray, days: int) -> float:
    """All-time units over the units a `days`-long test window sees, for a constant
    direct change over the window, through a loop of gain k and delay kernel g."""
    if k <= 0:
        return 1.0
    x = np.zeros(days)
    for t in range(days):
        x[t] = 1.0 + k * float(np.dot(kernel[1 : t + 1], x[:t][::-1]))
    return days / ((1.0 - k) * float(x.sum()))


@dataclass
class LoopEstimate:
    """The brand's estimate of its loop: k (true, for the record), its estimate
    k_hat, the delay kernel, and the error of log k_hat."""

    k: float
    k_hat: float
    kernel: np.ndarray
    sd_log_k: float = LOOP_K_CV

    def multiplier(self, days: int, k: float | None = None) -> float:
        return window_multiplier(self.k_hat if k is None else k, self.kernel, days)

    def sd_log(self, days: int) -> float:
        """The sd of log multiplier from the error in k (delta method, numerically)."""
        h = 1e-4
        up = math.log(self.multiplier(days, self.k_hat * math.exp(h)))
        dn = math.log(self.multiplier(days, self.k_hat * math.exp(-h)))
        return self.sd_log_k * abs(up - dn) / (2 * h)

    def record(self, days: tuple[int, ...] = (21, 28, 42, 56)) -> dict:
        return {
            "k": self.k,
            "k_hat": self.k_hat,
            "long_run_multiplier": 1.0 / (1.0 - self.k_hat),
            "kernel_mean_days": float(np.dot(np.arange(len(self.kernel)), self.kernel)),
            "window_multiplier": {str(d): self.multiplier(d) for d in days},
        }


def loop_estimate(cfg: WorldConfig, seed: int) -> LoopEstimate | None:
    """The brand's loop estimate: k_hat = k exp(LOOP_K_CV z - LOOP_K_CV^2 / 2) (mean
    unbiased, capped at K_HAT_MAX), deterministic in `seed`; None without a loop."""
    k = loop_gain(cfg)
    if k is None:
        return None
    z = float(np.random.default_rng([seed, 0x100F]).standard_normal())
    k_hat = min(k * math.exp(LOOP_K_CV * z - LOOP_K_CV**2 / 2), K_HAT_MAX)
    return LoopEstimate(k=k, k_hat=k_hat, kernel=loop_kernel(cfg))


def loop_multiplier(cfg: WorldConfig, seed: int) -> dict | None:
    """The long-run multiplier 1 / (1 - k_hat) and the sd of its log (the rejected
    D235 scaling, kept for the analysis that rejected it)."""
    k = loop_gain(cfg)
    if k is None:
        return None
    z = float(np.random.default_rng([seed, 0x100F]).standard_normal())
    k_hat = min(k * math.exp(LOOP_K_CV * z - LOOP_K_CV**2 / 2), K_HAT_MAX)
    return {
        "k": k,
        "k_hat": k_hat,
        "multiplier": 1.0 / (1.0 - k_hat),
        "sd_log": LOOP_K_CV * k_hat / (1.0 - k_hat),
    }


def carry_tests(
    tests: list[tuple[str, float, float, int]], est: LoopEstimate | None
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Tests `(channel, iroas, se, days)` carried to the long run: (channels, means,
    covariance). Each mean is the iROAS times its window's multiplier; the covariance
    is the readouts' own (independent) variances times the multipliers squared, plus
    the shared error in k: `cov_ij += m_i m_j s_i s_j` with `m` the carried means and
    `s` the sd of each log multiplier."""
    chans = [t[0] for t in tests]
    if est is None:
        obs = np.array([t[1] for t in tests], float)
        return chans, obs, np.diag(np.array([t[2] for t in tests], float) ** 2)
    m = np.array([est.multiplier(int(t[3])) for t in tests])
    s = np.array([est.sd_log(int(t[3])) for t in tests])
    obs = m * np.array([t[1] for t in tests], float)
    se = m * np.array([t[2] for t in tests], float)
    v = obs * s
    return chans, obs, np.diag(se**2) + np.outer(v, v)


#: Points of the brand's belief about k integrated over (quantiles of log k).
K_GRID = 64


def k_grid(est: LoopEstimate, n: int = K_GRID) -> np.ndarray:
    """Equal-weight quantiles of the brand's belief k = k_hat exp(LOOP_K_CV z), capped
    below the generator's explosive limit."""
    from statistics import NormalDist

    z = np.array([NormalDist().inv_cdf((j + 0.5) / n) for j in range(n)])
    return np.minimum(est.k_hat * np.exp(est.sd_log_k * z), 0.94)


def marginal_logw(x: np.ndarray, tests: list[tuple[str, float, float, int]], est) -> np.ndarray:
    """(N,) log likelihood of the tests' window readouts given each draw's long-run ROI
    `x` (N, k), with the shared k integrated out over `k_grid`: a test reads
    `roi / m(k, days)` with its own standard error, so per k the carried test
    `m y` measures roi with error `m se`, and every test uses the same k."""
    y = np.array([t[1] for t in tests], float)
    se = np.array([t[2] for t in tests], float)
    days = [int(t[3]) for t in tests]
    if est is None:
        return -0.5 * (((x - y) / se) ** 2).sum(axis=1)
    ks = k_grid(est)
    ll = np.empty((x.shape[0], len(ks)))
    for j, k in enumerate(ks):
        m = np.array([est.multiplier(d, float(k)) for d in days])
        ll[:, j] = -0.5 * (((x - m * y) / (m * se)) ** 2).sum(axis=1)
    top = ll.max(axis=1, keepdims=True)
    return top[:, 0] + np.log(np.exp(ll - top).mean(axis=1))


def pooled(
    channels: list[str],
    roi: np.ndarray,
    mroi: np.ndarray,
    tests: list[tuple[str, float, float, int]],
    est: LoopEstimate | None,
    min_ess: float,
) -> tuple[Arm, dict]:
    """The MMM posterior updated by window tests `(channel, iroas, se, days)` carried to
    the long run through one shared, uncertain k (D241). Importance reweighting of the
    joint draws by the likelihood with k integrated out (`marginal_logw`) when at least
    `min_ess` effective draws remain; otherwise the linear Gaussian update of every
    channel's ROI on the carried tests with their joint covariance (`carry_tests`),
    mROI scaled by the same factor as each channel's ROI."""
    tests = [t for t in tests if t[0] in channels]
    if not tests:
        return arm_from_draws(channels, roi, mroi), {"tests_used": 0, "method": "none"}
    tested, obs, cov = carry_tests(tests, est)
    x = roi[:, [channels.index(c) for c in tested]]
    logw = marginal_logw(x, tests, est)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    ess = float(1.0 / np.sum(w**2))
    info = {"tests_used": len(tested), "ess": ess}
    if ess >= min_ess:
        return arm_from_draws(channels, roi, mroi, w), info | {"method": "reweight"}
    mx, my = x.mean(axis=0), roi.mean(axis=0)
    xc, yc = x - mx, roi - my
    n = len(x) - 1
    gain = (yc.T @ xc / n) @ np.linalg.inv(xc.T @ xc / n + cov)
    mean = my + gain @ (obs - mx)
    var = np.maximum(yc.var(axis=0, ddof=1) - np.einsum("kj,kj->k", gain, yc.T @ xc / n), 0)
    base = arm_from_draws(channels, roi, mroi)
    for j, c in enumerate(channels):
        sd = math.sqrt(var[j])
        f = mean[j] / my[j] if my[j] != 0 else 1.0
        b = base[c]
        b.update(
            roi=float(mean[j]),
            roi_lo=float(mean[j] - Z90 * sd),
            roi_hi=float(mean[j] + Z90 * sd),
            roi_sd=sd,
            mroi=b["mroi"] * f,
            mroi_lo=(b["mroi_lo"] if f >= 0 else b["mroi_hi"]) * f,
            mroi_hi=(b["mroi_hi"] if f >= 0 else b["mroi_lo"]) * f,
        )
    return base, info | {"method": "gaussian"}
