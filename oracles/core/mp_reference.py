"""An arbitrary-precision (mpmath) log density of the core model, for adjudication.

At posterior draws some gradient components are tiny sums of large,
cancelling terms, so two float64 implementations (Caliper and the Stan twin)
can differ by more than 1e-10 relative to the component even when both are
correct to rounding. This third implementation evaluates the same density
(the Stan twin's data block, every constant and the log-Jacobian) at 40
significant digits, and differentiates it by central differences with step
1e-15, which is exact to ~1e-25: it says which float64 answer is right.

Written from the model definition (Meridian 2.1, as in meridian_twin.stan),
not from the Rust code.
"""

from __future__ import annotations

import mpmath as mp
import numpy as np

DPS = 40
STEP = "1e-15"


def _lub(u, lo, hi):
    """Stan's lower/upper-bounded transform and its log-Jacobian."""
    p = 1 / (1 + mp.exp(-u))
    return lo + (hi - lo) * p, mp.log(hi - lo) + mp.log(p) + mp.log(1 - p)


def _normal(x, mu, sd):
    return -(((x - mu) / sd) ** 2) / 2 - mp.log(sd) - mp.log(2 * mp.pi) / 2


class MPDensity:
    """log p(theta) with the Jacobian, theta on the unconstrained scale (Caliper/Stan layout)."""

    def __init__(self, sd: dict):
        f = mp.mpf
        self.G, self.T, self.M, self.C, self.K, self.W = (
            sd[k] for k in ("G", "T", "M", "C", "K", "W")
        )
        self.unique_sigma = bool(sd["unique_sigma"])
        self.lognormal = bool(sd["lognormal_effects"])
        self.baseline = sd["baseline"] - 1
        a = lambda k: np.asarray(sd[k], dtype=float)  # noqa: E731
        self.y, self.obs, self.media, self.ctrl = a("y"), a("obs"), a("media"), a("ctrl")
        self.rpk, self.osc, self.spend, self.kw = (
            a("rpk"),
            a("outcome_scale"),
            a("spend"),
            a("knot_w"),
        )
        self.slope = [f(s) for s in sd["slope"]]
        self.calibrated = list(sd.get("calibrated", [0] * self.M))
        self.media_cf = a("media_cf") if "media_cf" in sd else self.media
        # 0 normal, 1 Poisson, 2 negative binomial (NB2, dispersion k = 1/phi).
        self.likelihood = int(sd.get("likelihood", 0))
        self.y_count = np.asarray(sd.get("y_count", np.zeros((self.G, self.T))), dtype=int)
        self.kpi_shift = mp.mpf(sd.get("kpi_shift", 0.0))
        self.dispersion_sd = mp.mpf(sd.get("dispersion_sd", 1.0))
        self.hyper = {
            k: ([f(v) for v in sd[k]] if isinstance(sd[k], list) else f(sd[k]))
            for k in (
                "knot_mu",
                "knot_sd",
                "tau_mu",
                "tau_sd",
                "alpha_lo",
                "alpha_hi",
                "ec_mu",
                "ec_sd",
                "ec_lo",
                "ec_hi",
                "eta_sd",
                "roi_mu",
                "roi_sd",
                "gamma_mu",
                "gamma_sd",
                "xi_sd",
                "sigma_sd",
            )
        }

    def __call__(self, theta) -> mp.mpf:
        with mp.workdps(DPS):
            return self._logp([mp.mpf(v) if not isinstance(v, mp.mpf) else v for v in theta])

    def _logp(self, th):
        G, T, M, C, K, W = self.G, self.T, self.M, self.C, self.K, self.W
        h = self.hyper
        f = mp.mpf
        pos = 0

        def take(n):
            nonlocal pos
            out = th[pos : pos + n]
            pos += n
            return out

        knots = take(K)
        per = G if self.unique_sigma else 1
        sig_u = take(per if self.likelihood == 0 else 0)
        disp_u = take(per if self.likelihood == 2 else 0)
        tau = take(G - 1)
        alpha_u, ec_u, eta_u = take(M), take(M), take(M)
        dev = take(G * M)
        roi_u = take(M)
        gam, xi_u, gdev = take(C), take(C), take(G * C)
        assert pos == len(th)

        lp = f(0)
        lp += sum(_normal(k, h["knot_mu"], h["knot_sd"]) for k in knots)
        sigma = [mp.exp(u) for u in sig_u]
        lp += sum(
            u + mp.log(2) + _normal(s, 0, h["sigma_sd"]) for u, s in zip(sig_u, sigma, strict=True)
        )
        disp = [mp.exp(u) for u in disp_u]
        lp += sum(
            u + mp.log(2) + _normal(k, 0, self.dispersion_sd)
            for u, k in zip(disp_u, disp, strict=True)
        )
        lp += sum(_normal(t, h["tau_mu"], h["tau_sd"]) for t in tau)
        alpha, ec, eta, roi = [], [], [], []
        for m in range(M):
            lo, hi = h["alpha_lo"][m], h["alpha_hi"][m]
            x, lj = _lub(alpha_u[m], lo, hi)
            alpha.append(x)
            lp += lj - mp.log(hi - lo)
            lo, hi, mu, sd = h["ec_lo"][m], h["ec_hi"][m], h["ec_mu"][m], h["ec_sd"][m]
            x, lj = _lub(ec_u[m], lo, hi)
            ec.append(x)
            mass = mp.ncdf((hi - mu) / sd) - mp.ncdf((lo - mu) / sd)
            lp += lj + _normal(x, mu, sd) - mp.log(mass)
            e = mp.exp(eta_u[m])
            eta.append(e)
            lp += eta_u[m] + mp.log(2) + _normal(e, 0, h["eta_sd"][m])
            r = mp.exp(roi_u[m])
            roi.append(r)
            lp += roi_u[m] + _normal(roi_u[m], h["roi_mu"][m], h["roi_sd"][m]) - roi_u[m]
        lp += sum(_normal(d, 0, 1) for d in dev)
        xi = [mp.exp(u) for u in xi_u]
        for c in range(C):
            lp += _normal(gam[c], h["gamma_mu"][c], h["gamma_sd"][c])
            lp += xi_u[c] + mp.log(2) + _normal(xi[c], 0, h["xi_sd"][c])
        lp += sum(_normal(d, 0, 1) for d in gdev)

        mu_t = [mp.fsum(knots[k] * f(self.kw[k, t]) for k in range(K)) for t in range(T)]
        tau_g, j = [], 0
        for g in range(G):
            if g == self.baseline:
                tau_g.append(f(0))
            else:
                tau_g.append(tau[j])
                j += 1

        hill = [[None] * M for _ in range(G)]
        for m in range(M):
            w = [alpha[m] ** q for q in range(W)]
            z = mp.fsum(w)
            s = self.slope[m]
            ecs = ec[m] ** s
            for g in range(G):
                x = [f(v) for v in self.media[g, m]]
                row = []
                for t in range(T):
                    a = mp.fsum(w[q] * x[t - q] for q in range(min(W, t + 1))) / z
                    if s == 1:
                        row.append(a / (a + ec[m]))
                    else:
                        a_s = a**s if a > 0 else f(0)
                        row.append(a_s / (a_s + ecs))
                hill[g][m] = row

        def hill_cf(g, m):
            w = [alpha[m] ** q for q in range(W)]
            z = mp.fsum(w)
            s = self.slope[m]
            x = [f(v) for v in self.media_cf[g, m]]
            row = []
            for t in range(T):
                a = mp.fsum(w[q] * x[t - q] for q in range(min(W, t + 1))) / z
                if s == 1:
                    row.append(a / (a + ec[m]))
                else:
                    a_s = a**s if a > 0 else f(0)
                    row.append(a_s / (a_s + ec[m] ** s))
            return row

        beta = [[None] * M for _ in range(G)]
        for m in range(M):
            io = []
            for g in range(G):
                hm = hill[g][m]
                if self.calibrated[m]:
                    hc = hill_cf(g, m)
                    hm = [abs(hm[t] - hc[t]) for t in range(T)]
                io.append(f(self.osc[g]) * mp.fsum(hm[t] * f(self.rpk[g, t]) for t in range(T)))
            incr = roi[m] * f(self.spend[m])
            if self.lognormal:
                den = mp.fsum(io[g] * mp.exp(dev[g * M + m] * eta[m]) for g in range(G))
                bm = mp.log(incr) - mp.log(den)
                for g in range(G):
                    beta[g][m] = mp.exp(bm + eta[m] * dev[g * M + m])
            else:
                num = mp.fsum(io[g] * dev[g * M + m] * eta[m] for g in range(G))
                bm = (incr - num) / mp.fsum(io)
                for g in range(G):
                    beta[g][m] = bm + eta[m] * dev[g * M + m]

        for g in range(G):
            s = None
            if self.likelihood == 0:
                s = sigma[g] if self.unique_sigma else sigma[0]
            elif self.likelihood == 2:
                phi = 1 / (disp[g] if self.unique_sigma else disp[0])
            coef = [gam[c] + xi[c] * gdev[g * C + c] for c in range(C)]
            for t in range(T):
                if self.obs[g, t] == 0:
                    continue
                pred = tau_g[g] + mu_t[t]
                pred += mp.fsum(beta[g][m] * hill[g][m][t] for m in range(M))
                pred += mp.fsum(coef[c] * f(self.ctrl[g, c, t]) for c in range(C))
                if self.likelihood == 0:
                    lp += _normal(f(self.y[g, t]), pred, s)
                    continue
                lam = f(self.osc[g]) * (pred + self.kpi_shift)
                if lam <= 0:
                    return mp.mpf("-inf")
                y = int(self.y_count[g, t])
                if self.likelihood == 1:
                    lp += y * mp.log(lam) - lam - mp.loggamma(y + 1)
                else:
                    lp += (
                        mp.loggamma(y + phi)
                        - mp.loggamma(phi)
                        - mp.loggamma(y + 1)
                        + phi * mp.log(phi / (phi + lam))
                        + y * mp.log(lam / (phi + lam))
                    )
        return lp

    def partial(self, theta, j: int) -> float:
        """d log p / d theta_j by a central difference at DPS digits."""
        with mp.workdps(DPS):
            h = mp.mpf(STEP)
            up = [mp.mpf(v) for v in theta]
            dn = list(up)
            up[j] += h
            dn[j] -= h
            return float((self._logp(up) - self._logp(dn)) / (2 * h))
