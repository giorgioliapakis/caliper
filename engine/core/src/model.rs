//! The Meridian model's log density and its hand-written gradient.
//!
//! This is the joint distribution of google/meridian 2.1
//! (`meridian/model/posterior_sampler.py::_joint_dist_base_logic` and
//! `meridian/model/equations.py`, Apache-2.0) for a geo model with paid media
//! under ROI priors and controls:
//!
//! ```text
//! mu_t      = sum_k w[k,t] knot_values[k]
//! tau_g     = tau_g_excl_baseline with 0 inserted at the baseline geo
//! H[g,t,m]  = hill(adstock(media_scaled[g,:,m]; alpha_m)[t]; ec_m, slope_m)
//! io[g,m]   = sum_t H[g,t,m] rpk[g,t] population[g] kpi_std    (incremental outcome per unit beta)
//! beta_m    = log(roi_m spend_m) - log(sum_g io[g,m] exp(eta_m dev[g,m]))     (log-normal effects)
//! beta_gm   = exp(beta_m + eta_m dev[g,m])
//! gamma_gc  = gamma_c + xi_c gamma_gc_dev[g,c]
//! y[g,t]    ~ Normal(tau_g + mu_t + sum_m beta_gm H[g,t,m] + sum_c gamma_gc z[g,t,c], sigma_g)
//! ```
//!
//! With region-specific seasonality (`ModelConfig::geo_seasonality`, D626, Caliper's, not
//! Meridian's) the mean also has `sum_p S[t,p] xi_p (dev[g,p] - mean_g' dev[g',p])`.
//!
//! The density is evaluated in the unconstrained space (Stan's transforms) and
//! includes every normalising constant and the log-Jacobian, so it equals the
//! Stan twin's `log_prob(jacobian=True, propto=False)` exactly.
//!
//! Gradient: one forward pass stores the adstocked media `A`, its alpha
//! tangent `dA/dalpha` and the Hill output `H`; one reverse pass propagates
//! residuals back through the likelihood, the ROI-to-beta map and the Hill
//! curve. Cost is O(G T (M + C)) per evaluation.

use std::sync::Arc;

use crate::adstock;
use crate::config::{Likelihood, MediaEffectsDist, ModelConfig};
use crate::data::{MmmInput, Prepared};
use crate::error::CoreError;
use crate::layout::Layout;
use crate::prior::LN_2PI;
use crate::special;

/// Reusable buffers for one density evaluation.
#[derive(Debug, Clone)]
struct Workspace {
    /// The model's unconstrained position (linear reparametrisations only).
    theta_lin: Vec<f64>,
    /// The non-centred position (centred geo media effects only).
    theta_nc: Vec<f64>,
    x: Vec<f64>,
    dx: Vec<f64>,
    gx: Vec<f64>,
    a: Vec<f64>,
    adot: Vec<f64>,
    h: Vec<f64>,
    /// Counterfactual (calibration-period media zeroed) adstock, tangent and Hill,
    /// for calibrated channels only.
    a_cf: Vec<f64>,
    adot_cf: Vec<f64>,
    h_cf: Vec<f64>,
    /// sign(H - H_cf) per cell of calibrated channels (Meridian takes |H - H_cf|).
    sgn: Vec<f64>,
    io: Vec<f64>,
    beta: Vec<f64>,
    q: Vec<f64>,
    pred: Vec<f64>,
    e: Vec<f64>,
    mu: Vec<f64>,
    gamma_gc: Vec<f64>,
    /// Region-specific seasonality (D626): the deviations centred over geos (G, P), and
    /// the residuals' projection on the basis (G, P) in the reverse pass.
    season_cdev: Vec<f64>,
    season_gb: Vec<f64>,
    /// Channel changepoints: centred interval deviations, interval multipliers,
    /// expanded (M, T) multipliers (1.0 for static channels), and reverse adjoints.
    cp_cdev: Vec<f64>,
    cp_mult_iv: Vec<f64>,
    cp_mult_t: Vec<f64>,
    cp_gmult: Vec<f64>,
    /// Sampling with the media-level shift (`ModelConfig::media_level_shift`, D623):
    /// the knots in `x` are the sampler's (the level including media) until `forward`
    /// moves them to the model's.
    shift_knots: bool,
    /// The shift: the mean media contribution over every (geo, time) cell.
    media_mean: f64,
    /// Each geo's mean media contribution over time (G,).
    media_geo: Vec<f64>,
}

impl Workspace {
    fn new(d: &Prepared, dim: usize) -> Self {
        let (g, t, m, c) = (d.n_geos, d.n_times, d.n_channels, d.n_controls);
        Workspace {
            theta_lin: Vec::with_capacity(dim),
            theta_nc: Vec::with_capacity(dim),
            x: vec![0.0; dim],
            dx: vec![0.0; dim],
            gx: vec![0.0; dim],
            a: vec![0.0; g * m * t],
            adot: vec![0.0; g * m * t],
            h: vec![0.0; g * m * t],
            a_cf: vec![0.0; d.media_scaled_cf.len()],
            adot_cf: vec![0.0; d.media_scaled_cf.len()],
            h_cf: vec![0.0; d.media_scaled_cf.len()],
            sgn: vec![0.0; d.media_scaled_cf.len()],
            io: vec![0.0; g * m],
            beta: vec![0.0; g * m],
            q: vec![0.0; g * m],
            pred: vec![0.0; g * t],
            e: vec![0.0; g * t],
            mu: vec![0.0; t],
            gamma_gc: vec![0.0; g * c],
            season_cdev: vec![0.0; g * d.n_season],
            season_gb: vec![0.0; g * d.n_season],
            cp_cdev: vec![0.0; d.cp_total_devs],
            cp_mult_iv: vec![1.0; d.cp_total_devs],
            cp_mult_t: vec![1.0; m * t],
            cp_gmult: vec![0.0; d.cp_total_devs],
            shift_knots: false,
            media_mean: 0.0,
            media_geo: vec![0.0; g],
        }
    }
}

/// A fitted-ready Meridian model: prepared data, layout and scratch space.
/// Cloning is cheap (data and layout are shared); each clone has its own scratch.
#[derive(Debug, Clone)]
pub struct MeridianModel {
    pub data: Arc<Prepared>,
    pub layout: Arc<Layout>,
    pub config: Arc<ModelConfig>,
    /// Hill slope per channel (fixed; Meridian's default is 1).
    pub slope: Arc<Vec<f64>>,
    /// The sampler's coordinates from the model's unconstrained ones (D205).
    pub reparam: Arc<crate::reparam::LinearReparam>,
    ws: Workspace,
}

impl MeridianModel {
    pub fn new(input: &MmmInput, config: ModelConfig) -> Result<Self, CoreError> {
        let data = Prepared::new(input, &config)?;
        Self::from_prepared(data, config)
    }

    pub fn from_prepared(data: Prepared, config: ModelConfig) -> Result<Self, CoreError> {
        let layout = Layout::new(&data, &config)?;
        let m = data.n_channels;
        let slope = match config.priors.slope_m.len() {
            1 => vec![config.priors.slope_m[0]; m],
            k if k == m => config.priors.slope_m.clone(),
            k => {
                return Err(CoreError::Invalid(format!(
                    "slope_m: expected 1 or {m} values, got {k}"
                )));
            }
        };
        if slope.iter().any(|&s| !(s > 0.0 && s.is_finite())) {
            return Err(CoreError::Invalid("slope_m must be positive".into()));
        }
        if let crate::config::Centring::PerChannel(v) = &config.centred_geo_media
            && v.len() != m
        {
            return Err(CoreError::Invalid(format!(
                "centred_geo_media: expected {m} flags, got {}",
                v.len()
            )));
        }
        // Centring divides by eta_m and takes ln eta_m (D206): it needs eta_m > 0.
        for k in layout.eta_m.clone() {
            let ch = k - layout.eta_m.start;
            if config.centred_geo_media.channel(ch)
                && let crate::prior::Support::Interval(lo, _) = layout.supports[k]
                && lo < 0.0
            {
                return Err(CoreError::Invalid(format!(
                    "centred_geo_media: channel {ch}'s eta_m prior allows negative values"
                )));
            }
        }
        // The media-level shift (D623) moves the knots and intercepts after their supports'
        // transforms, so it needs them unbounded: a bounded prior would leave part of its
        // support unreachable.
        if config.media_level_shift_per_geo && !config.media_level_shift {
            return Err(CoreError::Invalid(
                "media_level_shift_per_geo needs media_level_shift".into(),
            ));
        }
        if config.media_level_shift {
            let mut shifted = layout.knot_values.clone().collect::<Vec<_>>();
            if config.media_level_shift_per_geo {
                shifted.extend(layout.tau_g_excl_baseline.clone());
            }
            if shifted
                .iter()
                .any(|&k| !matches!(layout.supports[k], crate::prior::Support::Real))
            {
                return Err(CoreError::Invalid(
                    "media_level_shift needs unbounded priors on the knots (and, per geo, \
                     the geo intercepts)"
                        .into(),
                ));
            }
        }
        let ws = Workspace::new(&data, layout.dim);
        let reparam = crate::reparam::LinearReparam::new(
            &layout,
            data.n_geos,
            config.geo_contrasts,
            config.knot_contrasts,
            config.knot_relative_intercepts,
        );
        Ok(MeridianModel {
            data: Arc::new(data),
            layout: Arc::new(layout),
            config: Arc::new(config),
            slope: Arc::new(slope),
            reparam: Arc::new(reparam),
            ws,
        })
    }

    pub fn dim(&self) -> usize {
        self.layout.dim
    }

    /// Log density only.
    pub fn logp(&mut self, theta: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.logp_grad(theta, &mut g)
    }

    /// Log density at unconstrained `theta`, writing its gradient into `grad`.
    /// Returns `-inf` (with a zero gradient) where the density is not finite.
    pub fn logp_grad(&mut self, theta: &[f64], grad: &mut [f64]) -> f64 {
        if self.reparam.is_identity() {
            return self.logp_grad_model(theta, grad);
        }
        // Volume-preserving linear map (D205): u = A z, gradient A^T g.
        let mut u = std::mem::take(&mut self.ws.theta_lin);
        u.clear();
        u.extend_from_slice(theta);
        self.reparam.to_model(&mut u);
        let lp = self.logp_grad_model(&u, grad);
        self.ws.theta_lin = u;
        if lp.is_finite() {
            self.reparam.grad_to_sampler(grad);
        }
        lp
    }

    /// [`Self::logp_grad`] in the model's own unconstrained coordinates.
    fn logp_grad_model(&mut self, theta: &[f64], grad: &mut [f64]) -> f64 {
        if !self.config.centred_geo_media.any() {
            return self.logp_grad_noncentred(theta, grad);
        }
        // Centred (D206): theta's beta_gm_dev block is c_gm = eta_m * dev_gm. With
        // dev = c / eta, log N(c | 0, eta) = log N(dev | 0, 1) - ln eta, so the
        // density is the non-centred one at dev minus G ln eta_m per channel, and
        // the gradient follows by the chain rule through eta's own transform
        // (exp, or a logistic for a bounded prior): d ln eta / du_eta = dx_du / eta.
        let lay = Arc::clone(&self.layout);
        let (gn, mn) = (self.data.n_geos, self.data.n_channels);
        let mut inner = std::mem::take(&mut self.ws.theta_nc);
        inner.clear();
        inner.extend_from_slice(theta);
        let centred: Vec<bool> = (0..mn)
            .map(|m| self.config.centred_geo_media.channel(m))
            .collect();
        let mut eta = vec![1.0; mn];
        let mut dlog_eta = vec![0.0; mn];
        let mut log_eta = 0.0;
        for m in (0..mn).filter(|&m| centred[m]) {
            let c = lay.supports[lay.eta_m.start + m].constrain(theta[lay.eta_m.start + m]);
            eta[m] = c.x;
            dlog_eta[m] = c.dx_du / c.x;
            log_eta += c.x.ln();
        }
        let dev0 = lay.beta_gm_dev.start;
        for g in 0..gn {
            for m in (0..mn).filter(|&m| centred[m]) {
                inner[dev0 + g * mn + m] = theta[dev0 + g * mn + m] / eta[m];
            }
        }
        let lp = self.logp_grad_noncentred(&inner, grad);
        if !lp.is_finite() {
            self.ws.theta_nc = inner;
            return lp;
        }
        for g in 0..gn {
            for m in (0..mn).filter(|&m| centred[m]) {
                let i = dev0 + g * mn + m;
                // d/du_eta of dev = c / eta is -dev d ln eta / du_eta; d/dc is 1 / eta.
                grad[lay.eta_m.start + m] -= grad[i] * inner[i] * dlog_eta[m];
                grad[i] /= eta[m];
            }
        }
        for m in (0..mn).filter(|&m| centred[m]) {
            grad[lay.eta_m.start + m] -= gn as f64 * dlog_eta[m];
        }
        self.ws.theta_nc = inner;
        lp - gn as f64 * log_eta
    }

    fn logp_grad_noncentred(&mut self, theta: &[f64], grad: &mut [f64]) -> f64 {
        let shift = self.config.media_level_shift;
        self.logp_grad_inner(theta, grad, shift)
    }

    /// The log density, with the knots in `theta` read as the sampler's (`shift`, D623)
    /// or as the model's.
    fn logp_grad_inner(&mut self, theta: &[f64], grad: &mut [f64], shift: bool) -> f64 {
        let lay = Arc::clone(&self.layout);
        let n = lay.dim;
        assert_eq!(theta.len(), n, "theta has the wrong length");
        assert_eq!(grad.len(), n, "grad has the wrong length");

        // Constrain, priors and Jacobians.
        let mut lp = 0.0;
        for i in 0..n {
            let c = lay.supports[i].constrain(theta[i]);
            self.ws.x[i] = c.x;
            self.ws.dx[i] = c.dx_du;
            grad[i] = c.dlog_jac_du;
            if shift
                && (lay.knot_values.contains(&i)
                    || (self.config.media_level_shift_per_geo
                        && lay.tau_g_excl_baseline.contains(&i)))
            {
                // the knots' prior is evaluated after the shift (`loglik_accumulate`)
                self.ws.gx[i] = 0.0;
                lp += c.log_jac;
                continue;
            }
            let (v, d) = lay.priors[i].lpdf(c.x);
            lp += v + c.log_jac;
            self.ws.gx[i] = d;
        }

        self.ws.shift_knots = shift;
        let ll = self.loglik_accumulate();
        self.ws.shift_knots = false;
        let total = lp + ll;
        if !total.is_finite() {
            grad.iter_mut().for_each(|g| *g = 0.0);
            return f64::NEG_INFINITY;
        }
        for i in 0..n {
            grad[i] += self.ws.gx[i] * self.ws.dx[i];
        }
        if grad.iter().any(|g| !g.is_finite()) {
            grad.iter_mut().for_each(|g| *g = 0.0);
            return f64::NEG_INFINITY;
        }
        total
    }

    /// Forward pass at the constrained values in `ws.x`: time effect,
    /// adstock (with its alpha tangent), Hill, incremental outcome per unit
    /// beta, `beta_gm`, control coefficients and the linear predictor `pred`.
    fn forward(&mut self) {
        let d = &*self.data;
        let lay = &*self.layout;
        let slope = &*self.slope;
        let ws = &mut self.ws;
        let (gn, tn, mn, cn) = (d.n_geos, d.n_times, d.n_channels, d.n_controls);
        let w = d.window;
        let base = d.baseline_geo;
        let x = &ws.x;

        // Channel changepoints: centred log-multipliers per interval (1.0 for static channels).
        if !d.cp_channels.is_empty() {
            let zetas = &x[lay.cp_zeta.clone()];
            let devs = &x[lay.cp_dev.clone()];
            for (ci_idx, &m) in d.cp_channels.iter().enumerate() {
                let n_iv = d.cp_n_intervals[m];
                let off = d.cp_dev_offset[m];
                let zeta = zetas[ci_idx];
                let mean = devs[off..off + n_iv].iter().sum::<f64>() / n_iv as f64;
                for k in 0..n_iv {
                    let cd = devs[off + k] - mean;
                    ws.cp_cdev[off + k] = cd;
                    ws.cp_mult_iv[off + k] = (zeta * cd).exp();
                }
                for t in 0..tn {
                    let iv = d.cp_interval[m * tn + t];
                    ws.cp_mult_t[m * tn + t] = ws.cp_mult_iv[off + iv];
                }
            }
        }

        // Media: adstock (with alpha tangent), Hill, and incremental outcome per unit beta.
        let alpha = &x[lay.alpha_m.clone()];
        let ec = &x[lay.ec_m.clone()];
        for g in 0..gn {
            let scale = d.outcome_scale[g];
            let rpk = &d.revenue_per_kpi[g * tn..(g + 1) * tn];
            for m in 0..mn {
                let off = (g * mn + m) * tn;
                let xs = &d.media_scaled[off..off + tn];
                let a = &mut ws.a[off..off + tn];
                let adot = &mut ws.adot[off..off + tn];
                adstock::adstock_with_tangent(xs, alpha[m], w, a, adot);
                let h = &mut ws.h[off..off + tn];
                let mult_t = &ws.cp_mult_t[m * tn..(m + 1) * tn];
                let e = ec[m];
                let mut acc = 0.0;
                if slope[m] == 1.0 {
                    for t in 0..tn {
                        let v = a[t] / (a[t] + e);
                        h[t] = v;
                        acc += v * mult_t[t] * rpk[t];
                    }
                } else {
                    let s = slope[m];
                    let es = e.powf(s);
                    for t in 0..tn {
                        let as_ = a[t].powf(s);
                        let v = as_ / (as_ + es);
                        h[t] = v;
                        acc += v * mult_t[t] * rpk[t];
                    }
                }
                if d.calibrated[m] {
                    // The ROI prior's numerator: the outcome lost by zeroing the
                    // calibration period's media (Meridian's
                    // linear_predictor_counterfactual_difference, |H - H_cf|).
                    let xc = &d.media_scaled_cf[off..off + tn];
                    let ac = &mut ws.a_cf[off..off + tn];
                    let adc = &mut ws.adot_cf[off..off + tn];
                    adstock::adstock_with_tangent(xc, alpha[m], w, ac, adc);
                    let hc = &mut ws.h_cf[off..off + tn];
                    let sg = &mut ws.sgn[off..off + tn];
                    let s = slope[m];
                    let es = e.powf(s);
                    acc = 0.0;
                    for t in 0..tn {
                        let v = if s == 1.0 {
                            ac[t] / (ac[t] + e)
                        } else {
                            let as_ = ac[t].powf(s);
                            as_ / (as_ + es)
                        };
                        hc[t] = v;
                        let diff = h[t] - v;
                        sg[t] = if diff < 0.0 { -1.0 } else { 1.0 };
                        acc += diff.abs() * mult_t[t] * rpk[t];
                    }
                }
                ws.io[g * mn + m] = scale * acc;
            }
        }

        // ROI -> beta_m -> beta_gm (Meridian's `calculate_beta_x`).
        let roi = &x[lay.roi_m.clone()];
        let eta = &x[lay.eta_m.clone()];
        let dev = &x[lay.beta_gm_dev.clone()];
        let lognormal = self.config.media_effects_dist == MediaEffectsDist::LogNormal;
        for m in 0..mn {
            let r = roi[m] * d.roi_denominator[m];
            if lognormal {
                // exp(eta dev - top) / sum_g io_g exp(eta dev_g - top): the same ratio,
                // without overflow far out on the unconstrained scale
                let top = (0..gn)
                    .map(|g| eta[m] * dev[g * mn + m])
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut den = 0.0;
                for g in 0..gn {
                    den += ws.io[g * mn + m] * (eta[m] * dev[g * mn + m] - top).exp();
                }
                for g in 0..gn {
                    ws.beta[g * mn + m] = r * (eta[m] * dev[g * mn + m] - top).exp() / den;
                }
            } else {
                let mut den = 0.0;
                let mut num = 0.0;
                for g in 0..gn {
                    den += ws.io[g * mn + m];
                    num += ws.io[g * mn + m] * dev[g * mn + m];
                }
                let bm = (r - eta[m] * num) / den;
                for g in 0..gn {
                    ws.beta[g * mn + m] = bm + eta[m] * dev[g * mn + m];
                }
            }
        }

        // The media-level shift (D623): the sampler's knots carry the level including the
        // mean media contribution; the model's are those minus it.
        if ws.shift_knots {
            let mut tot = 0.0;
            for g in 0..gn {
                for m in 0..mn {
                    let h = &ws.h[(g * mn + m) * tn..(g * mn + m + 1) * tn];
                    let mult_t = &ws.cp_mult_t[m * tn..(m + 1) * tn];
                    let s: f64 = (0..tn).map(|t| h[t] * mult_t[t]).sum();
                    tot += ws.beta[g * mn + m] * s;
                }
            }
            ws.media_mean = tot / (gn * tn) as f64;
            for g in 0..gn {
                let mut tg = 0.0;
                for m in 0..mn {
                    let h = &ws.h[(g * mn + m) * tn..(g * mn + m + 1) * tn];
                    let mult_t = &ws.cp_mult_t[m * tn..(m + 1) * tn];
                    let s: f64 = (0..tn).map(|t| h[t] * mult_t[t]).sum();
                    tg += ws.beta[g * mn + m] * s;
                }
                ws.media_geo[g] = tg / tn as f64;
            }
            if self.config.media_level_shift_per_geo {
                // knots by the baseline geo's mean, every other geo's intercept by its
                // own mean less the baseline's: each geo's media is centred in time
                let cb = ws.media_geo[base];
                ws.x[lay.knot_values.clone()]
                    .iter_mut()
                    .for_each(|k| *k -= cb);
                for g in (0..gn).filter(|&g| g != base) {
                    let i = lay.tau_g_excl_baseline.start + if g < base { g } else { g - 1 };
                    ws.x[i] -= ws.media_geo[g] - cb;
                }
            } else {
                let mm = ws.media_mean;
                ws.x[lay.knot_values.clone()]
                    .iter_mut()
                    .for_each(|k| *k -= mm);
            }
        }
        let x = &ws.x;

        // Time effect.
        let knots = &x[lay.knot_values.clone()];
        for (t, &(k0, w0, k1, w1)) in d.knots.per_time.iter().enumerate() {
            ws.mu[t] = w0 * knots[k0] + w1 * knots[k1];
        }
        let tau = |g: usize| -> f64 {
            if g == base {
                0.0
            } else {
                x[lay.tau_g_excl_baseline.start + if g < base { g } else { g - 1 }]
            }
        };

        // Controls.
        if cn > 0 {
            let gamma = &x[lay.gamma_c.clone()];
            let xi = &x[lay.xi_c.clone()];
            let cdev = &x[lay.gamma_gc_dev.clone()];
            for g in 0..gn {
                for c in 0..cn {
                    ws.gamma_gc[g * cn + c] = gamma[c] + xi[c] * cdev[g * cn + c];
                }
            }
        }

        // Region-specific seasonality: deviations centred over geos (D626).
        let pn = d.n_season;
        if pn > 0 {
            let dev = &x[lay.season_dev.clone()];
            for p in 0..pn {
                let mean = (0..gn).map(|g| dev[g * pn + p]).sum::<f64>() / gn as f64;
                for g in 0..gn {
                    ws.season_cdev[g * pn + p] = dev[g * pn + p] - mean;
                }
            }
        }

        // Linear predictor.
        for g in 0..gn {
            let tg = tau(g);
            let pred = &mut ws.pred[g * tn..(g + 1) * tn];
            for t in 0..tn {
                pred[t] = tg + ws.mu[t];
            }
            for m in 0..mn {
                let b = ws.beta[g * mn + m];
                let h = &ws.h[(g * mn + m) * tn..(g * mn + m + 1) * tn];
                let mult_t = &ws.cp_mult_t[m * tn..(m + 1) * tn];
                for t in 0..tn {
                    pred[t] += b * mult_t[t] * h[t];
                }
            }
            for c in 0..cn {
                let gc = ws.gamma_gc[g * cn + c];
                let z = &d.controls_scaled[(g * cn + c) * tn..(g * cn + c + 1) * tn];
                for t in 0..tn {
                    pred[t] += gc * z[t];
                }
            }
            if pn > 0 {
                let xi = &x[lay.season_xi.clone()];
                let cdev = &ws.season_cdev[g * pn..(g + 1) * pn];
                for t in 0..tn {
                    let b = &d.season_basis[t * pn..(t + 1) * pn];
                    let mut s = 0.0;
                    for p in 0..pn {
                        s += b[p] * xi[p] * cdev[p];
                    }
                    pred[t] += s;
                }
            }
        }
    }

    /// Log likelihood at the constrained values in `ws.x`, adding its
    /// derivative in each constrained value to `ws.gx`.
    fn loglik_accumulate(&mut self) -> f64 {
        self.forward();
        // The knots' prior at the model's knots (after the media-level shift).
        let mut lp_knots = 0.0;
        if self.ws.shift_knots {
            let lay = &self.layout;
            let taus = if self.config.media_level_shift_per_geo {
                lay.tau_g_excl_baseline.clone()
            } else {
                0..0
            };
            for i in lay.knot_values.clone().chain(taus) {
                let (v, d) = lay.priors[i].lpdf(self.ws.x[i]);
                lp_knots += v;
                self.ws.gx[i] += d;
            }
        }
        let d = &*self.data;
        let lay = &*self.layout;
        let slope = &*self.slope;
        let ws = &mut self.ws;
        let (gn, tn, mn, cn) = (d.n_geos, d.n_times, d.n_channels, d.n_controls);
        let base = d.baseline_geo;
        let x = &ws.x;
        let lognormal = self.config.media_effects_dist == MediaEffectsDist::LogNormal;

        // Likelihood; e = dll/dpred.
        let mut ll = 0.0;
        if self.config.likelihood == Likelihood::Normal {
            let unique_sigma = lay.sigma.len() > 1;
            let mut dsigma_shared = 0.0;
            for g in 0..gn {
                let si = lay.sigma.start + if unique_sigma { g } else { 0 };
                let sigma = x[si];
                let inv_var = 1.0 / (sigma * sigma);
                let y = &d.kpi_scaled[g * tn..(g + 1) * tn];
                let obs = &d.observed[g * tn..(g + 1) * tn];
                let pred = &ws.pred[g * tn..(g + 1) * tn];
                let e = &mut ws.e[g * tn..(g + 1) * tn];
                let mut ss = 0.0;
                let mut n_obs = 0usize;
                for t in 0..tn {
                    if obs[t] {
                        let r = y[t] - pred[t];
                        ss += r * r;
                        e[t] = r * inv_var;
                        n_obs += 1;
                    } else {
                        e[t] = 0.0;
                    }
                }
                let nf = n_obs as f64;
                ll += -0.5 * ss * inv_var - nf * (sigma.ln() + 0.5 * LN_2PI);
                let ds = ss * inv_var / sigma - nf / sigma;
                if unique_sigma {
                    ws.gx[si] += ds;
                } else {
                    dsigma_shared += ds;
                }
            }
            if !unique_sigma {
                ws.gx[lay.sigma.start] += dsigma_shared;
            }
        } else {
            // Counts with mean lambda = outcome_scale_g * (pred + mean / std) (D204).
            let nb = self.config.likelihood == Likelihood::NegativeBinomial;
            let unique = lay.dispersion.len() > 1;
            let shift = d.kpi_pop_mean / d.kpi_pop_std;
            for g in 0..gn {
                let ki = lay.dispersion.start + if unique { g } else { 0 };
                let phi = if nb { 1.0 / x[ki] } else { 0.0 };
                let (lg_phi, dg_phi) = if nb {
                    (special::lgamma(phi), special::digamma(phi))
                } else {
                    (0.0, 0.0)
                };
                let sc = d.outcome_scale[g];
                let y = &d.kpi_count[g * tn..(g + 1) * tn];
                let lg1 = &d.lgamma_count1[g * tn..(g + 1) * tn];
                let obs = &d.observed[g * tn..(g + 1) * tn];
                let pred = &ws.pred[g * tn..(g + 1) * tn];
                let e = &mut ws.e[g * tn..(g + 1) * tn];
                let mut dphi = 0.0;
                for t in 0..tn {
                    if !obs[t] {
                        e[t] = 0.0;
                        continue;
                    }
                    let lam = sc * (pred[t] + shift);
                    // A non-positive (or NaN) expected count is outside the support.
                    if lam.is_nan() || lam <= 0.0 {
                        return f64::NEG_INFINITY;
                    }
                    if nb {
                        let (v, dl, dp) = special::nb2_lpmf(y[t], lam, phi, lg_phi, dg_phi);
                        ll += v - lg1[t];
                        e[t] = dl * sc;
                        dphi += dp;
                    } else {
                        let (v, dl) = poisson_lpmf(y[t], lam, lg1[t]);
                        ll += v;
                        e[t] = dl * sc;
                    }
                }
                if nb {
                    // phi = 1 / dispersion.
                    ws.gx[ki] -= dphi * phi * phi;
                }
            }
        }
        if !ll.is_finite() {
            return ll;
        }

        // Reverse: intercepts and time effect.
        let base_off = lay.tau_g_excl_baseline.start;
        for g in 0..gn {
            if g == base {
                continue;
            }
            let s: f64 = ws.e[g * tn..(g + 1) * tn].iter().sum();
            ws.gx[base_off + if g < base { g } else { g - 1 }] += s;
        }
        let kv = lay.knot_values.start;
        for (t, &(k0, w0, k1, w1)) in d.knots.per_time.iter().enumerate() {
            let mut s = 0.0;
            for g in 0..gn {
                s += ws.e[g * tn + t];
            }
            ws.gx[kv + k0] += w0 * s;
            ws.gx[kv + k1] += w1 * s;
        }

        // Reverse: controls.
        if cn > 0 {
            let xi_off = lay.xi_c.start;
            let gam_off = lay.gamma_c.start;
            let dev_off = lay.gamma_gc_dev.start;
            for g in 0..gn {
                let e = &ws.e[g * tn..(g + 1) * tn];
                for c in 0..cn {
                    let z = &d.controls_scaled[(g * cn + c) * tn..(g * cn + c + 1) * tn];
                    let mut gb = 0.0;
                    for t in 0..tn {
                        gb += e[t] * z[t];
                    }
                    let xi = ws.x[xi_off + c];
                    let cd = ws.x[dev_off + g * cn + c];
                    ws.gx[gam_off + c] += gb;
                    ws.gx[xi_off + c] += gb * cd;
                    ws.gx[dev_off + g * cn + c] += gb * xi;
                }
            }
        }

        // Reverse: region-specific seasonality (D626). gb[g,p] = sum_t e[g,t] S[t,p]; the
        // deviations' adjoint is centred over geos, as the deviations are.
        let pn = d.n_season;
        if pn > 0 {
            let xi_off = lay.season_xi.start;
            let dev_off = lay.season_dev.start;
            for g in 0..gn {
                let e = &ws.e[g * tn..(g + 1) * tn];
                let gb = &mut ws.season_gb[g * pn..(g + 1) * pn];
                gb.iter_mut().for_each(|v| *v = 0.0);
                for t in 0..tn {
                    let b = &d.season_basis[t * pn..(t + 1) * pn];
                    for p in 0..pn {
                        gb[p] += e[t] * b[p];
                    }
                }
            }
            for p in 0..pn {
                let xi = ws.x[xi_off + p];
                let mean = (0..gn).map(|g| ws.season_gb[g * pn + p]).sum::<f64>() / gn as f64;
                let mut gxi = 0.0;
                for g in 0..gn {
                    let i = g * pn + p;
                    gxi += ws.season_gb[i] * ws.season_cdev[i];
                    ws.gx[dev_off + i] += xi * (ws.season_gb[i] - mean);
                }
                ws.gx[xi_off + p] += gxi;
            }
        }

        // The media-level shift (D623): the model's knots are the sampler's minus the mean
        // media contribution, so the media's adjoint loses the knots' total adjoint
        // (prior and likelihood) spread evenly over every cell.
        if ws.shift_knots {
            let s: f64 = ws.gx[lay.knot_values.clone()].iter().sum();
            if self.config.media_level_shift_per_geo {
                // geo g's media mean moves its intercept (g != baseline); the baseline's
                // moves the knots and, against them, every other intercept
                let mut rest = s;
                for g in (0..gn).filter(|&g| g != base) {
                    let tg = ws.gx[base_off + if g < base { g } else { g - 1 }];
                    rest -= tg;
                    let per = tg / tn as f64;
                    ws.e[g * tn..(g + 1) * tn]
                        .iter_mut()
                        .for_each(|e| *e -= per);
                }
                let per = rest / tn as f64;
                ws.e[base * tn..(base + 1) * tn]
                    .iter_mut()
                    .for_each(|e| *e -= per);
            } else {
                let per = s / (gn * tn) as f64;
                ws.e.iter_mut().for_each(|e| *e -= per);
            }
        }

        // Reverse: adjoint of beta_gm, then through the ROI map.
        // ws.q[g,m] first holds bbar = dll/dbeta_gm, then dll/dio * outcome_scale.
        for g in 0..gn {
            let e = &ws.e[g * tn..(g + 1) * tn];
            for m in 0..mn {
                let h = &ws.h[(g * mn + m) * tn..(g * mn + m + 1) * tn];
                let mult_t = &ws.cp_mult_t[m * tn..(m + 1) * tn];
                let mut s = 0.0;
                for t in 0..tn {
                    s += e[t] * mult_t[t] * h[t];
                }
                ws.q[g * mn + m] = s;
            }
        }
        let roi_off = lay.roi_m.start;
        let eta_off = lay.eta_m.start;
        let dev_off = lay.beta_gm_dev.start;
        for m in 0..mn {
            let roi = ws.x[roi_off + m];
            let eta = ws.x[eta_off + m];
            let r = roi * d.roi_denominator[m];
            if lognormal {
                // scaled by exp(-top) as in `forward`: only em / den enters below
                let top = (0..gn)
                    .map(|g| eta * ws.x[dev_off + g * mn + m])
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut den = 0.0;
                let mut s = 0.0;
                for g in 0..gn {
                    let em = (eta * ws.x[dev_off + g * mn + m] - top).exp();
                    den += ws.io[g * mn + m] * em;
                    s += ws.q[g * mn + m] * ws.beta[g * mn + m];
                }
                ws.gx[roi_off + m] += s / roi;
                let mut geta = 0.0;
                for g in 0..gn {
                    let i = g * mn + m;
                    let dv = ws.x[dev_off + i];
                    let em = (eta * dv - top).exp();
                    let d_e = ws.q[i] * r / den - s * ws.io[i] / den;
                    ws.gx[dev_off + i] += d_e * eta * em;
                    geta += d_e * dv * em;
                    let dio = -s * em / den;
                    ws.q[i] = dio * d.outcome_scale[g];
                }
                ws.gx[eta_off + m] += geta;
            } else {
                let mut den = 0.0;
                let mut num = 0.0;
                let mut bsum = 0.0;
                let mut bdev = 0.0;
                for g in 0..gn {
                    let i = g * mn + m;
                    den += ws.io[i];
                    num += ws.io[i] * ws.x[dev_off + i];
                    bsum += ws.q[i];
                    bdev += ws.q[i] * ws.x[dev_off + i];
                }
                let bm = (r - eta * num) / den;
                ws.gx[roi_off + m] += bsum * d.roi_denominator[m] / den;
                ws.gx[eta_off + m] += bdev - bsum * num / den;
                for g in 0..gn {
                    let i = g * mn + m;
                    let dv = ws.x[dev_off + i];
                    ws.gx[dev_off + i] += ws.q[i] * eta - bsum * eta * ws.io[i] / den;
                    let dio = bsum * (-eta * dv - bm) / den;
                    ws.q[i] = dio * d.outcome_scale[g];
                }
            }
        }

        // Reverse: channel changepoints (`cp_zeta`, `cp_dev`).
        if !d.cp_channels.is_empty() {
            let zeta_off = lay.cp_zeta.start;
            let dev_off_base = lay.cp_dev.start;
            for (ci_idx, &m) in d.cp_channels.iter().enumerate() {
                let n_iv = d.cp_n_intervals[m];
                let off_iv = d.cp_dev_offset[m];
                let cal = d.calibrated[m];
                ws.cp_gmult[off_iv..off_iv + n_iv].fill(0.0);
                for g in 0..gn {
                    let i = g * mn + m;
                    let b = ws.beta[i];
                    let qi = ws.q[i];
                    let off_h = i * tn;
                    let e = &ws.e[g * tn..(g + 1) * tn];
                    let rpk = &d.revenue_per_kpi[g * tn..(g + 1) * tn];
                    for t in 0..tn {
                        let iv = d.cp_interval[m * tn + t];
                        let h_t = ws.h[off_h + t];
                        let h_io = if cal {
                            (h_t - ws.h_cf[off_h + t]).abs()
                        } else {
                            h_t
                        };
                        ws.cp_gmult[off_iv + iv] += e[t] * b * h_t + qi * h_io * rpk[t];
                    }
                }
                let zeta = ws.x[zeta_off + ci_idx];
                let mut sum_glog = 0.0;
                let mut gzeta = 0.0;
                for k in 0..n_iv {
                    let glog = ws.cp_gmult[off_iv + k] * ws.cp_mult_iv[off_iv + k];
                    sum_glog += glog;
                    gzeta += glog * ws.cp_cdev[off_iv + k];
                }
                let mean_glog = sum_glog / n_iv as f64;
                ws.gx[zeta_off + ci_idx] += gzeta;
                for k in 0..n_iv {
                    let glog = ws.cp_gmult[off_iv + k] * ws.cp_mult_iv[off_iv + k];
                    ws.gx[dev_off_base + off_iv + k] += zeta * (glog - mean_glog);
                }
            }
        }

        // Reverse: Hill and adstock into ec_m and alpha_m. The predictor sees H * mult_t;
        // the ROI map sees H * mult_t (or |H - H_cf| * mult_t for a calibrated channel).
        let alpha_off = lay.alpha_m.start;
        let ec_off = lay.ec_m.start;
        for m in 0..mn {
            let e_m = ws.x[ec_off + m];
            let s = slope[m];
            let cal = d.calibrated[m];
            let mult_t = &ws.cp_mult_t[m * tn..(m + 1) * tn];
            let mut galpha = 0.0;
            let mut gec = 0.0;
            for g in 0..gn {
                let i = g * mn + m;
                let b = ws.beta[i];
                let qi = ws.q[i];
                let off = i * tn;
                let e = &ws.e[g * tn..(g + 1) * tn];
                let rpk = &d.revenue_per_kpi[g * tn..(g + 1) * tn];
                // (a, adot, hbar) for the actual series, then the counterfactual.
                for pass in 0..(1 + usize::from(cal)) {
                    let (a, adot) = if pass == 0 {
                        (&ws.a[off..off + tn], &ws.adot[off..off + tn])
                    } else {
                        (&ws.a_cf[off..off + tn], &ws.adot_cf[off..off + tn])
                    };
                    let sg = if cal { &ws.sgn[off..off + tn] } else { &[][..] };
                    let hbar_at = |t: usize| -> f64 {
                        let mt = mult_t[t];
                        if !cal {
                            mt * (e[t] * b + qi * rpk[t])
                        } else if pass == 0 {
                            mt * (e[t] * b + qi * rpk[t] * sg[t])
                        } else {
                            -mt * qi * rpk[t] * sg[t]
                        }
                    };
                    if s == 1.0 {
                        for t in 0..tn {
                            let hbar = hbar_at(t);
                            let den = a[t] + e_m;
                            let inv2 = 1.0 / (den * den);
                            galpha += hbar * e_m * inv2 * adot[t];
                            gec -= hbar * a[t] * inv2;
                        }
                    } else {
                        let es = e_m.powf(s);
                        let es1 = e_m.powf(s - 1.0);
                        for t in 0..tn {
                            if a[t] == 0.0 {
                                continue; // H = 0 and flat in ec; and dA = 0 here.
                            }
                            let hbar = hbar_at(t);
                            let as_ = a[t].powf(s);
                            let den = as_ + es;
                            let inv2 = 1.0 / (den * den);
                            galpha += hbar * s * es * (as_ / a[t]) * inv2 * adot[t];
                            gec -= hbar * s * as_ * es1 * inv2;
                        }
                    }
                }
            }
            ws.gx[alpha_off + m] += galpha;
            ws.gx[ec_off + m] += gec;
        }

        ll + lp_knots
    }

    /// Log density in the constrained space (priors + likelihood, no Jacobian)
    /// at constrained values `x`: what Meridian's joint distribution
    /// `log_prob` returns for the same latent values. `x` is in the reported
    /// parametrisation (`beta_gm_dev` non-centred), so this is evaluated there
    /// directly: the sampling coordinates (D205, D206) don't change it.
    pub fn logp_constrained(&mut self, x: &[f64]) -> f64 {
        let lay = Arc::clone(&self.layout);
        let u: Vec<f64> = x
            .iter()
            .zip(&lay.supports)
            .map(|(&xi, s)| s.unconstrain(xi))
            .collect();
        let log_jac: f64 = u
            .iter()
            .zip(&lay.supports)
            .map(|(&ui, s)| s.constrain(ui).log_jac)
            .sum();
        let mut g = vec![0.0; u.len()];
        self.logp_grad_inner(&u, &mut g, false) - log_jac
    }

    /// Pointwise log-likelihood of every (geo, time) cell at constrained
    /// values `x` (layout order), written row-major (G, T) into `out`.
    ///
    /// Values are on the KPI's own scale: the Normal log density of the
    /// scaled KPI minus `ln(outcome_scale[g])`, the Jacobian of Meridian's KPI
    /// scaling (constant across draws, so PSIS weights and k-hat don't depend
    /// on it, but it makes elpds comparable with other engines). Cells whose
    /// KPI is unobserved (`kpi_observed = false`) are NaN: they have no data.
    /// Held-out cells (known but outside the likelihood) get their predictive
    /// log density, so a fit with a holdout can be scored on them;
    /// `Prepared::observed` marks the cells the fit conditioned on. Summed
    /// over the observed cells, this is the log density's likelihood term
    /// plus `-sum ln(outcome_scale[g])` (tested).
    pub fn pointwise_log_lik(&mut self, x: &[f64], out: &mut [f64]) {
        let n = self.dim();
        assert_eq!(x.len(), n, "x has the wrong length");
        let (gn, tn) = (self.data.n_geos, self.data.n_times);
        assert_eq!(out.len(), gn * tn, "out must be (G, T)");
        self.ws.x.copy_from_slice(x);
        self.forward();
        let d = &*self.data;
        let lay = &*self.layout;
        if self.config.likelihood != Likelihood::Normal {
            // Counts: the pmf itself (no Jacobian: the KPI is the data, unscaled).
            let nb = self.config.likelihood == Likelihood::NegativeBinomial;
            let unique = lay.dispersion.len() > 1;
            let shift = d.kpi_pop_mean / d.kpi_pop_std;
            for g in 0..gn {
                let phi = if nb {
                    1.0 / self.ws.x[lay.dispersion.start + if unique { g } else { 0 }]
                } else {
                    0.0
                };
                let (lg_phi, dg_phi) = if nb {
                    (special::lgamma(phi), special::digamma(phi))
                } else {
                    (0.0, 0.0)
                };
                for t in 0..tn {
                    let i = g * tn + t;
                    out[i] = if d.kpi_known[i] {
                        let lam = d.outcome_scale[g] * (self.ws.pred[i] + shift);
                        if lam > 0.0 {
                            let y = d.kpi_count[i];
                            if nb {
                                special::nb2_lpmf(y, lam, phi, lg_phi, dg_phi).0
                                    - d.lgamma_count1[i]
                            } else {
                                poisson_lpmf(y, lam, d.lgamma_count1[i]).0
                            }
                        } else {
                            f64::NEG_INFINITY
                        }
                    } else {
                        f64::NAN
                    };
                }
            }
            return;
        }
        let unique_sigma = lay.sigma.len() > 1;
        for g in 0..gn {
            let sigma = self.ws.x[lay.sigma.start + if unique_sigma { g } else { 0 }];
            let c = -sigma.ln() - 0.5 * LN_2PI - d.outcome_scale[g].ln();
            let inv_var = 1.0 / (sigma * sigma);
            for t in 0..tn {
                let i = g * tn + t;
                out[i] = if d.kpi_known[i] {
                    let r = d.kpi_scaled[i] - self.ws.pred[i];
                    -0.5 * r * r * inv_var + c
                } else {
                    f64::NAN
                };
            }
        }
    }

    /// The expected KPI per cell at constrained `x`, on the KPI's own scale:
    /// `population[g] * (kpi_pop_std * pred + kpi_pop_mean)`, i.e. the Normal
    /// likelihood's mean and the count likelihoods' rate (zero where that rate
    /// isn't positive). Defined for every cell, observed, held out or not, so a
    /// fit with a holdout forecasts its held-out periods (the trust report's
    /// backtests, D502). `out` is (G, T).
    ///
    /// `carry_from = Some(t0)` forecasts periods from `t0` on with the time
    /// effect (the baseline knots) of period `t0 - 1` carried forward: knots
    /// past the data a fit saw are prior-only, so their own values would put
    /// the forecast at the prior's mean rather than where the KPI was. Media,
    /// controls and region effects are as fitted.
    pub fn expected_kpi(&mut self, x: &[f64], out: &mut [f64], carry_from: Option<usize>) {
        let n = self.dim();
        assert_eq!(x.len(), n, "x has the wrong length");
        let (gn, tn) = (self.data.n_geos, self.data.n_times);
        assert_eq!(out.len(), gn * tn, "out must be (G, T)");
        self.ws.x.copy_from_slice(x);
        self.forward();
        let d = &*self.data;
        let shift = d.kpi_pop_mean / d.kpi_pop_std;
        let count = self.config.likelihood != Likelihood::Normal;
        let carry = carry_from.filter(|&t0| t0 > 0 && t0 < tn);
        for g in 0..gn {
            for t in 0..tn {
                let i = g * tn + t;
                let held = match carry {
                    Some(t0) if t >= t0 => self.ws.mu[t0 - 1] - self.ws.mu[t],
                    _ => 0.0,
                };
                let mu = d.outcome_scale[g] * (self.ws.pred[i] + held + shift);
                out[i] = if count { mu.max(0.0) } else { mu };
            }
        }
    }

    /// [`Self::expected_kpi`] for each of the `n` rows of `params`; row-major `(n, G, T)`.
    pub fn expected_kpi_draws(
        &self,
        params: &[f64],
        n: usize,
        carry_from: Option<usize>,
    ) -> Vec<f64> {
        let dim = self.dim();
        assert_eq!(params.len(), n * dim, "params must be (n, dim)");
        let cells = self.data.n_geos * self.data.n_times;
        let mut out = vec![0.0; n * cells];
        let threads = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .clamp(1, 8);
        let per = n.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (chunk, rows) in out.chunks_mut(per * cells).zip(params.chunks(per * dim)) {
                let mut model = self.clone();
                s.spawn(move || {
                    for (o, x) in chunk.chunks_mut(cells).zip(rows.chunks(dim)) {
                        model.expected_kpi(x, o, carry_from);
                    }
                });
            }
        });
        out
    }

    /// [`Self::pointwise_log_lik`] for each of the `n` rows of `params`
    /// (row-major `n × dim`, constrained values, e.g. `FitResult::params`).
    /// Returns row-major `(n, G, T)`.
    pub fn pointwise_log_lik_draws(&self, params: &[f64], n: usize) -> Vec<f64> {
        let dim = self.dim();
        assert_eq!(params.len(), n * dim, "params must be (n, dim)");
        let cells = self.data.n_geos * self.data.n_times;
        let mut out = vec![0.0; n * cells];
        let threads = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .clamp(1, 8);
        let per = n.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (chunk, rows) in out.chunks_mut(per * cells).zip(params.chunks(per * dim)) {
                let mut model = self.clone();
                s.spawn(move || {
                    for (o, x) in chunk.chunks_mut(cells).zip(rows.chunks(dim)) {
                        model.pointwise_log_lik(x, o);
                    }
                });
            }
        });
        out
    }

    /// Constrained values of every parameter at unconstrained `theta`. With
    /// centred geo media effects the `beta_gm_dev` values are still dev_gm (the
    /// unconstrained block over eta_m), so draws mean the same either way.
    pub fn constrain(&self, theta: &[f64]) -> Vec<f64> {
        let mut u = theta.to_vec();
        self.reparam.to_model(&mut u);
        let mut x: Vec<f64> = u
            .iter()
            .zip(&self.layout.supports)
            .map(|(&u, s)| s.constrain(u).x)
            .collect();
        if self.config.media_level_shift {
            let m = self.shifted_at(&x, true);
            x = m.ws.x;
        }
        if self.config.centred_geo_media.any() {
            let lay = &self.layout;
            let mn = self.data.n_channels;
            for (k, i) in lay.beta_gm_dev.clone().enumerate() {
                if self.config.centred_geo_media.channel(k % mn) {
                    x[i] /= x[lay.eta_m.start + k % mn];
                }
            }
        }
        x
    }

    /// The mean media contribution over every (geo, time) cell at constrained `x` (the
    /// media-level shift, D623; it doesn't depend on the knots). `centred`: `x`'s
    /// `beta_gm_dev` block is the centred one (eta_m * dev_gm), as before `constrain`
    /// divides it.
    fn shifted_at(&self, x: &[f64], centred: bool) -> MeridianModel {
        let mut m = self.clone();
        m.ws.x.copy_from_slice(x);
        if centred && self.config.centred_geo_media.any() {
            let lay = &self.layout;
            let mn = self.data.n_channels;
            for (k, i) in lay.beta_gm_dev.clone().enumerate() {
                if self.config.centred_geo_media.channel(k % mn) {
                    m.ws.x[i] /= x[lay.eta_m.start + k % mn];
                }
            }
        }
        m.ws.shift_knots = true;
        m.forward();
        if centred && self.config.centred_geo_media.any() {
            // `constrain` divides the centred block itself
            let lay = &self.layout;
            m.ws.x[lay.beta_gm_dev.clone()].copy_from_slice(&x[lay.beta_gm_dev.clone()]);
        }
        m
    }

    /// Unconstrained vector from constrained values.
    pub fn unconstrain(&self, values: &[f64]) -> Vec<f64> {
        let shifted;
        let values = if self.config.media_level_shift {
            // the shift doesn't depend on the knots or intercepts: model minus shifted
            // gives it, and the sampler's values are the model's plus it
            let m = self.shifted_at(values, false);
            let mut v = values.to_vec();
            let lay = &self.layout;
            for i in lay
                .knot_values
                .clone()
                .chain(lay.tau_g_excl_baseline.clone())
            {
                v[i] += values[i] - m.ws.x[i];
            }
            shifted = v;
            &shifted[..]
        } else {
            values
        };
        let mut u: Vec<f64> = values
            .iter()
            .zip(&self.layout.supports)
            .map(|(&x, s)| s.unconstrain(x))
            .collect();
        if self.config.centred_geo_media.any() {
            let lay = &self.layout;
            let mn = self.data.n_channels;
            for (k, i) in lay.beta_gm_dev.clone().enumerate() {
                if self.config.centred_geo_media.channel(k % mn) {
                    u[i] *= values[lay.eta_m.start + k % mn];
                }
            }
        }
        self.reparam.from_model(&mut u);
        u
    }
}

/// Log pmf of a Poisson count `y` with mean `lam`, and its derivative in `lam`.
/// `lg_y1` = ln Γ(y + 1).
#[inline]
pub(crate) fn poisson_lpmf(y: f64, lam: f64, lg_y1: f64) -> (f64, f64) {
    let ylog = if y > 0.0 { y * lam.ln() } else { 0.0 };
    (ylog - lam - lg_y1, y / lam - 1.0)
}

#[cfg(test)]
mod changepoint_tests {
    use super::*;
    use crate::config::ChannelChangepoints;
    use crate::prior::Prior;

    #[test]
    fn changepoint_analytical_gradient_matches_finite_difference() {
        let (g, t, m) = (3, 12, 2);
        let mut kpi = Vec::with_capacity(g * t);
        let mut media = Vec::with_capacity(g * t * m);
        for gi in 0..g {
            for ti in 0..t {
                let s0 = 10.0 + ((gi * 7 + ti * 3) % 11) as f64;
                let s1 = 8.0 + ((gi * 5 + ti * 2) % 9) as f64;
                media.push(s0);
                media.push(s1);
                let mult = if ti >= 6 { 1.8 } else { 0.6 };
                kpi.push(100.0 + 15.0 * gi as f64 + mult * 2.0 * s0 + 1.2 * s1);
            }
        }
        let input = MmmInput {
            n_geos: g,
            n_times: t,
            n_channels: m,
            n_controls: 0,
            kpi,
            population: vec![1000.0, 1500.0, 1200.0],
            media: media.clone(),
            spend: media,
            controls: vec![],
            revenue_per_kpi: None,
            holdout: None,
            kpi_observed: None,
        };
        let mut cfg = ModelConfig {
            max_lag: 4,
            media_level_shift: true,
            media_level_shift_per_geo: true,
            changepoints: Some(ChannelChangepoints {
                per_channel: vec![vec![4, 8], vec![]],
                zeta: Prior::HalfNormal { scale: 0.5 },
            }),
            ..ModelConfig::default()
        };
        // Test both standard and calibrated channel with changepoints.
        for calibrated in [false, true] {
            if calibrated {
                let mut mask = vec![false; t * m];
                for ti in 2..10 {
                    mask[ti * m] = true;
                }
                for ti in 0..t {
                    mask[ti * m + 1] = true;
                }
                cfg.roi_calibration_period = Some(mask);
            }
            let mut model = MeridianModel::new(&input, cfg.clone()).unwrap();
            let dim = model.dim();
            let theta: Vec<f64> = (0..dim).map(|i| 0.15 * ((i % 7) as f64 - 3.0)).collect();
            let mut grad = vec![0.0; dim];
            let lp = model.logp_grad(&theta, &mut grad);
            assert!(lp.is_finite());

            let eps = 1e-6;
            for i in 0..dim {
                let mut tp = theta.clone();
                let mut tm = theta.clone();
                tp[i] += eps;
                tm[i] -= eps;
                let fd = (model.logp(&tp) - model.logp(&tm)) / (2.0 * eps);
                let err = (grad[i] - fd).abs();
                let tol = 1e-5 * (1.0 + fd.abs());
                assert!(
                    err <= tol,
                    "calibrated={calibrated} grad mismatch at idx={i} ({}): analytic={} fd={} err={}",
                    model.layout.names[i],
                    grad[i],
                    fd,
                    err
                );
            }
        }
    }
}
