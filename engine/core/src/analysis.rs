//! Generated quantities per posterior draw, computed as Meridian's `Analyzer`
//! does (google/meridian, `meridian/analysis/analyzer.py`, Apache-2.0):
//!
//! - incremental outcome of channel m: expected outcome with media as observed
//!   minus with channel m's media set to zero in every period, summed over
//!   geos and times, in revenue (`inverse_outcome`: scaled KPI × population ×
//!   KPI std × revenue per KPI);
//! - ROI = incremental outcome / total spend;
//! - mROI = (outcome with media × 1.01 − outcome with media × 1.0) / (0.01 × spend).

use serde::{Deserialize, Serialize};

use crate::adstock;
use crate::config::MediaEffectsDist;
use crate::model::MeridianModel;

/// Meridian's `marginal_roi(incremental_increase=0.01)`.
pub const MROI_INCREMENT: f64 = 0.01;

/// Derived quantities for one draw.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DrawQuantities {
    /// (M,)
    pub roi: Vec<f64>,
    /// (M,)
    pub mroi: Vec<f64>,
    /// (M,) in revenue.
    pub incremental_outcome: Vec<f64>,
    /// (M,) the channel-level coefficient (log scale for log-normal effects).
    pub beta_m: Vec<f64>,
    /// (G, M)
    pub beta_gm: Vec<f64>,
    /// (G,)
    pub tau_g: Vec<f64>,
}

#[inline]
fn hill(a: f64, ec: f64, s: f64) -> f64 {
    if s == 1.0 {
        a / (a + ec)
    } else {
        let as_ = a.powf(s);
        as_ / (as_ + ec.powf(s))
    }
}

/// Generated quantities at constrained parameter values `x` (layout order).
pub fn generated_quantities(model: &MeridianModel, x: &[f64]) -> DrawQuantities {
    let d = &*model.data;
    let lay = &*model.layout;
    let (gn, tn, mn) = (d.n_geos, d.n_times, d.n_channels);
    let alpha = &x[lay.alpha_m.clone()];
    let ec = &x[lay.ec_m.clone()];
    let eta = &x[lay.eta_m.clone()];
    let roi = &x[lay.roi_m.clone()];
    let dev = &x[lay.beta_gm_dev.clone()];

    let mut a = vec![0.0; tn];
    let mut a_cf = vec![0.0; tn];
    let mut io = vec![0.0; gn * mn]; // sum_t H rpk * outcome_scale
    let mut io_up = vec![0.0; gn * mn]; // same with media * 1.01
    let mut io_prior = vec![0.0; gn * mn]; // the ROI prior's numerator per unit beta
    for g in 0..gn {
        let rpk = &d.revenue_per_kpi[g * tn..(g + 1) * tn];
        for m in 0..mn {
            let off = (g * mn + m) * tn;
            adstock::adstock(&d.media_scaled[off..off + tn], alpha[m], d.window, &mut a);
            let s = model.slope[m];
            let (mut base, mut up) = (0.0, 0.0);
            for t in 0..tn {
                base += hill(a[t], ec[m], s) * rpk[t];
                up += hill(a[t] * (1.0 + MROI_INCREMENT), ec[m], s) * rpk[t];
            }
            io[g * mn + m] = base * d.outcome_scale[g];
            io_up[g * mn + m] = up * d.outcome_scale[g];
            io_prior[g * mn + m] = if d.calibrated[m] {
                adstock::adstock(
                    &d.media_scaled_cf[off..off + tn],
                    alpha[m],
                    d.window,
                    &mut a_cf,
                );
                let mut acc = 0.0;
                for t in 0..tn {
                    acc += (hill(a[t], ec[m], s) - hill(a_cf[t], ec[m], s)).abs() * rpk[t];
                }
                acc * d.outcome_scale[g]
            } else {
                io[g * mn + m]
            };
        }
    }

    let mut out = DrawQuantities {
        roi: vec![0.0; mn],
        mroi: vec![0.0; mn],
        incremental_outcome: vec![0.0; mn],
        beta_m: vec![0.0; mn],
        beta_gm: vec![0.0; gn * mn],
        tau_g: vec![0.0; gn],
    };
    for m in 0..mn {
        let r = roi[m] * d.roi_denominator[m];
        match model.config.media_effects_dist {
            MediaEffectsDist::LogNormal => {
                // Max-subtracted as in the density (`MeridianModel::forward`), so a point
                // with a finite density can't overflow here (D623).
                let top = (0..gn)
                    .map(|g| eta[m] * dev[g * mn + m])
                    .fold(f64::NEG_INFINITY, f64::max);
                let den: f64 = (0..gn)
                    .map(|g| io_prior[g * mn + m] * (eta[m] * dev[g * mn + m] - top).exp())
                    .sum();
                let log_scale = r.ln() - den.ln();
                out.beta_m[m] = log_scale - top;
                for g in 0..gn {
                    out.beta_gm[g * mn + m] = (log_scale + eta[m] * dev[g * mn + m] - top).exp();
                }
            }
            MediaEffectsDist::Normal => {
                let den: f64 = (0..gn).map(|g| io_prior[g * mn + m]).sum();
                let num: f64 = (0..gn)
                    .map(|g| io_prior[g * mn + m] * dev[g * mn + m])
                    .sum();
                out.beta_m[m] = (r - eta[m] * num) / den;
                for g in 0..gn {
                    out.beta_gm[g * mn + m] = out.beta_m[m] + eta[m] * dev[g * mn + m];
                }
            }
        }
        let mut inc = 0.0;
        let mut inc_up = 0.0;
        for g in 0..gn {
            let b = out.beta_gm[g * mn + m];
            inc += b * io[g * mn + m];
            inc_up += b * io_up[g * mn + m];
        }
        out.incremental_outcome[m] = inc;
        out.roi[m] = inc / d.spend_total[m];
        out.mroi[m] = (inc_up - inc) / (MROI_INCREMENT * d.spend_total[m]);
    }
    let base = d.baseline_geo;
    for g in 0..gn {
        out.tau_g[g] = if g == base {
            0.0
        } else {
            x[lay.tau_g_excl_baseline.start + if g < base { g } else { g - 1 }]
        };
    }
    out
}
