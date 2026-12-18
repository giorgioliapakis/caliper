//! Where each parameter lives in the unconstrained vector the sampler moves in.
//!
//! Blocks follow the order Meridian's joint distribution yields its latent
//! variables (`posterior_sampler._joint_dist_base_logic`): knot_values, sigma,
//! tau_g_excl_baseline, alpha_m, ec_m, eta_m, beta_gm_dev, roi_m, gamma_c,
//! xi_c, gamma_gc_dev; then Caliper's region-specific seasonality (D626), season_xi and
//! season_dev, when the model has it. Matrices are stored row-major (geo outer).

use std::ops::Range;

use crate::config::{Likelihood, ModelConfig};
use crate::data::Prepared;
use crate::error::CoreError;
use crate::prior::{Prior, Support};

#[derive(Debug, Clone)]
pub struct Layout {
    pub knot_values: Range<usize>,
    /// Residual scale (Normal likelihood); empty for count likelihoods.
    pub sigma: Range<usize>,
    /// Negative binomial dispersion, in the same place as `sigma`; empty otherwise.
    pub dispersion: Range<usize>,
    pub tau_g_excl_baseline: Range<usize>,
    pub alpha_m: Range<usize>,
    pub ec_m: Range<usize>,
    pub eta_m: Range<usize>,
    pub beta_gm_dev: Range<usize>,
    pub roi_m: Range<usize>,
    pub gamma_c: Range<usize>,
    pub xi_c: Range<usize>,
    pub gamma_gc_dev: Range<usize>,
    /// Region-specific seasonality (D626): each term's geo spread (P) and the geos'
    /// standard-normal deviations (G, P); empty without it.
    pub season_xi: Range<usize>,
    pub season_dev: Range<usize>,
    /// Channel changepoints: per-changepoint-channel shrinkage scale `zeta` and
    /// standard-normal interval deviations; empty without changepoints.
    pub cp_zeta: Range<usize>,
    pub cp_dev: Range<usize>,
    pub dim: usize,
    /// Prior and support of every element.
    pub priors: Vec<Prior>,
    pub supports: Vec<Support>,
    /// Stan-style names (1-based, dot separated), e.g. `beta_gm_dev.3.2`.
    pub names: Vec<String>,
}

fn per_element(block: &str, given: &[Prior], n: usize) -> Result<Vec<Prior>, CoreError> {
    match given.len() {
        1 => Ok(vec![given[0]; n]),
        k if k == n => Ok(given.to_vec()),
        k => Err(CoreError::Invalid(format!(
            "{block}: expected 1 or {n} priors, got {k}"
        ))),
    }
}

impl Layout {
    pub fn new(data: &Prepared, cfg: &ModelConfig) -> Result<Self, CoreError> {
        let (g, m, c, k, ns) = (
            data.n_geos,
            data.n_channels,
            data.n_controls,
            data.knots.n_knots,
            data.n_season,
        );
        let per = if cfg.unique_sigma_for_each_geo { g } else { 1 };
        let s = if cfg.likelihood == Likelihood::Normal {
            per
        } else {
            0
        };
        let nd = if cfg.likelihood == Likelihood::NegativeBinomial {
            per
        } else {
            0
        };
        let p = &cfg.priors;
        let mut off = 0;
        let mut take = |n: usize| {
            let r = off..off + n;
            off += n;
            r
        };
        let knot_values = take(k);
        let sigma = take(s);
        let dispersion = take(nd);
        let tau_g_excl_baseline = take(g - 1);
        let alpha_m = take(m);
        let ec_m = take(m);
        let eta_m = take(m);
        let beta_gm_dev = take(g * m);
        let roi_m = take(m);
        let gamma_c = take(c);
        let xi_c = take(c);
        let gamma_gc_dev = take(g * c);
        let season_xi = take(ns);
        let season_dev = take(g * ns);
        let cp_zeta = take(data.cp_channels.len());
        let cp_dev = take(data.cp_total_devs);
        let dim = off;

        let std_normal = Prior::Normal {
            loc: 0.0,
            scale: 1.0,
        };
        let mut priors = Vec::with_capacity(dim);
        let mut names = Vec::with_capacity(dim);
        priors.extend(std::iter::repeat_n(p.knot_values, k));
        names.extend((1..=k).map(|i| format!("knot_values.{i}")));
        for (block, n, prior) in [("sigma", s, p.sigma), ("dispersion", nd, p.dispersion)] {
            priors.extend(std::iter::repeat_n(prior, n));
            if n > 1 {
                names.extend((1..=n).map(|i| format!("{block}.{i}")));
            } else if n == 1 {
                names.push(block.into());
            }
        }
        priors.extend(std::iter::repeat_n(p.tau_g_excl_baseline, g - 1));
        names.extend((1..g).map(|i| format!("tau_g_excl_baseline.{i}")));
        for (block, given) in [
            ("alpha_m", &p.alpha_m),
            ("ec_m", &p.ec_m),
            ("eta_m", &p.eta_m),
        ] {
            priors.extend(per_element(block, given, m)?);
            names.extend((1..=m).map(|i| format!("{block}.{i}")));
        }
        priors.extend(std::iter::repeat_n(std_normal, g * m));
        for gi in 1..=g {
            names.extend((1..=m).map(|mi| format!("beta_gm_dev.{gi}.{mi}")));
        }
        priors.extend(per_element("roi_m", &p.roi_m, m)?);
        names.extend((1..=m).map(|i| format!("roi_m.{i}")));
        if c > 0 {
            priors.extend(per_element("gamma_c", &p.gamma_c, c)?);
            names.extend((1..=c).map(|i| format!("gamma_c.{i}")));
            priors.extend(per_element("xi_c", &p.xi_c, c)?);
            names.extend((1..=c).map(|i| format!("xi_c.{i}")));
            priors.extend(std::iter::repeat_n(std_normal, g * c));
            for gi in 1..=g {
                names.extend((1..=c).map(|ci| format!("gamma_gc_dev.{gi}.{ci}")));
            }
        }
        if ns > 0 {
            let xi = &cfg
                .geo_seasonality
                .as_ref()
                .expect("n_season > 0 comes from geo_seasonality")
                .xi;
            priors.extend(per_element("geo_seasonality.xi", xi, ns)?);
            names.extend((1..=ns).map(|i| format!("season_xi.{i}")));
            priors.extend(std::iter::repeat_n(std_normal, g * ns));
            for gi in 1..=g {
                names.extend((1..=ns).map(|pi| format!("season_dev.{gi}.{pi}")));
            }
        }
        if !data.cp_channels.is_empty() {
            let zeta_prior = cfg
                .changepoints
                .as_ref()
                .expect("cp_channels non-empty comes from changepoints")
                .zeta;
            priors.extend(std::iter::repeat_n(zeta_prior, data.cp_channels.len()));
            names.extend(data.cp_channels.iter().map(|&mi| format!("cp_zeta.{}", mi + 1)));
            priors.extend(std::iter::repeat_n(std_normal, data.cp_total_devs));
            for &mi in &data.cp_channels {
                let n_iv = data.cp_n_intervals[mi];
                names.extend((1..=n_iv).map(|ki| format!("cp_dev.{}.{}", mi + 1, ki)));
            }
        }
        debug_assert_eq!(priors.len(), dim);
        for pr in &priors {
            pr.validate().map_err(CoreError::Invalid)?;
        }
        // Blocks whose meaning needs a particular support.
        let must_be_positive = [
            ("sigma", &sigma),
            ("dispersion", &dispersion),
            ("eta_m", &eta_m),
            ("roi_m", &roi_m),
            ("xi_c", &xi_c),
            ("season_xi", &season_xi),
            ("cp_zeta", &cp_zeta),
        ];
        for (name, r) in must_be_positive {
            for i in r.clone() {
                if matches!(priors[i].support(), Support::Real) {
                    return Err(CoreError::Invalid(format!(
                        "{name} needs a prior on positive values"
                    )));
                }
            }
        }
        for i in alpha_m.clone() {
            match priors[i].support() {
                Support::Interval(lo, hi) if lo >= 0.0 && hi <= 1.0 => {}
                _ => {
                    return Err(CoreError::Invalid(
                        "alpha_m needs a prior inside [0, 1]".into(),
                    ));
                }
            }
        }
        for i in ec_m.clone() {
            if let Support::Interval(lo, _) = priors[i].support()
                && lo < 0.0
            {
                return Err(CoreError::Invalid("ec_m must be positive".into()));
            }
            if matches!(priors[i].support(), Support::Real) {
                return Err(CoreError::Invalid(
                    "ec_m needs a prior on positive values".into(),
                ));
            }
        }
        let supports = priors.iter().map(Prior::support).collect();
        Ok(Layout {
            knot_values,
            sigma,
            dispersion,
            tau_g_excl_baseline,
            alpha_m,
            ec_m,
            eta_m,
            beta_gm_dev,
            roi_m,
            gamma_c,
            xi_c,
            gamma_gc_dev,
            season_xi,
            season_dev,
            cp_zeta,
            cp_dev,
            dim,
            priors,
            supports,
            names,
        })
    }
}
