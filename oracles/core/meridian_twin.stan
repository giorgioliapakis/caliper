// Stan twin of Caliper's Meridian-equivalent model (oracle for engine/core).
//
// The same joint distribution as Meridian 2.1 (google/meridian, Apache-2.0):
// meridian/model/posterior_sampler.py::_joint_dist_base_logic and
// meridian/model/equations.py, for a geo model with paid media under ROI
// priors and controls. Data arrive already transformed (Meridian's
// KpiTransformer, MediaTransformer and CenteringAndScalingTransformer).
//
// Written independently of the Rust code: adstock is Meridian's direct
// normalised window (adstock_hill._adstock), not a recursion. Every prior is
// added with target += *_lpdf so log_prob(propto=False) keeps all constants.
// Parameter blocks are declared in the order Caliper's layout uses.

data {
  int<lower=2> G;                    // geos
  int<lower=2> T;                    // periods
  int<lower=1> M;                    // media channels
  int<lower=0> C;                    // controls
  int<lower=1> K;                    // knots
  int<lower=1> W;                    // adstock window = min(max_lag + 1, T)
  array[G] vector[T] y;              // KPI, scaled
  array[G] vector[T] obs;            // 1 = in the likelihood, 0 = held out
  array[G, M] vector[T] media;       // media, scaled
  array[G, C] vector[T] ctrl;        // controls, scaled
  array[G] vector[T] rpk;            // revenue per KPI
  vector<lower=0>[G] outcome_scale;  // population * KPI std
  vector<lower=0>[M] spend;          // ROI prior denominator: spend in the calibration period
  array[M] int<lower=0, upper=1> calibrated;  // 1 = the channel has an ROI calibration period
  array[G, M] vector[T] media_cf;    // media, scaled, with the calibration period zeroed
  matrix[K, T] knot_w;               // knot weights
  int<lower=1, upper=G> baseline;    // baseline geo (1-based)
  vector<lower=0>[M] slope;          // Hill slope (fixed)
  int<lower=0, upper=1> lognormal_effects;
  int<lower=0, upper=1> unique_sigma;
  // Likelihood: 0 normal on the scaled KPI, 1 Poisson, 2 negative binomial on
  // the raw counts with mean outcome_scale * (pred + kpi_shift) (Caliper D204).
  int<lower=0, upper=2> likelihood;
  array[G, T] int<lower=0> y_count;
  real kpi_shift;                    // KPI population mean / std
  real<lower=0> dispersion_sd;
  // Prior hyperparameters (Meridian's families; defaults set by the caller).
  real knot_mu;
  real<lower=0> knot_sd;
  real tau_mu;
  real<lower=0> tau_sd;
  vector[M] alpha_lo;
  vector[M] alpha_hi;
  vector[M] ec_mu;
  vector<lower=0>[M] ec_sd;
  vector[M] ec_lo;
  vector[M] ec_hi;
  vector<lower=0>[M] eta_sd;
  vector[M] roi_mu;
  vector<lower=0>[M] roi_sd;
  vector[C] gamma_mu;
  vector<lower=0>[C] gamma_sd;
  vector<lower=0>[C] xi_sd;
  real<lower=0> sigma_sd;
}

parameters {
  vector[K] knot_values;
  vector<lower=0>[likelihood == 0 ? (unique_sigma ? G : 1) : 0] sigma;
  // NB2 dispersion k: variance lam + k lam^2 (Caliper's sigma slot).
  vector<lower=0>[likelihood == 2 ? (unique_sigma ? G : 1) : 0] dispersion;
  vector[G - 1] tau_g_excl_baseline;
  vector<lower=alpha_lo, upper=alpha_hi>[M] alpha_m;
  vector<lower=ec_lo, upper=ec_hi>[M] ec_m;
  vector<lower=0>[M] eta_m;
  array[G] vector[M] beta_gm_dev;
  vector<lower=0>[M] roi_m;
  vector[C] gamma_c;
  vector<lower=0>[C] xi_c;
  array[G] vector[C] gamma_gc_dev;
}

model {
  // Priors.
  target += normal_lpdf(knot_values | knot_mu, knot_sd);
  target += normal_lpdf(sigma | 0, sigma_sd) + num_elements(sigma) * log(2);
  target += normal_lpdf(dispersion | 0, dispersion_sd) + num_elements(dispersion) * log(2);
  target += normal_lpdf(tau_g_excl_baseline | tau_mu, tau_sd);
  target += uniform_lpdf(alpha_m | alpha_lo, alpha_hi);
  for (m in 1:M) {
    target += normal_lpdf(ec_m[m] | ec_mu[m], ec_sd[m])
              - log_diff_exp(normal_lcdf(ec_hi[m] | ec_mu[m], ec_sd[m]),
                             normal_lcdf(ec_lo[m] | ec_mu[m], ec_sd[m]));
  }
  target += normal_lpdf(eta_m | 0, eta_sd) + M * log(2);
  for (g in 1:G) {
    target += std_normal_lpdf(beta_gm_dev[g]);
  }
  target += lognormal_lpdf(roi_m | roi_mu, roi_sd);
  if (C > 0) {
    target += normal_lpdf(gamma_c | gamma_mu, gamma_sd);
    target += normal_lpdf(xi_c | 0, xi_sd) + C * log(2);
    for (g in 1:G) {
      target += std_normal_lpdf(gamma_gc_dev[g]);
    }
  }

  // Time effect and geo intercepts.
  vector[T] mu_t = knot_w' * knot_values;
  vector[G] tau_g;
  {
    int j = 1;
    for (g in 1:G) {
      if (g == baseline) {
        tau_g[g] = 0;
      } else {
        tau_g[g] = tau_g_excl_baseline[j];
        j += 1;
      }
    }
  }

  // Media: normalised windowed geometric adstock, then Hill.
  array[G, M] vector[T] hill;
  for (m in 1:M) {
    vector[W] w;
    for (i in 1:W) {
      w[i] = pow(alpha_m[m], i - 1);
    }
    real z = sum(w);
    for (g in 1:G) {
      for (t in 1:T) {
        real a = 0;
        for (i in 1:min(W, t)) {
          a += w[i] * media[g, m][t - i + 1];
        }
        a /= z;
        if (slope[m] == 1) {
          hill[g, m][t] = a / (a + ec_m[m]);
        } else {
          hill[g, m][t] = pow(a, slope[m]) / (pow(a, slope[m]) + pow(ec_m[m], slope[m]));
        }
      }
    }
  }

  // ROI prior -> channel coefficient (Meridian's calculate_beta_x). With an
  // ROI calibration period the numerator is |hill(media) - hill(media_cf)|
  // (linear_predictor_counterfactual_difference_media).
  array[G] vector[M] beta_gm;
  for (m in 1:M) {
    vector[G] io;
    vector[W] wc;
    for (i in 1:W) {
      wc[i] = pow(alpha_m[m], i - 1);
    }
    real zc = sum(wc);
    for (g in 1:G) {
      if (calibrated[m] == 1) {
        vector[T] diff;
        for (t in 1:T) {
          real a = 0;
          for (i in 1:min(W, t)) {
            a += wc[i] * media_cf[g, m][t - i + 1];
          }
          a /= zc;
          real hc;
          if (slope[m] == 1) {
            hc = a / (a + ec_m[m]);
          } else {
            hc = pow(a, slope[m]) / (pow(a, slope[m]) + pow(ec_m[m], slope[m]));
          }
          diff[t] = abs(hill[g, m][t] - hc);
        }
        io[g] = outcome_scale[g] * dot_product(diff, rpk[g]);
      } else {
        io[g] = outcome_scale[g] * dot_product(hill[g, m], rpk[g]);
      }
    }
    real incremental = roi_m[m] * spend[m];
    if (lognormal_effects == 1) {
      real den = 0;
      for (g in 1:G) {
        den += io[g] * exp(beta_gm_dev[g][m] * eta_m[m]);
      }
      real beta_m = log(incremental) - log(den);
      for (g in 1:G) {
        beta_gm[g][m] = exp(beta_m + eta_m[m] * beta_gm_dev[g][m]);
      }
    } else {
      real num = 0;
      for (g in 1:G) {
        num += io[g] * beta_gm_dev[g][m] * eta_m[m];
      }
      real beta_m = (incremental - num) / sum(io);
      for (g in 1:G) {
        beta_gm[g][m] = beta_m + eta_m[m] * beta_gm_dev[g][m];
      }
    }
  }

  // Likelihood (held-out cells contribute nothing).
  for (g in 1:G) {
    vector[T] pred = rep_vector(tau_g[g], T) + mu_t;
    for (m in 1:M) {
      pred += beta_gm[g][m] * hill[g, m];
    }
    for (c in 1:C) {
      pred += (gamma_c[c] + xi_c[c] * gamma_gc_dev[g][c]) * ctrl[g, c];
    }
    if (likelihood == 0) {
      real s = unique_sigma ? sigma[g] : sigma[1];
      vector[T] r = (y[g] - pred) / s;
      target += sum(obs[g] .* (-0.5 * square(r) - log(s) - 0.5 * log(2 * pi())));
    } else {
      vector[T] lam = outcome_scale[g] * (pred + kpi_shift);
      for (t in 1:T) {
        if (obs[g][t] == 1 && !(lam[t] > 0)) {
          target += negative_infinity();  // a non-positive expected count
          continue;
        }
        if (obs[g][t] == 1) {
          if (likelihood == 1) {
            target += poisson_lpmf(y_count[g, t] | lam[t]);
          } else {
            real k = unique_sigma ? dispersion[g] : dispersion[1];
            target += neg_binomial_2_lpmf(y_count[g, t] | lam[t], 1 / k);
          }
        }
      }
    }
  }
}
