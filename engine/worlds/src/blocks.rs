//! Media transforms: carryover (adstock) and diminishing returns (saturation).
//!
//! Adstock weights are normalised to sum to 1, so adstock moves exposure in
//! time without changing its total (geometric: in the long-run limit).
//! Saturation acts on *relative* exposure `r = adstocked / xi`, where `xi` is
//! the geo's mean daily exposure in the brand's planned (no-intervention)
//! world, so curve parameters mean the same thing in a small and a large geo.

use std::collections::BTreeMap;

use crate::WorldError;
use crate::config::{AdstockFamily, Params, SaturationFamily, WorldAdstock, WorldSaturation};

fn get(params: &Params, key: &str, default: f64) -> f64 {
    params.get(key).copied().unwrap_or(default)
}

fn check_keys(params: &Params, allowed: &[&str], what: &str) -> Result<(), WorldError> {
    for k in params.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(WorldError::Invalid(format!(
                "{what}: unknown parameter {k:?} (allowed: {allowed:?})"
            )));
        }
    }
    Ok(())
}

fn invalid(msg: String) -> WorldError {
    WorldError::Invalid(msg)
}

/// A resolved carryover transform.
#[derive(Debug, Clone, PartialEq)]
pub enum Adstock {
    /// `a_t = decay * a_{t-1} + (1 - decay) * x_t`, O(T), infinite lag.
    Geometric {
        decay: f64,
    },
    /// Finite-lag convolution with normalised weights `w[0..=max_lag]`.
    Lagged {
        weights: Vec<f64>,
    },
    Identity,
}

impl Adstock {
    pub fn from_config(cfg: &WorldAdstock) -> Result<Self, WorldError> {
        let p = &cfg.params;
        let lags = cfg.max_lag;
        let raw: Vec<f64> = match cfg.family {
            AdstockFamily::None => {
                check_keys(p, &[], "adstock none")?;
                return Ok(Adstock::Identity);
            }
            AdstockFamily::Geometric => {
                check_keys(p, &["decay"], "adstock geometric")?;
                let decay = get(p, "decay", 0.6);
                if !(0.0..1.0).contains(&decay) {
                    return Err(invalid(format!(
                        "geometric decay {decay} must be in [0, 1)"
                    )));
                }
                return Ok(Adstock::Geometric { decay });
            }
            AdstockFamily::WeibullCdf | AdstockFamily::WeibullPdf => {
                check_keys(p, &["shape", "scale"], "adstock weibull")?;
                let k = get(p, "shape", 1.0);
                let s = get(p, "scale", 3.0);
                if !(k > 0.0 && s > 0.0) {
                    return Err(invalid(format!(
                        "weibull shape {k} and scale {s} must be > 0"
                    )));
                }
                let surv = |j: f64| (-(j / s).powf(k)).exp();
                (0..=lags)
                    .map(|j| {
                        let j = j as f64;
                        if cfg.family == AdstockFamily::WeibullCdf {
                            // Survival curve: Robyn's "weibull_cdf" shape.
                            surv(j)
                        } else {
                            // Discretised density: mass of the Weibull in [j, j+1).
                            surv(j) - surv(j + 1.0)
                        }
                    })
                    .collect()
            }
            AdstockFamily::Delayed => {
                check_keys(p, &["decay", "peak"], "adstock delayed")?;
                let decay = get(p, "decay", 0.6);
                let peak = get(p, "peak", 2.0);
                if !(decay > 0.0 && decay <= 1.0 && peak >= 0.0) {
                    return Err(invalid(format!(
                        "delayed decay {decay} must be in (0, 1] and peak {peak} >= 0"
                    )));
                }
                (0..=lags)
                    .map(|j| decay.powf((j as f64 - peak).powi(2)))
                    .collect()
            }
        };
        let total: f64 = raw.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            return Err(invalid(format!("adstock {:?} has no weight", cfg.family)));
        }
        Ok(Adstock::Lagged {
            weights: raw.iter().map(|w| w / total).collect(),
        })
    }

    /// Apply to `x`, writing into `out` (same length).
    pub fn apply(&self, x: &[f64], out: &mut [f64]) {
        debug_assert_eq!(x.len(), out.len());
        match self {
            Adstock::Identity => out.copy_from_slice(x),
            Adstock::Geometric { decay } => {
                let mut a = 0.0;
                for (o, &xi) in out.iter_mut().zip(x) {
                    a = decay * a + (1.0 - decay) * xi;
                    *o = a;
                }
            }
            Adstock::Lagged { weights } => {
                for t in 0..x.len() {
                    let mut acc = 0.0;
                    for (j, w) in weights.iter().enumerate().take(t + 1) {
                        acc += w * x[t - j];
                    }
                    out[t] = acc;
                }
            }
        }
    }

    pub fn transform(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        self.apply(x, &mut out);
        out
    }
}

/// A saturation family with its parameters, before per-geo resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct Saturation {
    family: SaturationFamily,
    params: BTreeMap<String, f64>,
    knots: Vec<f64>,
    slopes: Vec<f64>,
}

/// A response curve with every parameter fixed, evaluated on relative exposure.
#[derive(Debug, Clone, PartialEq)]
pub enum Curve {
    Hill {
        half_sat: f64,
        slope: f64,
        times_exposure: bool,
    },
    Tanh {
        scale: f64,
    },
    Logistic {
        k: f64,
        x0: f64,
    },
    MichaelisMenten {
        km: f64,
    },
    PiecewiseLinear {
        knots: Vec<f64>,
        slopes: Vec<f64>,
    },
    Linear,
}

impl Saturation {
    pub fn from_config(cfg: &WorldSaturation) -> Result<Self, WorldError> {
        let p = &cfg.params;
        let mut knots = Vec::new();
        let mut slopes = Vec::new();
        match cfg.family {
            SaturationFamily::Hill => {
                check_keys(
                    p,
                    &["half_sat", "slope", "range_gamma", "times_exposure"],
                    "saturation hill",
                )?;
                let h = get(p, "half_sat", 1.0);
                let s = get(p, "slope", 1.0);
                if !(h > 0.0 && s > 0.0) {
                    return Err(invalid(format!(
                        "hill half_sat {h} and slope {s} must be > 0"
                    )));
                }
                if let Some(g) = p.get("range_gamma")
                    && !(0.0..=1.0).contains(g)
                {
                    return Err(invalid(format!("hill range_gamma {g} must be in [0, 1]")));
                }
            }
            SaturationFamily::Tanh => {
                check_keys(p, &["scale"], "saturation tanh")?;
                if get(p, "scale", 1.0) <= 0.0 {
                    return Err(invalid("tanh scale must be > 0".into()));
                }
            }
            SaturationFamily::Logistic => {
                check_keys(p, &["k", "x0"], "saturation logistic")?;
                if get(p, "k", 1.0) <= 0.0 {
                    return Err(invalid("logistic k must be > 0".into()));
                }
            }
            SaturationFamily::MichaelisMenten => {
                check_keys(p, &["km"], "saturation michaelis_menten")?;
                if get(p, "km", 1.0) <= 0.0 {
                    return Err(invalid("michaelis_menten km must be > 0".into()));
                }
            }
            SaturationFamily::PiecewiseLinear => {
                for (k, v) in p {
                    let (prefix, idx) = k.split_at(1);
                    let idx: usize = idx.parse().map_err(|_| {
                        invalid(format!("piecewise_linear: unknown parameter {k:?}"))
                    })?;
                    let list = match prefix {
                        "k" => &mut knots,
                        "s" => &mut slopes,
                        _ => return Err(invalid(format!("piecewise_linear: unknown {k:?}"))),
                    };
                    if list.len() <= idx {
                        list.resize(idx + 1, f64::NAN);
                    }
                    list[idx] = *v;
                }
                if knots.iter().chain(&slopes).any(|v| v.is_nan()) {
                    return Err(invalid(
                        "piecewise_linear: knots/slopes must be k0..kn, s0..sm without gaps".into(),
                    ));
                }
                if slopes.len() != knots.len() && slopes.len() != knots.len() + 1 {
                    return Err(invalid(
                        "piecewise_linear: need one slope per knot (flat after the last) or one more".into(),
                    ));
                }
                if knots.windows(2).any(|w| w[1] <= w[0])
                    || knots.first().is_some_and(|k| *k <= 0.0)
                {
                    return Err(invalid(
                        "piecewise_linear: knots must be positive and increasing".into(),
                    ));
                }
                if slopes.iter().any(|s| *s < 0.0) {
                    return Err(invalid("piecewise_linear: slopes must be >= 0".into()));
                }
            }
            SaturationFamily::None => check_keys(p, &[], "saturation none")?,
        }
        Ok(Saturation {
            family: cfg.family,
            params: p.clone(),
            knots,
            slopes,
        })
    }

    /// Fix the curve for one geo. `planned_rel` is the planned adstocked
    /// exposure divided by `xi` (only used by hill `range_gamma`).
    pub fn resolve(&self, planned_rel: &[f64]) -> Curve {
        let p = &self.params;
        match self.family {
            SaturationFamily::Hill => {
                let half_sat = match p.get("range_gamma") {
                    // siMMMulator/Robyn: the half-saturation point sits at a
                    // fraction gamma of the way through the exposure range.
                    Some(g) => {
                        let (lo, hi) = planned_rel
                            .iter()
                            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                                (lo.min(v), hi.max(v))
                            });
                        let k = lo + g * (hi - lo);
                        if k.is_finite() && k > 0.0 { k } else { 1.0 }
                    }
                    None => get(p, "half_sat", 1.0),
                };
                Curve::Hill {
                    half_sat,
                    slope: get(p, "slope", 1.0),
                    times_exposure: get(p, "times_exposure", 0.0) != 0.0,
                }
            }
            SaturationFamily::Tanh => Curve::Tanh {
                scale: get(p, "scale", 1.0),
            },
            SaturationFamily::Logistic => Curve::Logistic {
                k: get(p, "k", 1.0),
                x0: get(p, "x0", 1.0),
            },
            SaturationFamily::MichaelisMenten => Curve::MichaelisMenten {
                km: get(p, "km", 1.0),
            },
            SaturationFamily::PiecewiseLinear => Curve::PiecewiseLinear {
                knots: self.knots.clone(),
                slopes: self.slopes.clone(),
            },
            SaturationFamily::None => Curve::Linear,
        }
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

impl Curve {
    /// Response at relative exposure `r >= 0`. Every curve is 0 at 0.
    pub fn eval(&self, r: f64) -> f64 {
        if r <= 0.0 {
            return 0.0;
        }
        match self {
            Curve::Hill {
                half_sat,
                slope,
                times_exposure,
            } => {
                let h = 1.0 / (1.0 + (half_sat / r).powf(*slope));
                if *times_exposure { r * h } else { h }
            }
            Curve::Tanh { scale } => (r / scale).tanh(),
            Curve::Logistic { k, x0 } => {
                // Shifted and rescaled so f(0) = 0 and f(inf) = 1.
                let base = sigmoid(-k * x0);
                (sigmoid(k * (r - x0)) - base) / (1.0 - base)
            }
            Curve::MichaelisMenten { km } => r / (km + r),
            Curve::PiecewiseLinear { knots, slopes } => {
                let mut acc = 0.0;
                let mut prev = 0.0;
                for (i, &k) in knots.iter().enumerate() {
                    if r <= k {
                        return acc + slopes[i] * (r - prev);
                    }
                    acc += slopes[i] * (k - prev);
                    prev = k;
                }
                acc + slopes.get(knots.len()).copied().unwrap_or(0.0) * (r - prev)
            }
            Curve::Linear => r,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn ad(family: AdstockFamily, params: &[(&str, f64)], max_lag: usize) -> Adstock {
        Adstock::from_config(&WorldAdstock {
            family,
            params: params.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            max_lag,
        })
        .unwrap()
    }

    fn sat(family: SaturationFamily, params: &[(&str, f64)]) -> Curve {
        Saturation::from_config(&WorldSaturation {
            family,
            params: params.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        })
        .unwrap()
        .resolve(&[0.0, 1.0, 2.0])
    }

    #[test]
    fn geometric_matches_explicit_sum() {
        let x: Vec<f64> = (0..50).map(|i| ((i * 7) % 5) as f64).collect();
        let a = ad(AdstockFamily::Geometric, &[("decay", 0.7)], 0).transform(&x);
        for t in 0..x.len() {
            let direct: f64 = (0..=t)
                .map(|j| 0.3 * 0.7f64.powi(j as i32) * x[t - j])
                .sum();
            assert_relative_eq!(a[t], direct, epsilon = 1e-12);
        }
    }

    #[test]
    fn lagged_weights_normalise_and_preserve_mass() {
        for (fam, p) in [
            (
                AdstockFamily::WeibullCdf,
                vec![("shape", 1.5), ("scale", 4.0)],
            ),
            (
                AdstockFamily::WeibullPdf,
                vec![("shape", 2.0), ("scale", 3.0)],
            ),
            (AdstockFamily::Delayed, vec![("decay", 0.5), ("peak", 3.0)]),
        ] {
            let a = ad(fam, &p, 10);
            let Adstock::Lagged { weights } = &a else {
                panic!()
            };
            assert_relative_eq!(weights.iter().sum::<f64>(), 1.0, epsilon = 1e-12);
            // An impulse far from the end keeps its total.
            let mut x = vec![0.0; 40];
            x[5] = 3.0;
            assert_relative_eq!(a.transform(&x).iter().sum::<f64>(), 3.0, epsilon = 1e-12);
        }
        let Adstock::Lagged { weights } =
            ad(AdstockFamily::Delayed, &[("decay", 0.5), ("peak", 3.0)], 10)
        else {
            panic!()
        };
        let argmax = (0..weights.len())
            .max_by(|&i, &j| weights[i].total_cmp(&weights[j]))
            .unwrap();
        assert_eq!(argmax, 3);
    }

    #[test]
    fn curves_known_values() {
        assert_relative_eq!(
            sat(SaturationFamily::Hill, &[("half_sat", 2.0), ("slope", 1.0)]).eval(2.0),
            0.5
        );
        assert_relative_eq!(
            sat(SaturationFamily::Tanh, &[("scale", 1.0)]).eval(1.0),
            1.0f64.tanh()
        );
        assert_relative_eq!(
            sat(SaturationFamily::MichaelisMenten, &[("km", 1.0)]).eval(1.0),
            0.5
        );
        let l = sat(SaturationFamily::Logistic, &[("k", 3.0), ("x0", 1.0)]);
        assert_eq!(l.eval(0.0), 0.0);
        assert!((l.eval(100.0) - 1.0).abs() < 1e-12);
        let pw = sat(
            SaturationFamily::PiecewiseLinear,
            &[("k0", 1.0), ("k1", 2.0), ("s0", 1.0), ("s1", 0.5)],
        );
        assert_relative_eq!(pw.eval(0.5), 0.5);
        assert_relative_eq!(pw.eval(1.5), 1.25);
        assert_relative_eq!(pw.eval(5.0), 1.5); // flat after the last knot
        assert_eq!(sat(SaturationFamily::None, &[]).eval(3.0), 3.0);
        // range_gamma: half-saturation at min + gamma (max - min) of planned exposure.
        let h = Saturation::from_config(&WorldSaturation {
            family: SaturationFamily::Hill,
            params: [
                ("range_gamma".to_string(), 0.25),
                ("slope".to_string(), 2.0),
            ]
            .into(),
        })
        .unwrap()
        .resolve(&[1.0, 3.0, 5.0]);
        assert_eq!(
            h,
            Curve::Hill {
                half_sat: 2.0,
                slope: 2.0,
                times_exposure: false
            }
        );
    }

    #[test]
    fn bad_params_are_rejected() {
        let bad = WorldSaturation {
            family: SaturationFamily::Hill,
            params: [("halfsat".to_string(), 1.0)].into(),
        };
        assert!(Saturation::from_config(&bad).is_err());
        let bad = WorldAdstock {
            family: AdstockFamily::Geometric,
            params: [("decay".to_string(), 1.0)].into(),
            max_lag: 3,
        };
        assert!(Adstock::from_config(&bad).is_err());
    }
}
