//! A model whose posterior is known exactly, to check SBC itself (the oracle for the
//! rank machinery): theta ~ Normal(mu0, tau0), y_1..y_n ~ Normal(theta, sigma). The
//! posterior is Normal with precision 1/tau0^2 + n/sigma^2. Exact posterior draws must
//! give uniform ranks; the deliberately broken posteriors must be flagged.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};

use crate::mmm::{conclusive, stream_seed};
use crate::uniformity::{rank_of, thin_indices};

/// How the posterior used for ranks departs from the exact one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Posterior {
    /// The exact posterior.
    Exact,
    /// Its sd times `factor` (< 1: too narrow, > 1: too wide).
    Scaled { factor: f64 },
    /// Its mean moved by `sds` posterior sds.
    Shifted { sds: f64 },
    /// The posterior under a prior mean moved by `delta` (a model that isn't the one
    /// the data came from).
    WrongPrior { delta: f64 },
    /// The exact posterior, sampled by `chains` stationary AR(1) chains of `draws`
    /// with lag-1 correlation `rho` (a sampler that mixes slowly but is right), thinned
    /// evenly to the ranked draws as the MMM replicates are.
    Autocorrelated {
        rho: f64,
        chains: usize,
        draws: usize,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Conjugate {
    pub mu0: f64,
    pub tau0: f64,
    pub sigma: f64,
    pub n_obs: usize,
}

impl Default for Conjugate {
    fn default() -> Self {
        Conjugate {
            mu0: 0.0,
            tau0: 1.0,
            sigma: 1.0,
            n_obs: 5,
        }
    }
}

impl Conjugate {
    /// Posterior mean and sd given the data's sum, under prior mean `mu0`.
    pub fn posterior(&self, sum_y: f64, mu0: f64) -> (f64, f64) {
        let prec = 1.0 / (self.tau0 * self.tau0) + self.n_obs as f64 / (self.sigma * self.sigma);
        let mean = (mu0 / (self.tau0 * self.tau0) + sum_y / (self.sigma * self.sigma)) / prec;
        (mean, prec.sqrt().recip())
    }

    /// Ranks of theta among `n_post` posterior draws, for `reps` replicates.
    pub fn ranks(&self, reps: usize, n_post: usize, post: Posterior, seed: u64) -> Vec<usize> {
        (0..reps as u64)
            .map(|i| self.replicate(i, n_post, post, seed, None).0)
            .collect()
    }

    /// As [`Conjugate::ranks`], keeping only conclusive ranks under the MMM replicates'
    /// rule (bulk ESS at least `min_ess_factor x n_post`, retained draws without lag-1
    /// autocorrelation); returns the kept ranks and the count left out.
    pub fn ranks_checked(
        &self,
        reps: usize,
        n_post: usize,
        post: Posterior,
        seed: u64,
        min_ess_factor: f64,
    ) -> (Vec<usize>, usize) {
        let mut kept = Vec::new();
        let mut left = 0;
        for i in 0..reps as u64 {
            let (r, ok) =
                self.replicate(i, n_post, post, seed, Some(min_ess_factor * n_post as f64));
            if ok {
                kept.push(r);
            } else {
                left += 1;
            }
        }
        (kept, left)
    }

    fn replicate(
        &self,
        i: u64,
        n_post: usize,
        post: Posterior,
        seed: u64,
        min_ess: Option<f64>,
    ) -> (usize, bool) {
        let mut rng = ChaCha8Rng::seed_from_u64(stream_seed(seed, i, 1));
        let z = |rng: &mut ChaCha8Rng| -> f64 { StandardNormal.sample(rng) };
        let theta = self.mu0 + self.tau0 * z(&mut rng);
        let sum_y: f64 = (0..self.n_obs)
            .map(|_| theta + self.sigma * z(&mut rng))
            .sum();
        let (mut m, mut s) = self.posterior(sum_y, self.mu0);
        match post {
            Posterior::Exact | Posterior::Autocorrelated { .. } => {}
            Posterior::Scaled { factor } => s *= factor,
            Posterior::Shifted { sds } => m += sds * s,
            Posterior::WrongPrior { delta } => m = self.posterior(sum_y, self.mu0 + delta).0,
        }
        if let Posterior::Autocorrelated { rho, chains, draws } = post {
            let mut col = Vec::with_capacity(chains * draws);
            let innov = (1.0 - rho * rho).sqrt();
            for _ in 0..chains {
                let mut x = z(&mut rng);
                for _ in 0..draws {
                    col.push(m + s * x);
                    x = rho * x + innov * z(&mut rng);
                }
            }
            let keep = thin_indices(chains * draws, n_post);
            let thinned: Vec<f64> = keep.iter().map(|&k| col[k]).collect();
            let ok = min_ess.is_none_or(|e| conclusive(&col, chains, draws, &keep, e));
            return (rank_of(theta, &thinned, &mut rng), ok);
        }
        let draws: Vec<f64> = (0..n_post).map(|_| m + s * z(&mut rng)).collect();
        (rank_of(theta, &draws, &mut rng), true)
    }
}
