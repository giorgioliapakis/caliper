//! Sampler-level checks: E-BFMI and divergences.

use crate::draws::Draws;
use crate::stats::{pairwise_sum_by, var};

/// Estimated Bayesian fraction of missing information, one value per chain
/// (arviz-stats 1.3.3 `_bfmi`, Apache-2.0; Betancourt 2016, "Diagnosing
/// suboptimal cotangent disintegrations in Hamiltonian Monte Carlo",
/// arXiv:1604.00695).
///
/// `energy` is the Hamiltonian energy of each draw, row-major chains × draws.
/// E-BFMI = mean of squared successive energy differences / variance of the
/// energy (ddof = 1). Values below about 0.3 suggest the sampler struggles to
/// explore the tails. NaN for chains with fewer than 2 draws.
pub fn bfmi(energy: Draws<'_>) -> Vec<f64> {
    (0..energy.n_chains())
        .map(|c| {
            let e = energy.chain(c);
            let k = e.len().saturating_sub(1);
            let num = pairwise_sum_by(k, &|i| {
                let d = e[i + 1] - e[i];
                d * d
            }) / k as f64;
            num / var(e, 1)
        })
        .collect()
}

/// Total number of divergent transitions. `flags` holds one entry per draw
/// (any layout); a divergence is a draw flagged `true`.
pub fn count_divergences(flags: &[bool]) -> usize {
    flags.iter().filter(|&&f| f).count()
}

/// Divergences per chain, for row-major chains × draws flags.
pub fn divergences_per_chain(flags: &[bool], n_chains: usize) -> Vec<usize> {
    if n_chains == 0 {
        return Vec::new();
    }
    let n_draws = flags.len() / n_chains;
    (0..n_chains)
        .map(|c| count_divergences(&flags[c * n_draws..(c + 1) * n_draws]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfmi_of_white_noise_is_about_two() {
        // for iid energies E[(e_t - e_{t-1})^2] = 2 var(e)
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;
        use rand_distr::{Distribution, StandardNormal};
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let e: Vec<f64> = (0..2 * 20_000)
            .map(|_| StandardNormal.sample(&mut rng))
            .collect();
        for b in bfmi(Draws::new(&e, 2, 20_000).unwrap()) {
            assert!((b - 2.0).abs() < 0.05, "{b}");
        }
    }

    #[test]
    fn bfmi_exact_small_case() {
        // diffs 1, 1, 1 -> mean 1; var([0,1,2,3], ddof=1) = 5/3
        let e = [0.0, 1.0, 2.0, 3.0];
        approx::assert_relative_eq!(
            bfmi(Draws::new(&e, 1, 4).unwrap())[0],
            0.6,
            max_relative = 1e-15
        );
        assert!(bfmi(Draws::new(&e[..1], 1, 1).unwrap())[0].is_nan());
    }

    #[test]
    fn divergences() {
        let f = [true, false, false, true, true, false];
        assert_eq!(count_divergences(&f), 3);
        assert_eq!(divergences_per_chain(&f, 2), vec![1, 2]);
    }
}
