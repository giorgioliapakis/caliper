// Copyright the SciPy developers (scipy.stats.qmc Sobol, BSD-3-Clause).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! One-dimensional scrambled Sobol' sequences, as `scipy.stats.qmc.Sobol(d=1,
//! scramble=True)` builds them (scipy `_qmc.py` and `_sobol.pyx`): direction
//! numbers, a left linear matrix scramble plus a digital shift (Matousek
//! 1998, Owen 1998), and Gray-code generation.
//!
//! meridian-geox draws one such sequence per retry to give each candidate
//! design a low-discrepancy sequence of strata. The scramble's random bits
//! come from numpy in the reference and from [`rand`] here, so the sequences
//! differ but the construction is the same; [`Sobol1d::from_scramble`]
//! takes the bits explicitly so the oracle can check it against scipy.

use rand::Rng;

/// Default number of bits (scipy's default).
pub const BITS: u32 = 30;

#[derive(Clone, Debug)]
pub struct Sobol1d {
    bits: u32,
    sv: Vec<u64>,
    shift: u64,
}

impl Sobol1d {
    /// Unscrambled direction numbers for dimension 0: `v_j = 2^(bits-1-j)`.
    fn direction_numbers(bits: u32) -> Vec<u64> {
        (0..bits).map(|j| 1u64 << (bits - 1 - j)).collect()
    }

    /// Scrambled with bits drawn from `rng`, in the same order as scipy
    /// (shift bits first, then the matrix).
    pub fn scrambled<R: Rng + ?Sized>(rng: &mut R, bits: u32) -> Self {
        let b = bits as usize;
        let shift_bits: Vec<u8> = (0..b).map(|_| rng.random_range(0..2u8)).collect();
        let ltm: Vec<u8> = (0..b * b).map(|_| rng.random_range(0..2u8)).collect();
        Self::from_scramble(bits, &shift_bits, &ltm)
    }

    /// From scipy's random draws: `shift_bits` (length `bits`, bit `i` worth
    /// `2^i`) and `ltm`, a `bits x bits` 0/1 matrix (row-major; only the lower
    /// triangle is used and the diagonal is forced to 1, as `_cscramble` does).
    pub fn from_scramble(bits: u32, shift_bits: &[u8], ltm: &[u8]) -> Self {
        let b = bits as usize;
        assert_eq!(shift_bits.len(), b);
        assert_eq!(ltm.len(), b * b);
        let shift = shift_bits
            .iter()
            .enumerate()
            .map(|(i, &s)| (s as u64 & 1) << i)
            .sum();
        // Lower-triangular with unit diagonal.
        let l = |p: usize, k: usize| -> u64 {
            if k == p {
                1
            } else if k < p {
                ltm[p * b + k] as u64 & 1
            } else {
                0
            }
        };
        // cdot_pow2: row p as an integer, a[size-1-i] worth 2^i.
        let row_int: Vec<u64> = (0..b)
            .map(|p| (0..b).fold(0u64, |z, k| z | (l(p, k) << (b - 1 - k))))
            .collect();
        let sv = Self::direction_numbers(bits)
            .into_iter()
            .map(|vdj| {
                let mut t2 = 0u64;
                let mut lval = 1u64;
                for p in (0..b).rev() {
                    let t1 = (row_int[p] & vdj).count_ones() as u64 % 2;
                    t2 += t1 * lval;
                    lval *= 2;
                }
                t2
            })
            .collect();
        Self { bits, sv, shift }
    }

    /// Scrambled direction numbers and shift (scipy's `_sv[0]` and `_shift[0]`).
    pub fn parts(&self) -> (&[u64], u64) {
        (&self.sv, self.shift)
    }

    /// The first `n` points (`Sobol.random(n)` on a fresh engine).
    pub fn first(&self, n: usize) -> Vec<f64> {
        let scale = 1.0 / (1u64 << self.bits) as f64;
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        let mut quasi = self.shift;
        out.push(quasi as f64 * scale);
        let mut num_gen: u64 = 0;
        while out.len() < n {
            let l = (!num_gen).trailing_zeros() as usize; // low_0_bit - 1
            quasi ^= self.sv[l];
            out.push(quasi as f64 * scale);
            num_gen += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn unscrambled_is_van_der_corput() {
        let s = Sobol1d::from_scramble(BITS, &[0; 30], &[0; 900]);
        assert_eq!(
            s.first(8),
            vec![0.0, 0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125]
        );
    }

    #[test]
    fn scrambled_points_are_balanced() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let s = Sobol1d::scrambled(&mut rng, BITS);
        let x = s.first(64);
        // A (0, m, 1)-net: each of the 64 equal bins holds one point.
        let mut seen = [false; 64];
        for v in x {
            let b = (v * 64.0) as usize;
            assert!(!seen[b]);
            seen[b] = true;
        }
    }
}
