//! Reproducible random streams.
//!
//! Every random draw comes from a ChaCha8 generator keyed by the design seed
//! and a path of tags (what it's for, retry, candidate). Candidates are
//! generated in parallel, so each gets its own stream: results depend on the
//! seed only, never on the number of threads.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// What a stream is used for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Stream {
    Clustering = 1,
    DesignCandidates = 2,
    PlaceboCandidates = 3,
    Other = 4,
}

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The generator for `seed` and `tags`.
pub fn stream(seed: u64, tags: &[u64]) -> ChaCha8Rng {
    let mut key = [0u8; 32];
    let mut h = splitmix64(seed);
    for (i, chunk) in key.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut v = h;
        for &t in tags {
            v = splitmix64(v ^ splitmix64(t.wrapping_add(i as u64 + 1)));
        }
        chunk.copy_from_slice(&v.to_le_bytes());
        h = splitmix64(h);
    }
    ChaCha8Rng::from_seed(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    #[test]
    fn streams_are_distinct_and_repeatable() {
        let a: u64 = stream(42, &[1, 2]).random();
        let b: u64 = stream(42, &[1, 2]).random();
        let c: u64 = stream(42, &[2, 1]).random();
        let d: u64 = stream(43, &[1, 2]).random();
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }
}
